module TestEMPICVariants
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Structural equality, since `isequal` compares receipt structs by identity.
function same(a, b)
    typeof(a) === typeof(b) || return false
    a isa Union{Number,Symbol,AbstractString,Nothing,Type} && return isequal(a, b)
    a isa AbstractArray && return axes(a) == axes(b) && all(splat(same), zip(a, b))
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end
packet(st, species) = deepcopy(H._checkpoint_state(st, species))

function rejects(st, species, dt, message)
    before = packet(st, species)
    @test_throws message step!(st, species, dt)
    @test same(packet(st, species), before)
end

# A fresh owner loaded from either format must continue bit for bit.
function continues((r, rs), (a, as), st, species, dt)
    mktempdir() do dir
        save_checkpoint(joinpath(dir, "raw"), st, species)
        archive_run(joinpath(dir, "archive"), st, species; rng_seed = 5)
        load_checkpoint!(r, rs, joinpath(dir, "raw"))
        load_archive!(a, as, joinpath(dir, "archive"))
    end
    @test same(packet(a, as), packet(st, species))
    step!(st, species, dt)
    step!(r, rs, dt)
    @test same(packet(r, rs), packet(st, species))
end

function population(q, m, x, v, weight, first_id)
    ps = ParticleSet{1,Float64}(length(x); q, m)
    ps.x[1] .= x
    foreach((out, a) -> out .= a, ps.v, v)
    ps.weight .= weight
    ps.id .+= first_id - 1
    return ps
end

@testset "Radiation drag follows the reduced Landau-Lifshitz law" begin
    # For uniform B across v and c = m = 1, dp/dt = -K*B^2*p^3/gamma. It integrates
    # to S(p(t)) - S(p(0)) = K*B^2*t with S below.
    S(p) = sqrt(1 + p^2) / (2p^2) + atanh(1 / sqrt(1 + p^2)) / 2
    momentum(ps) = (v = ntuple(c -> ps.v[c][1], 3); v ./ sqrt(1 - sum(abs2, v)))
    K, B, dt, steps, weight = 1 / 8, 2.0, 1 / 32, 32, 2.0^-40
    electron = population(-1, 1, [1.0], (0.8, 0, 0), weight, 1)
    species = [electron, population(1, 1, [2.0], (0, 0, 0), weight, 2)]
    g = FourierGrid((4,), (4.0,))
    inner = EMPIC(g, species; mobile = [true, false], relativistic = true, c = 1)
    inner.B[3] .= B
    st = RadiatingEMPICStepper(inner, species; dt, radiation_coefficients = (K, 0))
    init!(st, species)
    # The leapfrog start kicks the momentum back by the explicit half step
    # (dt/2)*p x B/gamma. It is perpendicular to p, so |p| grows before any drag.
    start = hypot(momentum(electron)...)
    opening = before = start * hypot(1, dt * B / (2 * sqrt(1 + start^2)))
    # The weight 2^-40 keeps the self field below 1e-12 over unit time.
    self_field = 1e-11
    for _ = 1:steps
        step!(st, species, dt)
        now = momentum(electron)
        # Drag removes momentum along the kicked velocity, which the ledger records.
        removed = (before / hypot(now...) - 1) .* now
        before = hypot(now...)
        recorded = Float64.(radiation_ledger(st).last.momentum ./ Q(weight))
        @test maximum(abs, recorded .- removed) <= self_field
    end
    # The stored velocity is half a step behind and has felt (N - 1/2)*dt of drag.
    # Each kick freezes the rate R at its opening value, so S overshoots by at
    # most dt*(gamma/p^2)*(R(p_0) - R(p_N)) summed over the monotone decay.
    rate(p) = K * B^2 * p^2 / sqrt(1 + p^2)
    excess = S(before) - S(opening) - K * B^2 * (steps - 1 / 2) * dt
    bound = dt * sqrt(1 + before^2) / before^2 * (rate(opening) - rate(before))
    @test -self_field <= excess <= bound + self_field
    loss = Float64(radiation_ledger(st).total.energy / Q(weight))
    @test abs(loss - (sqrt(1 + opening^2) - sqrt(1 + before^2))) <= self_field
end

function radiating_pairs()
    x = 0.5:1:3.5
    electrons = population(-1, 1, x, (0.5, [0.25, -0.25, 0.25, -0.25], 0), 1 / 4, 1)
    species = [electrons, population(1, 1, x, (0, 0.5, 0.25), 1 / 4, 5)]
    inner = EMPIC(FourierGrid((4,), (4.0,)), species; relativistic = true, c = 1)
    inner.B[3] .= [1.25, 1.0, 0.75, 1.0]
    radiation_receiver = (capacity = 1 / 256, fraction = 3 / 4, cooling_power = 1 / 64)
    options = (; dt = 1 / 16, radiation_coefficients = (1 / 8, 1 / 4), radiation_receiver)
    return RadiatingEMPICStepper(inner, species; options...), species
end

@testset "The radiation receiver stores, cools and saturates exactly" begin
    st, species = radiating_pairs()
    init!(st, species)
    history = [zero(Q)]
    for _ = 1:4
        step!(st, species, 1 / 16)
        ledger = radiation_ledger(st)
        receipt = ledger.receiver.last
        released = min(history[end], 1 // 1024)
        absorbed = min(1 // 256 - history[end] + released, 3 // 4 * ledger.last.energy)
        push!(history, history[end] - released + absorbed)
        @test receipt.released == released && receipt.absorbed.energy == absorbed
        @test ledger.receiver.stored_energy == history[end]
        @test receipt.absorbed.momentum .+ receipt.escaped.momentum == ledger.last.momentum
    end
    @test 0 < history[2] < 1 // 256 && history[end] == 1 // 256
    rejects(st, species, 1 / 32, "fixed timestep")
    continues(radiating_pairs(), radiating_pairs(), st, species, 1 / 16)
end

function paired()
    electrons = population(-1, 1, [1.0, 3.0], (0, 0, 0), 1, 1)
    species = [electrons, population(1, 4, [2.5, 6.0], (0, 0, 0), 1, 3)]
    source = (pair_rate = 24, pair_capacity = 4, pair_weight = 1 / 2, velocity = (1 / 8, 0, 0))
    g = FourierGrid((8,), (8.0,))
    return PairedEMPICStepper(g, species; source..., birth_limit = 2, seed = 11), species
end

@testset "Pair births account for charge, energy, momentum and the reservoir" begin
    st, species = paired()
    init!(st, species)
    h, v = 1 / 16, 1 / 8
    # 24 pairs per unit time give 1.5, 3, 4.5 and 6 due pairs, of which 4 exist.
    for (n, born) in enumerate((1, 3, 4, 4))
        n == 2 && rejects(st, species, 1 / 4, "birth limit")
        new = (nparticles(species[1])+1):(2+born)
        step!(st, species, h)
        source = electromagnetic_diagnostics(st, species).source
        @test source.born == born && source.remaining == 4 - born
        @test all(ps -> nparticles(ps) == 2 + born, species)
        @test iszero(sum(ps -> Q(ps.q) * sum(Q, ps.weight), species))
        mass = Q(5 // 2) * born
        @test source.transfer.kinetic_energy == mass * Q(v)^2 / 2
        @test source.transfer.momentum == (mass * Q(v), 0, 0)

        # A 1D electrostatic motion has no magnetic field. The stored birth
        # velocity lies half a step behind v in the endpoint electric field.
        @test species[1].x[1][new] == species[2].x[1][new]
        energy = momentum = zero(Q)
        for (row, ps) in enumerate(species)
            sampled = ntuple(_ -> zeros(nparticles(ps)), 3)
            gather_vector!(sampled, st.inner.E, ps, st.inner.g, CIC())
            @test ps.id[new] == 4 .+ 2 .* (new .- 3) .+ row && all(==(1 / 2), ps.weight[new])
            for p in new
                kick = h / 2 * ps.q / ps.m * sampled[1][p]
                @test !iszero(kick) && abs(ps.v[1][p] - (v - kick)) <= 8eps()
                energy += Q(ps.m) * (Q(ps.v[1][p])^2 - Q(v)^2) / 4
                momentum += Q(ps.m) * (Q(ps.v[1][p]) - Q(v)) / 2
            end
        end
        birth = source.last_birth
        @test birth.born == length(new) && birth.carried_energy_change == energy
        @test birth.carried_momentum_change == (momentum, 0, 0)
        # The targets hold no births yet, so loading must grow them by three pairs.
        n == 2 && continues(paired(), paired(), st, species, 0)
    end
end
end # module
