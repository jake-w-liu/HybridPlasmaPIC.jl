# The weight bath of the gyrokinetic slab. At the end of a step, each row of the bath moves the
# weights of one population towards a Maxwellian and keeps everything else of its markers.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const L, B0, QUANTUM = (4.0, 4.0, 3.0), 2.0, 2.0^-20
const IONS = (
    rate = 1.0,
    temperature = 0.5,
    drift = 0.25,
    quantum = QUANTUM,
    phase_volumes = collect(1 .+ (1:8) ./ 8),
)
const ELECTRONS =
    (rate = 0.5, temperature = 0.2, drift = -0.125, quantum = 2QUANTUM, phase_volumes = ones(8))
const ROWS = (IONS, ELECTRONS)
# This permittivity suppresses the fields, so that the velocities do not change.
const FIELD_FREE = 2.0^80

function slab(species; weight_bath = ROWS, permittivity = 1.0)
    options = (; B0, permittivity, weight_bath, polarization = :local_perpendicular)
    grid = FourierGrid((3, 3, 3), L)
    return init!(SlabGyrokineticPIC(grid, species; options..., nring = 4, field_rtol = 1e-11))
end
function loaded(change = identity; options...)
    species = [GyrocentreSet{Float64}(8; q, m) for (q, m) in ((1, 1), (-1, 0.25))]
    for (p, pitch) in zip(species, ((0.37, 0.91, 0.53), (0.61, 0.29, 0.83))), d = 1:3
        p.X[d] .= mod.(pitch[d] .* (1:8), L[d])
    end
    species[1].vpar .= (-0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9)
    species[2].vpar .= (-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2)
    species[1].mu .= (1:8) ./ 64
    species[2].mu .= (8:-1:1) ./ 128
    change(species)
    return slab(species; options...)
end
advance!(st, dt = 0.25) = step!(st, st.owners, dt)

# The law in extended precision: blend the weights with a Maxwellian of the same number, then
# round their cumulative sums to whole quanta.
function relaxed(p, row, weights, dt)
    energy = @. p.m * (big(p.vpar) - row.drift)^2 / 2 + big(p.mu) * B0
    target = row.phase_volumes .* exp.(-(energy .- minimum(energy)) ./ row.temperature)
    fraction, number = -expm1(-big(row.rate) * dt), sum(big, weights)
    blend = (1 - fraction) .* weights .+ fraction * number .* target ./ sum(target)
    return Float64.(diff([0; round.(BigInt, cumsum(blend) ./ row.quantum)]) .* row.quantum)
end

@testset "The bath relaxes the weights, and the field follows them" begin
    st, free = loaded(), loaded(; weight_bath = nothing)
    foreach(advance!, (st, free))
    for (p, f, row) in zip(st.owners, free.owners, ROWS)
        @test (p.X, p.vpar, p.mu) == (f.X, f.vpar, f.mu)
        @test p.weight == relaxed(p, row, ones(8), 0.25) != ones(8)
        @test sum(p.weight) == 8
    end
    fresh = slab(deepcopy(st.owners); weight_bath = nothing)
    @test st.rho_gc == fresh.rho_gc
    @test st.phi ≈ fresh.phi rtol = 1e-9
    @test !isapprox(st.phi, free.phi; rtol = 1e-3)

    after, before = slab_gyrokinetic_diagnostics(st), slab_gyrokinetic_diagnostics(free)
    field(d) = d.energy.polarization + d.energy.vacuum_electric
    changes = (
        parallel_energy = after.energy.parallel - before.energy.parallel,
        perpendicular_energy = after.energy.magnetic_moment - before.energy.magnetic_moment,
        field_energy = field(after) - field(before),
        parallel_momentum = after.parallel_momentum - before.parallel_momentum,
    )
    transfer = after.weight_bath.last_transfer
    @test keys(transfer) == keys(changes) && all(!iszero, transfer)
    @test maximum(abs, Float64.(Tuple(transfer)) .- Tuple(changes)) <= 1e-12
    @test after.weight_bath.total_transfer == transfer

    opening = [copy(p.weight) for p in st.owners]
    advance!(st)
    for (p, row, weights) in zip(st.owners, ROWS, opening)
        @test p.weight == relaxed(p, row, weights, 0.25)
    end
    bath = slab_gyrokinetic_diagnostics(st).weight_bath
    @test bath.total_transfer == map(+, transfer, bath.last_transfer)
    @test all(iszero, slab_gyrokinetic_diagnostics(init!(st)).weight_bath.total_transfer)
end

@testset "A row relaxes across tiny exponentials, completely or not at all" begin
    # The energies are 0, 597 and 4608 temperatures. The phase volume of the second marker
    # makes up for its exponential, and that of the third one does not.
    ions, electron = GyrocentreSet{Float64}(3; q = 1), GyrocentreSet{Float64}(1; q = -1)
    ions.vpar .= (0, 1.08, 3)
    electron.weight .= 3
    volumes = [1, 2.0^861, 2.0^1000]
    cold = (; IONS..., temperature = 2.0^-10, drift = 0.0, phase_volumes = volumes)
    st = slab([ions, electron]; weight_bath = [cold, nothing], permittivity = FIELD_FREE)
    advance!(st, 1.0)
    @test ions.weight == relaxed(ions, cold, ones(3), 1.0)
    @test ions.weight[1] > 1 && 0.5 < ions.weight[2] < 1.5 && ions.weight[3] < 0.5
    @test electron.weight == [3]

    # After many relaxation times only the Maxwellian is left, and it stays.
    rows = map(row -> (; row..., rate = 2.0^12), ROWS)
    st = loaded(; weight_bath = rows, permittivity = FIELD_FREE)
    for transferred in (true, false)
        advance!(st)
        for (p, row) in zip(st.owners, rows)
            @test p.weight == relaxed(p, row, ones(8), Inf)
        end
        transfer = slab_gyrokinetic_diagnostics(st).weight_bath.last_transfer
        @test any(!iszero, transfer) == transferred
    end

    # A change by less than half a quantum is no change, also for the field.
    st = loaded(; weight_bath = map(row -> (; row..., rate = 2.0^-23), ROWS))
    free = loaded(; weight_bath = nothing)
    foreach(advance!, (st, free))
    @test all(p.weight == ones(8) for p in st.owners) && st.phi == free.phi
    @test all(iszero, slab_gyrokinetic_diagnostics(st).weight_bath.last_transfer)
    state = H._checkpoint_state(st, st.owners)
    state.weight_history.opening.phi[1] += 1
    message = "unchanged weight bath must retain its opening field"
    check_rejected(() -> H._restore_checkpoint_state!(st, st.owners, state), message, st)
end

# A saved state with a changed record of the transfers. One unit of energy more is wrong.
record(s; changes...) = (; s..., weight_history = merge(s.weight_history, (; changes...)))
function more(s, names...; energy = 1)
    raised(t) = merge(t, (; field_energy = t.field_energy + energy))
    return record(s; (name => raised(s.weight_history[name]) for name in names)...)
end
opening(s) = s.weight_history.opening

@testset "A restart repeats the bath, and a damaged checkpoint changes nothing" begin
    # Before the first step there is no transfer yet.
    st, twin = loaded(), loaded(species -> species[1].vpar .= 0)
    H._restore_checkpoint_state!(twin, twin.owners, H._checkpoint_state(st, st.owners))
    @test isempty(differences(saved_state(twin), saved_state(st)))
    check_restart(
        loaded,
        advance!;
        refused = [
            "marker IDs differ from its bath" => s -> (s.populations[1].id[1] = 99; s),
            "exceeds its exact species number" => s -> (s.populations[1].weight[1] += 1; s),
            "exact species number differs" => s -> (s.populations[1].weight[1] -= QUANTUM; s),
            "weight row is invalid" => s -> (opening(s).weights[1][1] = NaN; s),
            "opening layout differs" => s -> (opening(s).phi[1] = NaN; s),
            "transfer is invalid" => s -> record(s; prior = nothing),
            "transfer is invalid" => s -> more(s, :prior; energy = 1 // 0),
            "transfer does not reconcile" => s -> more(s, :total),
            "first weight bath step cannot" => s -> more(s, :prior, :total),
            "initial weight bath cannot" => s -> (; s..., time = 0.0, step = 0, last_dt = 0.0),
            "differ from latest bath replay" =>
                s -> (opening(s).weights[1][1:2] .+= (0.25, -0.25); s),
            "work differs from replay" => s -> more(s, :last, :total),
        ],
    )
end

@testset "The bath names each unusable input" begin
    row(; changes...) = loaded(; weight_bath = (merge(IONS, (; changes...)), nothing))
    shifted = view([ELECTRONS, IONS, ELECTRONS], Base.IdentityUnitRange(2:3))
    check_inputs(
        "one declaration per ordered population" => () -> loaded(; weight_bath = (IONS,)),
        "offset arrays are not supported" => () -> loaded(; weight_bath = shifted),
        "at least one active population" => () -> loaded(; weight_bath = (nothing, nothing)),
        "rows require rate, temperature" => () -> row(; time = 1),
        "scalar parameters must be real" => () -> row(; rate = "1"),
        "rate must be finite and positive" => () -> row(; rate = 0.0),
        "temperature must be finite and positive" => () -> row(; temperature = 0.0),
        "drift must be finite" => () -> row(; drift = NaN),
        "quantum must be finite and positive" => () -> row(; quantum = 0.0),
        "quantum must be a power of two" => () -> row(; quantum = 3QUANTUM),
        "one positive phase volume per marker" => () -> row(; phase_volumes = ones(7)),
        "phase volume must be finite and positive" => () -> row(; phase_volumes = zeros(8)),
        "distinct positive marker IDs" => () -> loaded(species -> species[1].id[1] = 0),
        "distinct positive marker IDs" => () -> loaded(species -> species[1].id[1] = 2),
        "nonnegative multiple of its quantum" =>
            () -> loaded(species -> foreach(p -> p.weight .+= QUANTUM / 2, species)),
        "exceeds its exact represented quantum" => () -> row(; quantum = 2.0^-51),
    )
    # The largest number of quanta is 2^53.
    @test row(; quantum = 2.0^-50) isa SlabGyrokineticPIC
    for (message, change) in (
        ("quadrature or marker IDs changed", st -> st.owners[1].id[1] = 99),
        ("bath work layout differs", st -> pop!(st.weight_bath.previous)),
        ("bath marker work layout differs", st -> pop!(st.weight_bath.previous[1])),
    )
        st = loaded()
        change(st)
        @test_throws message advance!(st)
    end
end
