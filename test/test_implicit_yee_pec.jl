# Uniform PEC cavities with reflecting plates, checked against direct cloud integrals.
module ImplicitYeePECTests
using HybridPlasmaPIC, Test
const N = 4                                 # unit cells, so the plates are at 0 and 4
const HALF = 0.625
const C = 3.0
const DUAL = [0.5, 1.0, 1.0, 1.0, 0.5]
const BACKGROUND = 0.125

# Simpson's rule is exact for the cubic integrands between breakpoints.
function simpson(f, low, high, breaks)
    high > low || return 0.0
    points = sort!(unique!([low; filter(b -> low < b < high, collect(Float64, breaks)); high]))
    return sum(1:(length(points)-1)) do i
        a, b = points[i], points[i+1]
        (b - a) * (f(a) + 4 * f((a + b) / 2) + f(b)) / 6
    end
end

cloud(s) = (HALF - abs(s)) / HALF^2
# Linear nodal basis, continued as a constant beyond each plate.
function hat(i, s)
    distance = s - (i - 1)
    beyond = (i == 1 && distance < 0) || (i == N + 1 && distance > 0)
    return beyond ? 1.0 : max(0.0, 1 - abs(distance))
end
cell_share(i, x) = simpson(s -> cloud(s - x), max(i - 1, x - HALF), min(i, x + HALF), (x,))
node_share(i, x) = simpson(s -> cloud(s - x) * hat(i, s), x - HALF, x + HALF, [x; 0:N])
function path_mean(f, x, y)
    x == y && return f(x)
    breaks = [0:N; (0:N) .- HALF; (0:N) .+ HALF]
    return simpson(f, min(x, y), max(x, y), breaks) / abs(y - x)
end

# Straight legs (from, to, fraction of the interval, normal parity) between reflections.
function reflected_legs(x, travel)
    stop = x + travel
    low, high = minmax(x, stop)
    walls = filter(wall -> low < wall < high, N .* (floor(Int, low / N):ceil(Int, high / N)))
    travel < 0 && reverse!(walls)
    cuts = [x; walls; stop]
    legs = NamedTuple{(:from, :to, :fraction, :parity),Tuple{Float64,Float64,Float64,Int}}[]
    from, parity = x, 1
    for i = 1:(length(cuts)-1)
        span = cuts[i+1] - cuts[i]
        to = from + parity * span
        push!(legs, (; from, to, fraction = iszero(travel) ? 1.0 : span / travel, parity))
        from, parity = to, -parity
    end
    return legs
end

cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
gamma(u, relativistic) = relativistic ? sqrt(1 + sum(abs2, u) / C^2) : 1.0
velocity(v, p) = ntuple(c -> v[c][p], 3)
momentum(species) =
    sum(species) do ps
        sum(p -> ps.m * ps.weight[p] .* collect(velocity(ps.v, p)), eachindex(ps.weight))
    end
function energy(species, E, B, relativistic)
    kinetic = sum(species) do ps
        sum(eachindex(ps.weight)) do p
            u = velocity(ps.v, p)
            ps.m * ps.weight[p] * sum(abs2, u) / (1 + gamma(u, relativistic))
        end
    end
    electric = sum(abs2, E[1]) + sum(DUAL .* (E[2] .^ 2 .+ E[3] .^ 2))
    return kinetic + (electric + C^2 * (sum(abs2, B[2]) + sum(abs2, B[3]))) / 2
end
function charge(species)
    return map(1:(N+1)) do i
        mobile = sum(species) do ps
            sum(p -> ps.q * ps.weight[p] * node_share(i, ps.x[1][p]), eachindex(ps.weight))
        end
        mobile + DUAL[i] * BACKGROUND
    end
end

function population(q, m, x, v, weights)
    ps = ParticleSet{1,Float64}(length(x); q, m)
    ps.x[1] .= x
    ps.weight .= weights
    foreach(c -> ps.v[c] .= getindex.(v, c), 1:3)
    return ps
end
# The plasma carries a net charge, which the plates balance.
function plasma(fast; counts = (3, 2))
    electrons = [(-2.0, 0.2, 0.3), (0.5, 0.4, 0.2), (fast, 0.6, 0.1)]
    ions = [(-0.3, 0.0, 0.3), (0.3, 0.2, 0.2)]
    e, i = map(n -> 1:n, counts)
    return [
        population(-1.0, 1.0, [0.3, 1.45, 3.7][e], electrons[e], 0.25 .+ e ./ 32),
        population(1.0, 2.0, [0.9, 2.4][i], ions[i], 0.25 .+ i ./ 32),
    ]
end
function cavity(species; options...)
    st = ImplicitYeeEMPICStepper(
        YeeGrid((N,), (Float64(N),); boundaries = (:pec,)),
        species;
        shape = YeeTriangularCloud(HALF),
        c = C,
        background_charge = BACKGROUND,
        particle_boundary = :specular,
        nonlinear_rtol = 1e-13,
        options...,
    )
    st.fields.E[1] .= 0.1
    st.fields.E[2][2:N] .= [0.2, -0.1, 0.15]
    st.fields.E[3][2:N] .= [-0.05, 0.1, 0.2]
    st.fields.B[2] .= [0.02, -0.04, 0.03, 0.01]
    st.fields.B[3] .= [0.05, 0.01, -0.03, 0.04]
    return init!(st, species)
end
state(st, species) = deepcopy((
    st.fields.E,
    st.fields.B,
    st.J,
    st.charge_np1,
    st.time[],
    st.step[],
    [(ps.x, ps.v, ps.weight) for ps in species],
    implicit_yee_em_diagnostics(st, species).specular_wall,
))

function check_step(st, species, fields, opening, dt, relativistic)
    close(a) = maximum(abs, a) <= 1e-10
    E0, B0 = fields
    E, B = map((a, b) -> (a .+ b) ./ 2, (E0, B0), (st.fields.E, st.fields.B))
    current = map(zero, E0)
    solution = st.orbit_phase.opening.solution
    result = implicit_yee_em_diagnostics(st, species)
    wall = result.specular_wall
    impulses, lorentz = [0.0, 0.0], zeros(3)
    contact = row = 0
    for (s, (old, new)) in enumerate(zip(opening, species))
        n = nparticles(old)
        for p = 1:n
            u0 = velocity(old.v, p)
            # The unknown is the velocity before any reflection of its normal part.
            u1 = ntuple(c -> solution[row+(c-1)*n+p], 3)
            V = (u0 .+ u1) ./ (gamma(u0, relativistic) + gamma(u1, relativistic))
            mass, amount = old.m * old.weight[p], old.q * old.weight[p]
            chart = u0
            legs = reflected_legs(old.x[1][p], dt * V[1])
            elapsed = 0.0
            for (ordinal, leg) in enumerate(legs)
                cells = [path_mean(x -> cell_share(i, x), leg.from, leg.to) for i = 1:N]
                nodes = [path_mean(x -> node_share(i, x), leg.from, leg.to) for i = 1:(N+1)]
                flip = (leg.parity, 1, 1)
                electric = flip .* (sum(cells .* E[1]), sum(nodes .* E[2]), sum(nodes .* E[3]))
                magnetic = leg.parity .* (0.0, sum(cells .* B[2]), sum(cells .* B[3]))
                factor = leg.fraction * dt * old.q / old.m
                kick = factor .* (electric .+ cross3(V, magnetic))
                chart = chart .+ kick
                lorentz .+= mass .* flip .* kick
                current[1] .+= (amount * leg.fraction * leg.parity * V[1]) .* cells
                for c = 2:3
                    current[c][2:N] .+= (amount * leg.fraction * V[c]) .* nodes[2:N]
                end
                elapsed += leg.fraction
                ordinal == length(legs) && continue
                event = wall.contacts[contact+=1]
                side = leg.to < N / 2 ? 1 : 2
                incoming = flip .* chart
                @test (event.population, event.slot, event.ordinal) == (s, p, ordinal)
                @test event.side == side && close(event.fraction - elapsed)
                @test close(event.incoming .- incoming)
                @test close(event.impulse - 2 * mass * incoming[1])
                impulses[side] += 2 * mass * incoming[1]
            end
            final = last(legs)
            @test close(u1 .- chart)
            @test close(new.x[1][p] - final.to)
            @test velocity(new.v, p) == (final.parity, 1, 1) .* u1
        end
        row += 3n
    end
    @test contact == length(wall.contacts) == sum(wall.counts)
    @test close(wall.wall_impulse .- impulses) && close(wall.lorentz_impulse .- lorentz)
    change = momentum(species) .- momentum(opening)
    @test close(change .+ [sum(impulses), 0.0, 0.0] .- lorentz)
    @test all(iszero, wall.wall_work)

    inner = 2:N
    @test all(c -> close(st.J[c] .- current[c]), 1:3)
    @test close(st.fields.E[1] .- E0[1] .+ dt .* current[1])
    for (c, rotation) in ((2, -diff(B[3])), (3, diff(B[2])))
        expected = dt .* (C^2 .* rotation .- current[c][inner])
        @test close((st.fields.E[c].-E0[c])[inner] .- expected)
        @test iszero(st.fields.E[c][1]) && iszero(st.fields.E[c][N+1])
    end
    @test close(st.fields.B[2] .- B0[2] .- dt .* diff(E[3]))
    @test close(st.fields.B[3] .- B0[3] .+ dt .* diff(E[2]))
    rho = charge(species)
    @test close(st.charge_np1 .- rho)
    @test close(diff(st.fields.E[1]) .- rho[inner])
    # Reflections carry no charge onto the plates.
    plates = (st.fields.E[1][1] - rho[1], -st.fields.E[1][N] - rho[N+1])
    @test close(result.surface_charge .- plates) && close(result.surface_charge_change)
    @test close(result.conductor_charge_balance)
    after = energy(species, st.fields.E, st.fields.B, relativistic)
    @test close(after - energy(opening, E0, B0, relativistic))
    return wall.counts
end

@testset "Reflecting cavity, $kinematics" for (kinematics, fast, contacts) in (
    (:nonrelativistic, 36.0, ((2, 2), (1, 0))),
    (:relativistic, 30.0, ((1, 1), (0, 0))),
)
    relativistic = kinematics === :relativistic
    species = plasma(fast)
    st = cavity(species; kinematics)
    function checked_step(dt)
        fields, opening = deepcopy((st.fields.E, st.fields.B)), deepcopy(species)
        step!(st, species, dt)
        return check_step(st, species, fields, opening, dt, relativistic)
    end
    @test checked_step(1 / 4) == contacts[1]

    twins = map(1:2) do _
        others = plasma(fast; counts = (1, 2))
        (cavity(others; kinematics), others)
    end
    strays = plasma(fast)
    wrong = cavity(strays; kinematics, max_wall_contacts = 8)
    untouched = state(wrong, strays)
    mktempdir() do directory
        raw, archive = joinpath(directory, "cavity.chk"), joinpath(directory, "cavity.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        load_checkpoint!(twins[1]..., raw)
        load_archive!(twins[2]..., archive)
        @test_throws ArgumentError load_checkpoint!(wrong, strays, raw)
    end
    @test isequal(state(wrong, strays), untouched)
    @test all(twin -> isequal(state(twin...), state(st, species)), twins)
    @test checked_step(1 / 8) == contacts[2]
    foreach(twin -> step!(twin..., 1 / 8), twins)
    @test all(twin -> isequal(state(twin...), state(st, species)), twins)
end

@testset "Contact budget" begin
    # The fastest electron meets the plates three times.
    species = plasma(36.0)
    st = cavity(species; max_wall_contacts = 3)
    step!(st, species, 1 / 4)
    @test implicit_yee_em_diagnostics(st, species).specular_wall.counts == (2, 2)
    strays = plasma(36.0)
    short = cavity(strays; max_wall_contacts = 2)
    before = state(short, strays)
    @test_throws ImplicitEMConvergenceError step!(short, strays, 1 / 4)
    @test isequal(state(short, strays), before)
end

@testset "Contacts at the ends of a step" begin
    # Heavy markers keep their speed. One reaches a plate exactly at the closing time
    # and the other starts on a plate while moving outward.
    weights = [1 / 4, 1 / 2]
    markers = population(1.0, 2.0^60, [3.0, 0.0], [(4.0, 0.0, 0.0), (-2.0, 0.0, 0.0)], weights)
    species = [markers]
    st = cavity(species)
    step!(st, species, 1 / 4)
    @test markers.x[1] == [4.0, 0.5] && markers.v[1] == [-4.0, 2.0]
    wall = implicit_yee_em_diagnostics(st, species).specular_wall
    @test wall.counts == (1, 1)
    @test [(event.side, event.fraction) for event in wall.contacts] == [(2, 1), (1, 0)]
    @test all(wall.wall_impulse .≈ 2.0^61 .* (-2 * weights[2], 4 * weights[1]))
    step!(st, species, 1 / 4)
    @test markers.x[1] == [3.0, 1.0] && markers.v[1] == [-4.0, 2.0]
    @test implicit_yee_em_diagnostics(st, species).specular_wall.counts == (0, 0)
end

@testset "Vacuum modes of a uniform cavity" begin
    # Mode k of the discrete curl pair has frequency 2c sin(kπ/2n) on unit cells. The
    # midpoint rule turns its phase by 2 atan(ω dt/2) per step.
    n, dt, steps = 8, 1 / 8, 3
    vacuum = [ParticleSet{1,Float64}(0; q = 1.0, m = 1.0)]
    st = ImplicitYeeEMPICStepper(
        YeeGrid((n,), (Float64(n),); boundaries = (:pec,)),
        vacuum;
        shape = YeeTriangularCloud(0.5),
        c = C,
        particle_boundary = :reject,
        nonlinear_rtol = 1e-13,
    )
    modes = map(k -> [0.0; sinpi.(k .* (1:(n-1)) ./ n); 0.0], (1, 3))
    foreach((c, mode) -> copyto!(st.fields.E[c], mode), (2, 3), modes)
    init!(st, vacuum)
    foreach(_ -> step!(st, vacuum, dt), 1:steps)
    for (c, k, mode, sign) in zip((2, 3), (1, 3), modes, (-1, 1))
        frequency = 2 * C * sinpi(k / 2n)
        phase = 2 * steps * atan(frequency * dt / 2)
        @test st.fields.E[c] ≈ cos(phase) .* mode atol = 1e-10
        @test st.fields.B[5-c] ≈ (sign * sin(phase) / frequency) .* diff(mode) atol = 1e-10
    end
end
end
