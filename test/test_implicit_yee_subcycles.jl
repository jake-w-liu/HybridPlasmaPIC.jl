# Subcycled orbits checked against direct cloud integrals along every leg.
module ImplicitYeeSubcycleTests
using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const CELLS = 4
const SPACING = (1.0, 0.5, 0.25)
const HALF = (0.625, 0.25, 0.125)
const C = 3.0
const COUNTS = (4, 2)

# Ten equally spaced points integrate degree nine exactly. That is the largest degree
# along a leg, reached by the product of three cubic nodal shares.
const POINTS = [Q(j // 9) for j = 0:9]
const WEIGHTS = Float64.([x^k for k = 0:9, x in POINTS] \ [Q(1 // (k + 1)) for k = 0:9])

# Simpson's rule is exact for the cubic integrands between breakpoints.
function simpson(f, low, high, breaks)
    high > low || return 0.0
    points = sort!(unique!([low; filter(b -> low < b < high, collect(breaks)); high]))
    return sum(1:(length(points)-1)) do i
        a, b = points[i], points[i+1]
        (b - a) * (f(a) + 4 * f((a + b) / 2) + f(b)) / 6
    end
end

# Cloud shares of the cells (half = true) or of the linear nodal basis on axis d.
function shares(position, d, half)
    h, a, period = SPACING[d], HALF[d], CELLS * SPACING[d]
    x = mod(position, period)
    return map(1:CELLS) do i
        sum(-1:1) do image
            node = (i - 1) * h + image * period
            basis(s) = half ? 1.0 : 1 - abs(s - node) / h
            cloud(s) = (a - abs(s - x)) / a^2
            low, high = max(x - a, half ? node : node - h), min(x + a, node + h)
            simpson(s -> cloud(s) * basis(s), low, high, (x, node))
        end
    end
end

# Path averages of every staggered share product on the leg from x to y.
function leg_means(x::NTuple{D}, y) where {D}
    travel = y .- x
    knots = [0.0, 1.0]
    for d = 1:D, offset in (-HALF[d], 0.0, HALF[d])
        iszero(travel[d]) && continue
        low, high = minmax(x[d] + offset, y[d] + offset) ./ SPACING[d]
        for j = ceil(Int, low):floor(Int, high)
            push!(knots, clamp((j * SPACING[d] - offset - x[d]) / travel[d], 0.0, 1.0))
        end
    end
    sort!(unique!(knots))
    box = CartesianIndices(ntuple(_ -> CELLS, D))
    staggers = vec(collect(Iterators.product(ntuple(_ -> (false, true), D)...)))
    means = Dict(half => zeros(size(box)) for half in staggers)
    for (start, stop) in zip(knots[1:(end-1)], knots[2:end]), (point, weight) in zip(0:9, WEIGHTS)
        position = x .+ (start + (stop - start) * point / 9) .* travel
        rows = ntuple(d -> (shares(position[d], d, false), shares(position[d], d, true)), D)
        for half in staggers, I in box
            product = prod(ntuple(d -> rows[d][1+half[d]][I[d]], D))
            means[half][I] += (stop - start) * weight * product
        end
    end
    return means
end

cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
function slope(a::Array{Float64,D}, d, forward) where {D}
    d > D && return zero(a)
    shift = ntuple(k -> k == d ? 1 : 0, D)
    return (forward ? circshift(a, .-shift) .- a : a .- circshift(a, shift)) ./ SPACING[d]
end
function curl(F, c, forward)
    next, last = mod1(c + 1, 3), mod1(c + 2, 3)
    return slope(F[last], next, forward) .- slope(F[next], last, forward)
end

gamma(u, relativistic) = relativistic ? sqrt(1 + sum(abs2, u) / C^2) : one(sum(u))
velocity(ps, p) = ntuple(c -> ps.v[c][p], 3)
function kinetic(species, relativistic, convert = identity)
    return sum(species) do ps
        sum(eachindex(ps.weight)) do p
            u = convert.(velocity(ps, p))
            convert(ps.m) * ps.weight[p] * sum(abs2, u) / (1 + gamma(u, relativistic))
        end
    end
end
field_energy(E, B, volume) =
    volume * (sum(a -> sum(abs2, a), E) + C^2 * sum(a -> sum(abs2, a), B)) / 2

positions(st) = H._pyee_orbit_axes(st.orbit_phase.positions)
state(st, species) = deepcopy((
    st.fields.E,
    st.fields.B,
    st.J,
    st.charge_np1,
    positions(st),
    st.time[],
    st.step[],
    [(ps.x, ps.v, ps.weight) for ps in species],
))

# Rebuild one accepted step from the stored leg velocities. Returns the longest leg in
# periods of its axis.
function check_step(st, species, before, dt, relativistic; tolerance = 1e-9)
    E0, B0, _, _, x0, _, _, particles = before
    D = ndims(E0[1])
    volume = prod(SPACING[1:D])
    period = CELLS .* SPACING[1:D]
    close(a) = maximum(abs, a) <= tolerance
    E, B = map((a, b) -> (a .+ b) ./ 2, (E0, B0), (st.fields.E, st.fields.B))
    solution = st.orbit_phase.interval.solution
    current = map(zero, E0)
    charge = zero(E0[1])
    marker = row = 0
    longest = 0.0
    for (ps, (_, v0, _), count) in zip(species, particles, COUNTS)
        n, tau = nparticles(ps), dt / count
        for p = 1:n
            x = ntuple(d -> Float64(x0[d][marker+p]), D)
            u = ntuple(c -> v0[c][p], 3)
            amount = ps.q * ps.weight[p]
            for leg = 1:count
                block = row + 3n * (leg - 1)
                next = ntuple(c -> solution[block+(c-1)*n+p], 3)
                V = (u .+ next) ./ (gamma(u, relativistic) + gamma(next, relativistic))
                y = x .+ tau .* V[1:D]
                means = leg_means(x, y)
                basis(c, electric) = means[ntuple(d -> (d == c) == electric, D)]
                force =
                    ntuple(c -> dot(E[c], basis(c, true)), 3) .+
                    cross3(V, ntuple(c -> dot(B[c], basis(c, false)), 3))
                @test close(next .- u .- (tau * ps.q / ps.m) .* force)
                for c = 1:3
                    current[c] .+= (amount * V[c] / (count * volume)) .* basis(c, true)
                end
                longest = max(longest, maximum(abs.(y .- x) ./ period))
                x, u = y, next
            end
            @test u == velocity(ps, p)
            @test close(ntuple(d -> rem(x[d] - ps.x[d][p], period[d], RoundNearest), D))
            rows = ntuple(d -> shares(x[d], d, false), D)
            for I in CartesianIndices(charge)
                charge[I] += amount * prod(ntuple(d -> rows[d][I[d]], D))
            end
        end
        marker += n
        row += 3n * count
    end
    for c = 1:3
        @test close(st.J[c] .- current[c])
        @test close(st.fields.E[c] .- E0[c] .- dt .* (C^2 .* curl(B, c, false) .- current[c]))
        @test close(st.fields.B[c] .- B0[c] .+ dt .* curl(E, c, true))
    end
    @test close(st.charge_np1 .- charge)
    @test close(volume .* sum(d -> slope(st.fields.E[d], d, false), 1:D) .- charge)
    opening = map((ps, (_, v, w)) -> (; ps.q, ps.m, v, weight = w), species, particles)
    total(set, e, b) = kinetic(set, relativistic) + field_energy(e, b, volume)
    @test close(total(species, st.fields.E, st.fields.B) - total(opening, E0, B0))
    return longest
end

const ELECTRONS = ((0.1, 0.9, 0.4), (1.3, 0.2, 0.7), (3.7, 1.6, 0.1))
const IONS = ((2.2, 0.3, 0.55), (0.6, 1.9, 0.95))
const ELECTRON_VELOCITY = ((-1.5, 0.4, 0.2), (1.2, -0.8, 0.5), (0.9, 1.1, -0.6))
const ION_VELOCITY = ((0.7, -0.3, 0.4), (-0.5, 0.6, -0.2))
function population(D, q, m, x, v, weights)
    ps = ParticleSet{D,Float64}(length(weights); q, m)
    for p in eachindex(weights)
        ps.weight[p] = weights[p]
        foreach(d -> ps.x[d][p] = x[p][d], 1:D)
        foreach(c -> ps.v[c][p] = v[p][c], 1:3)
    end
    return ps
end
function plasma(D; electron = ELECTRON_VELOCITY, ion = ION_VELOCITY, small = false)
    weights = small ? ((1 / 4, 1 / 4), (1 / 2,)) : ((1 / 4, 1 / 8, 1 / 8), (1 / 4, 1 / 4))
    return [
        population(D, -1.0, 1.0, ELECTRONS, electron, weights[1]),
        population(D, 1.0, 2.0, IONS, ion, weights[2]),
    ]
end

function model(species; options...)
    D = length(species[1].x)
    clouds = ntuple(d -> YeeTriangularCloud(HALF[d]), D)
    boundaries = ntuple(_ -> :periodic, D)
    st = ImplicitYeeEMPICStepper(
        YeeGrid(ntuple(_ -> CELLS, D), CELLS .* SPACING[1:D]; boundaries),
        species;
        shape = D == 1 ? only(clouds) : clouds,
        c = C,
        subcycles = COUNTS,
        nonlinear_rtol = 1e-13,
        options...,
    )
    for c = 1:3, I in CartesianIndices(st.fields.E[c])
        st.fields.E[c][I] = mod(7 * I[1] + 3 * I[D] + 2c, 5) / 32
        # B_c does not depend on x_c, so its divergence vanishes.
        varying = sum(d -> d == c ? 0.0 : mod(I[d] * (c + d), 4) / 64, 1:D)
        st.fields.B[c][I] = c / 16 + varying
    end
    return init!(st, species)
end

@testset "Direct leg integrals, $(D)D $kinematics" for (D, kinematics) in (
    (1, :nonrelativistic),
    (1, :relativistic),
    (2, :nonrelativistic),
    (2, :relativistic),
    (3, :relativistic),
)
    relativistic = kinematics === :relativistic
    preconditioner = D == 3 ? :vacuum_maxwell : :identity
    # One ion travels more than a period in every leg of the first step.
    fast = D == 1 && !relativistic
    ion = fast ? ((36.0, -0.3, 0.4), ION_VELOCITY[2]) : ION_VELOCITY
    species = plasma(D; ion)
    st = model(species; kinematics, preconditioner)
    before = state(st, species)
    step!(st, species, 1 / 4)
    longest = check_step(st, species, before, 1 / 4, relativistic)
    @test (longest > 1) == fast
    @test any(a -> any(!iszero, a), st.J)

    # The destinations start with other particle counts.
    twins = map(1:2) do _
        others = plasma(D; small = true)
        (model(others; kinematics, preconditioner), others)
    end
    swapped = plasma(D)
    wrong = model(swapped; kinematics, preconditioner, subcycles = reverse(COUNTS))
    untouched = state(wrong, swapped)
    mktempdir() do directory
        raw, archive = joinpath(directory, "orbit.chk"), joinpath(directory, "orbit.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        load_checkpoint!(twins[1]..., raw)
        load_archive!(twins[2]..., archive)
        @test_throws ArgumentError load_checkpoint!(wrong, swapped, raw)
    end
    @test isequal(state(wrong, swapped), untouched)
    @test all(twin -> isequal(state(twin...), state(st, species)), twins)
    if D < 3
        before = state(st, species)
        step!(st, species, 1 / 8)
        check_step(st, species, before, 1 / 8, relativistic)
        foreach(twin -> step!(twin..., 1 / 8), twins)
        @test all(twin -> isequal(state(twin...), state(st, species)), twins)
    end
end

# One marker of each species per cell keeps the plasma uniform. The legs and the
# electric field then obey a small linear system with a constant magnetic field.
@testset "Variable steps of a cold magnetized plasma" begin
    field = (1 / 2, 1 / 4, -1 / 8)
    charges, masses = (-1, 1), (1, 2)
    velocities = [Q.([-20, 1 // 2, 1 // 4]), Q.([5, -1 // 4, 1 // 2])]
    electric = zeros(Q, 3)
    travelled = zeros(Q, 2)
    species = map(1:2) do s
        sites = ntuple(i -> (i - 3 / 4,), CELLS)
        start = ntuple(_ -> Float64.(velocities[s]), CELLS)
        population(1, Float64(charges[s]), Float64(masses[s]), sites, start, ones(CELLS))
    end
    st = ImplicitYeeEMPICStepper(
        YeeGrid((CELLS,), (Float64(CELLS),); boundaries = (:periodic,)),
        species;
        shape = YeeTriangularCloud(1.0),
        c = C,
        subcycles = COUNTS,
        nonlinear_rtol = 1e-13,
    )
    foreach(fill!, st.fields.B, field)
    init!(st, species)

    b1, b2, b3 = Q.(field)
    turn = Q[0 b3 -b2; -b3 0 b1; b2 -b1 0]
    eye = Matrix{Q}(I, 3, 3)
    unknowns = 3 * (sum(COUNTS) + 1)
    ampere = (unknowns-2):unknowns
    for dt in (1 / 8, 1 / 4, 1 / 16)
        A, b = Matrix{Q}(I, unknowns, unknowns), zeros(Q, unknowns)
        b[ampere] .= electric
        rows = 1:3
        for s = 1:2, leg = 1:COUNTS[s]
            kick = Q(dt) * charges[s] / (2 * masses[s] * COUNTS[s])
            part = Q(dt) * charges[s] / (2 * COUNTS[s])
            A[rows, rows] .-= kick .* turn
            A[rows, ampere] .-= kick .* eye
            b[rows] .+= kick .* electric
            A[ampere, rows] .+= part .* eye
            if leg == 1
                b[rows] .+= (eye + kick * turn) * velocities[s]
                b[ampere] .-= part .* velocities[s]
            else
                A[rows, rows.-3] .-= eye + kick * turn
                A[ampere, rows.-3] .+= part .* eye
            end
            rows = rows .+ 3
        end
        solution = A \ b
        offset = 0
        for s = 1:2
            legs = [solution[(offset+3k-2):(offset+3k)] for k = 1:COUNTS[s]]
            chain = [[velocities[s]]; legs]
            mean_drift = sum(k -> chain[k][1] + chain[k+1][1], 1:COUNTS[s]) / (2 * COUNTS[s])
            travelled[s] += Q(dt) * mean_drift
            s == 1 && dt == 1 / 4 && @test abs(dt * mean_drift) > CELLS
            velocities[s] = last(legs)
            offset += 3 * COUNTS[s]
        end
        current = (electric .- solution[ampere]) ./ Q(dt)
        electric = solution[ampere]

        step!(st, species, dt)
        for (s, ps) in enumerate(species)
            @test all(c -> all(v -> abs(v - velocities[s][c]) <= 1e-10, ps.v[c]), 1:3)
            for p = 1:CELLS
                shift = ps.x[1][p] - Float64(p - 3 // 4 + travelled[s])
                @test abs(rem(shift, Float64(CELLS), RoundNearest)) <= 1e-10
            end
        end
        @test all(c -> all(e -> abs(e - electric[c]) <= 1e-10, st.fields.E[c]), 1:3)
        @test all(c -> all(j -> abs(j - current[c]) <= 1e-9, st.J[c]), 1:3)
        @test all(c -> all(b -> abs(b - field[c]) <= 1e-10, st.fields.B[c]), 1:3)
    end
end

@testset "Proper-momentum work near light speed" begin
    electron = ((2.0^21, 3.0, -2.0), ELECTRON_VELOCITY[2:3]...)
    ion = ((-2.0^19, 1.0, 4.0), ION_VELOCITY[2])
    species = plasma(1; electron, ion)
    st = model(species; kinematics = :relativistic)
    opening, before = deepcopy(species), state(st, species)
    step!(st, species, 1 / 4)
    # The solver bounds velocity residuals relative to the largest proper velocity.
    check_step(st, species, before, 1 / 4, true; tolerance = 1e-6)
    report = st.last_report
    setprecision(BigFloat, 512) do
        energies = map(set -> kinetic(set, true, BigFloat), (opening, species))
        for (energy, bounds) in zip(energies, (report.kinetic_before, report.kinetic_after))
            @test bounds[1] <= energy <= bounds[2] && bounds[2] - bounds[1] <= 1e-20 * energy
        end
        change = energies[2] - energies[1]
        @test !iszero(report.solve.delta_kinetic)
        @test abs(change - report.solve.delta_kinetic) <= report.kinetic_change_error_bound
        for (old, new) in zip(opening, species)
            u0, u1 = BigFloat.(velocity(old, 1)), BigFloat.(velocity(new, 1))
            V = (u0 .+ u1) ./ (gamma(u0, true) + gamma(u1, true))
            @test (1 - 1e-10) * C^2 < sum(abs2, V) < C^2
        end
    end
end

# Each leg crosses two cells along a diagonal and starts on knots of every axis. Its
# interior knots lie at 3/8, 1/2, 5/8, 1, 11/8, 3/2 and 13/8 cells, so it has 8 segments.
@testset "Diagonal legs through shared knots, $(D)D" for D = 2:3
    dt = 1 / 2
    direction = (1, -1, 1)
    speed = ntuple(c -> c <= D ? direction[c] * 2 * SPACING[c] * COUNTS[1] / dt : 0.0, 3)
    function straight(limit)
        origin = (0.0, 0.0, 0.0)
        pair = [
            population(D, -1.0, 2.0^60, (origin,), (speed,), (1 / 2,)),
            population(D, 1.0, 2.0^60, ((0.25, 0.0625, 0.03125),), (origin,), (1 / 2,)),
        ]
        return model(pair; preconditioner = :vacuum_maxwell, max_orbit_segments = limit), pair
    end
    st, species = straight(8)
    before = state(st, species)
    step!(st, species, dt)
    @test check_step(st, species, before, dt, false; tolerance = 1e-8) == 1 / 2
    @test velocity(species[1], 1)[1:D] == speed[1:D]
    @test all(d -> iszero(species[1].x[d][1]), 1:D)

    limited, others = straight(7)
    before = state(limited, others)
    @test_throws ImplicitEMConvergenceError step!(limited, others, dt)
    @test isequal(state(limited, others), before)
end
end
