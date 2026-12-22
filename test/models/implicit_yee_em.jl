# Implicit midpoint particles and fields on periodic Yee grids with triangular clouds.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const C, STEP = 3.0, 1 / 4
const CELLS, SPACING, GUIDE = (4, 3, 3), (1.0, 0.5, 0.25), (0.5, 1.0, -1.0)
const NODAL, UNIFORM = [2, -3, 1 / 2, 1 / 4], -1 / 16

# Electrons and ions without any symmetry. The last electron has no weight, and the last ion
# balances the charge of all others and of a fixed background density.
function plasma(
    D;
    cells = CELLS[1:D],
    lengths = cells .* SPACING[1:D],
    numbers = (3, 2),
    masses = (1, 2),
    speeds = (4, 4),
    density = 0.0,
    ready = true,
    options...,
)
    species = [ParticleSet{D,Float64}(numbers[s]; q = (-1, 1)[s], m = masses[s]) for s = 1:2]
    for (s, ps) in enumerate(species), i in eachindex(ps.weight)
        ps.weight[i] = 2.0^-i
        foreach(d -> ps.x[d][i] = lengths[d] * mod(0.1 + 0.37i + 0.23d + 0.61s, 1), 1:D)
        foreach(c -> ps.v[c][i] = speeds[s] * sin(2i + 3c + s), 1:3)
    end
    species[1].weight[end] = 0
    fixed = sum(density .+ zeros(cells)) * prod(lengths ./ cells)
    species[2].weight[end] += sum(species[1].weight) - sum(species[2].weight) - fixed
    st = ImplicitYeeEMPICStepper(
        YeeGrid(cells, lengths; boundaries = ntuple(_ -> :periodic, D)),
        species;
        c = C,
        background_charge = density,
        nonlinear_rtol = 1e-3,
        max_newton = 60,
        options...,
    )
    for c = 1:3, I in CartesianIndices(st.fields.E[c])
        i = ntuple(d -> d <= D ? I[d] : 1, 3)
        st.fields.E[c][I] = sin(i[1] + 2i[2] + 3i[3] + c)
        # Each component of B is constant along its own axis, so the divergence is zero.
        st.fields.B[c][I] = GUIDE[c] + sum(d -> d == c ? 0.0 : sin(i[d] + c) / 4, 1:3)
    end
    ready && init!(st, species)
    return st, species
end

# Four models cover the options: straight orbits on a line, relativistic substeps on a line,
# relativistic orbits in a plane, and substeps in space.
const cloud = YeeTriangularCloud
line(; options...) = plasma(1; shape = cloud(5 / 8), options...)
chain(; options...) = line(;
    kinematics = :relativistic,
    subcycles = (4, 2),
    preconditioner = :vacuum_maxwell,
    density = NODAL,
    options...,
)
plane(; options...) = plasma(
    2;
    shape = cloud.((5 / 8, 1 / 8)),
    kinematics = :relativistic,
    density = UNIFORM,
    options...,
)
space(; options...) = plasma(
    3;
    shape = cloud(1 / 4),
    subcycles = (2, 1),
    preconditioner = :vacuum_maxwell,
    numbers = (2, 1),
    speeds = (1, 1),
    options...,
)

# The state in plain numbers. All arrays have three axes, and an axis without extent has one
# cell. Substeps end between the represented positions, so all positions are exact numbers.
function snapshot(st, species, density)
    D, phase = length(st.g.n), st.orbit_phase
    clouds = st.shape isa Tuple ? st.shape : ntuple(_ -> st.shape, D)
    wide(f, filler) = ntuple(d -> d <= D ? f(d) : filler, 3)
    n, h = wide(d -> st.g.n[d], 1), wide(d -> Q(st.g.dx[d]), Q(1))
    a = wide(d -> Q(clouds[d].half_width), Q(1 // 2))
    fixed = prod(h) * Q.(density) .+ zeros(Q, n)
    grid = (; D, n, h, a, period = n .* h, volume = prod(h), fixed)
    particles = []
    for (s, ps) in enumerate(species), i in eachindex(ps.weight)
        row = length(particles) + 1
        stored = [d <= D ? ps.x[d][i] : 0.0 for d = 1:3]
        exact = phase === nothing ? () : H._pyee_orbit_axes(phase.positions)
        x = [d <= length(exact) ? exact[d][row] : Q(stored[d]) for d = 1:3]
        u, charge = [v[i] for v in ps.v], Q(ps.q) * Q(ps.weight[i])
        push!(particles, (; s, i, ps.q, ps.m, w = ps.weight[i], charge, stored, x, u))
    end
    E, B, J = map(F -> [reshape(copy(a), n) for a in F], (st.fields.E, st.fields.B, st.J))
    charge = reshape(copy(st.charge_np1), n)
    counts = something(st.orbit_schedule, (1, 1))
    relativistic = st._kinematics isa Val{:relativistic}
    substeps = phase !== nothing
    return (; grid, particles, counts, substeps, relativistic, E, B, J, charge)
end

# Shares of a triangular cloud of half-width a at x in the nodes and in the cells of a periodic
# axis. The integrands are quadratic between their kinks, where Simpson's rule is exact.
function shares(x, a, h, n)
    nodes, cells = zeros(typeof(x), n), zeros(typeof(x), n)
    kinks = [x - a; x; x + a; [h * j for j = ceil(Int, (x - a) / h):floor(Int, (x + a) / h)]]
    sort!(kinks)
    for (low, high) in zip(kinks, kinks[2:end])
        middle = (low + high) / 2
        j = floor(Int, middle / h)
        for (s, part) in ((low, 1 // 6), (middle, 4 // 6), (high, 1 // 6))
            mass = (high - low) * part * (a - abs(s - x)) / a^2
            right = s / h - j
            cells[mod1(j + 1, n)] += mass
            nodes[mod1(j + 1, n)] += (1 - right) * mass
            nodes[mod1(j + 2, n)] += right * mass
        end
    end
    return nodes, cells
end
outer(a, b, c) = a .* b' .* reshape(c, 1, 1, :)
function deposit(grid, particles)
    return grid.fixed + sum(particles) do p
        p.charge * outer(map(first, map(shares, Tuple(p.x), grid.a, grid.h, grid.n))...)
    end
end

# The equations are evaluated with numbers of 256 bits. The model is exact up to its rounding
# of each Lorentz factor to about 1e-32.
const TINY = 1e-25
# Nodes and weights of Gauss's rule with five points on [0, 1], exact up to the degree nine.
const GAUSS = let root = 2sqrt(big(10) / 7), share = 13sqrt(big(70)), middle = big(1) / 2
    far, close = sqrt(5 + root) / 6, sqrt(5 - root) / 6
    light, heavy = (322 - share) / 1800, (322 + share) / 1800
    [
        (middle - far, light),
        (middle - close, heavy),
        (middle, big(64) / 225),
        (middle + close, heavy),
        (middle + far, light),
    ]
end
# Averages along the leg from x to y of the shares of a cloud in the components of E and then of
# B. While no edge and no center of the cloud passes a node, each axis adds a cubic factor.
function leg_means(grid, x, y)
    times = [big(0.0), big(1.0)]
    for d = 1:3, offset in (-grid.a[d], 0, grid.a[d])
        x[d] == y[d] && continue
        low, high = minmax(x[d], y[d]) .+ offset
        for j = ceil(Int, low / grid.h[d]):floor(Int, high / grid.h[d])
            push!(times, clamp((j * grid.h[d] - offset - x[d]) / (y[d] - x[d]), 0, 1))
        end
    end
    sort!(times)
    means = [zeros(BigFloat, grid.n) for _ = 1:6]
    for (start, stop) in zip(times, times[2:end]), (point, weight) in GAUSS
        start == stop && continue
        place = x + (start + (stop - start) * point) * (y - x)
        rows = map(shares, Tuple(place), grid.a, grid.h, grid.n)
        for c = 1:6
            # E lies in the cells of its own axis and at the nodes of the others, B vice versa.
            kinds = ntuple(d -> c <= 3 ? 1 + (d == c) : 2 - (d == c - 3), 3)
            means[c] += (stop - start) * weight * outer(map(getindex, rows, kinds)...)
        end
    end
    return means
end
# The place at which y is stored. A number that rounds up to the period is stored as zero.
function landing(y, period)
    start = floor(y / period) * period
    stored = Float64(y - start)
    return start + (stored >= period ? period : stored)
end

shifted(F, d, k) = circshift(F, ntuple(axis -> k * (axis == d), 3))
slope(grid, F, d, forward) = (forward ? shifted(F, d, -1) - F : F - shifted(F, d, 1)) / grid.h[d]
function curl(grid, F, c, forward)
    next, last = mod1(c + 1, 3), mod1(c + 2, 3)
    return slope(grid, F[last], next, forward) - slope(grid, F[next], last, forward)
end
# The largest charge that errors of the two currents along an axis can bring to each node.
strays(F, d) = abs.(F) + shifted(abs.(F), d, 1)
gamma(state, u) = state.relativistic ? sqrt(1 + dot(u, u) / C^2) : big(1.0)
# The component of B along a line cannot change, so it is no unknown.
first_magnetic(grid) = grid.D == 1 ? 2 : 1

# The midpoint equations for the velocities after each substep of tau and for the new fields,
# with means of the shares along each leg and means of the old and the new fields:
#
#     u1 = u0 + tau*q/m*(E + V x B),   E1 = E0 + dt*(c^2*curl(B) - J),   B1 = B0 - dt*curl(E).
#
# The mean velocity is V = (u0 + u1)/(g0 + g1) with g = sqrt(1 + u^2/c^2), or g = 1 without
# relativity. The current has the same shares as the force. The vector z holds the velocities
# after each substep and then the new fields. Return the right-hand sides in this order.
function midpoint(old, z, new, dt)
    (; grid, particles, counts) = old
    E = [(big.(a) + b) / 2 for (a, b) in zip(old.E, new.E)]
    B = [(big.(a) + b) / 2 for (a, b) in zip(old.B, new.B)]
    J, slipped = [zeros(BigFloat, grid.n) for _ = 1:3], zeros(BigFloat, grid.n)
    rhs, ends, base, work, path_error = big.(z), [], 0, big(0.0), big(0.0)
    for s = 1:2
        group, tau = filter(p -> p.s == s, particles), big(dt) / counts[s]
        N = length(group)
        for p in group
            x, u = BigFloat.(p.x), big.(p.u)
            for leg = 1:counts[s]
                rows = base + 3N * (leg - 1) + p.i .+ (0:N:2N)
                next, charge = big.(z[rows]), p.charge / counts[s]
                V = (u + next) / (gamma(old, u) + gamma(old, next))
                ideal = x + tau * V .* ((1:3) .<= grid.D)
                y = old.substeps ? ideal : landing.(ideal, grid.period)
                means = leg_means(grid, x, y)
                electric = [dot(E[c], means[c]) for c = 1:3]
                magnetic = [dot(B[c], means[c+3]) for c = 1:3]
                rhs[rows] = u + tau * p.q / p.m * (electric + cross(V, magnetic))
                J += charge / grid.volume * V .* means[1:3]
                work += dt * charge * dot(V, electric)
                slip = y - ideal
                path_error = max(path_error, maximum(abs, slip))
                slipped += sum(d -> strays(charge * slip[d] / grid.h[d] * means[d], d), 1:3)
                x, u = y, next
            end
            push!(ends, (; x, u))
        end
        base += 3N * counts[s]
    end
    fields = [old.E[c] + dt * (C^2 * curl(grid, B, c, false) - Float64.(J[c])) for c = 1:3]
    append!(fields, [old.B[c] - dt * curl(grid, E, c, true) for c = first_magnetic(grid):3])
    rhs[(base+1):end] = reduce(vcat, map(vec, fields))
    return (; rhs, E, J, ends, work, path_error, slipped)
end

largest(arrays) = maximum(a -> maximum(abs, a), arrays)
near(a, b, limit) = maximum(abs, a .- b) <= limit
momentum(state) = sum(p -> Q(p.m) * Q(p.w) * Q.(p.u), state.particles)
function kinetic(state)
    return sum(state.particles) do p
        u = big.(p.u)
        p.m * big(p.w) * dot(u, u) / (1 + gamma(state, u))
    end
end
function field(state)
    electric, magnetic = map(F -> sum(a -> sum(abs2, Q.(a)), F), (state.E, state.B))
    return state.grid.volume / 2 * (electric + Q(C)^2 * magnetic)
end
# What leaves the cell around each node along each axis, for the electric field or the current.
fluxes(grid, F) = [grid.volume * slope(grid, Q.(F[d]), d, false) for d = 1:grid.D]
gauss(state) = maximum(abs, sum(fluxes(state.grid, state.E)) - state.charge)
# Charges are compared with the largest of one, the sum of all moving charges, the charge of a
# node, and the sum of the fluxes around a node.
function charge_unit(state)
    around = sum(f -> abs.(f), fluxes(state.grid, state.E))
    return max(1, sum(p -> abs(p.charge), state.particles), largest((state.charge, around)))
end

# Take one step, compare it with these equations and check the books.
function check_step(st, species, dt; density = 0.0)
    old, clock = snapshot(st, species, density), (st.step[] + 1, st.time[] + dt, dt)
    step!(st, species, dt)
    new, z, report = snapshot(st, species, density), st.work.z, st.last_report
    solve = report isa RelativisticYeeSolveReport ? report.solve : report
    (; grid, relativistic) = old
    mid = midpoint(old, z, new, dt)

    # Each residual is measured in units of the largest old value, but at least of one. The
    # stored fields also satisfy Gauss's law, so they may differ from the solution.
    units = [max(1, largest(F)) for F in ([p.u for p in old.particles], old.E, old.B)]
    fields = [vec(stack(new.E)); vec(stack(new.B[first_magnetic(grid):3]))]
    velocities = length(z) - length(fields)
    electric = velocities + 3prod(grid.n)
    stored = [z[1:velocities]; fields]
    blocks = (1:velocities, (velocities+1):electric, (electric+1):length(z))
    for (k, rows) in enumerate(blocks)
        solution, state = map(a -> (a[rows] - mid.rhs[rows]) / units[k], (z, stored))
        @test near(st.work.residual[rows], solution, eps() * solve.tolerance)
        @test near(solve.exact_residuals[k], largest((solution, state)), TINY)
    end
    @test solve.scales == Tuple(units)
    @test solve.tolerance ≈ 64eps() + st.controls.rtol * solve.initial_residual
    @test all(solve.exact_residuals .<= solve.tolerance)
    for (p, e) in zip(new.particles, mid.ends)
        @test p.u == e.u && p.stored == Float64.(p.x)
        @test near(p.x, mod.(e.x, grid.period), TINY)
    end
    @test largest(new.J - mid.J) <= eps() * largest(mid.J)

    # The charges are exact numbers. Only rounded positions and currents can violate their
    # conservation law.
    unit = charge_unit(old)
    growth = new.charge - old.charge + Q(dt) * sum(fluxes(grid, new.J))
    lost = [dt * grid.volume / grid.h[d] * (new.J[d] - mid.J[d]) for d = 1:grid.D]
    @test new.charge == deposit(grid, new.particles)
    @test (solve.charge_scale, solve.gauss) == (unit, gauss(new) / unit)
    @test solve.continuity == maximum(abs, growth) / unit
    @test near(solve.current_rounding_bound, maximum(sum(map(strays, lost, 1:grid.D))) / unit, TINY)
    @test near(solve.kinematic_bound, maximum(mid.slipped) / unit, TINY)
    @test near(solve.path_error, mid.path_error, TINY)

    # The particles gain the work that the fields lose.
    limit, K = TINY * maximum(units), (kinetic(old), kinetic(new))
    power = sum(c -> sum(mid.E[c] .* new.J[c]), 1:3)
    @test solve.delta_field == field(new) - field(old)
    @test near(solve.delta_kinetic, K[2] - K[1], limit)
    @test near((solve.particle_work, solve.exact_current_work), mid.work, limit)
    @test near(solve.current_work, dt * grid.volume * power, limit)
    @test near(solve.energy_change, 0, 100 * solve.tolerance * maximum(units))
    @test solve.momentum_change == Tuple(momentum(new) - momentum(old))
    @test (solve.step, solve.time, solve.dt) == clock == (st.step[], st.time[], st.last_dt[])

    d = implicit_yee_em_diagnostics(st)
    @test isempty(differences(contents(d.last_report), contents(report)))
    @test (d.kinetic, d.field, d.total) == Float64.((K[2], field(new), K[2] + field(new)))
    @test d.momentum == Tuple(Float64.(momentum(new)))
    @test (d.charge, d.gauss) == (0, gauss(new) / charge_unit(new))
    @test (d.velocity_time_offset, d.magnetic_time_offset, d.current_time_offset) == (0, 0, -dt / 2)
    fixed = sum(grid.fixed)
    @test (get(d, :background_charge, 0), get(d, :mobile_charge, 0)) == (fixed, -fixed)
    @test get(d, :orbit_subcycles, (1, 1)) == old.counts
    if grid.D > 1
        outflow = grid.volume * sum(c -> slope(grid, Q.(new.B[c]), c, true), 1:grid.D)
        faces = maximum(c -> grid.volume / grid.h[c] * maximum(abs, Q.(new.B[c])), 1:grid.D)
        @test d.magnetic_gauss == maximum(abs, outflow) / max(1, faces)
    end
    if relativistic
        for (energy, (low, high)) in zip(K, (report.kinetic_before, report.kinetic_after))
            @test low <= energy <= high <= energy * (1 + TINY)
        end
        miss = abs(K[2] - K[1] - solve.delta_kinetic)
        @test miss <= report.kinetic_change_error_bound <= TINY * K[2]
        @test d.kinematics === :relativistic_proper_velocity
        @test d.kinetic_bounds == report.kinetic_after
        @test d.total_bounds == report.kinetic_after .+ field(new)
    end
    return solve
end

@testset "Straight orbits on a line solve the midpoint equations" begin
    st, species = line(; nonlinear_rtol = 1e-12)
    check_step(st, species, STEP)
    check_step(st, species, STEP / 2)
    before = saved_state(st, species)
    @test step!(st, species, 0) === st
    @test isempty(differences(saved_state(st, species), before))
    # The electrons cross up to four periods, and their clouds cover the line twice.
    check_step(line(; speeds = (64, 4), shape = cloud(4.0))..., STEP)

    # Three rounded cells of 2.75/3 are 2^-53 shorter than 2.75. The first ion starts at the last
    # number below 2.75 and stops 5/8 of the way to 2.75. This place rounds to 2.75, which is
    # beyond the period.
    st, species = line(; cells = (3,), lengths = (2.75,), masses = (1, 2.0^60), ready = false)
    species[2].x[1][1], species[2].v[1][1] = prevfloat(2.75), 5 * 2.0^-52
    init!(st, species)
    check_step(st, species, STEP)
    @test species[2].x[1][1] === 0.0
end

@testset "Relativistic substeps on a line solve the midpoint equations" begin
    check_step(chain(; nonlinear_rtol = 1e-12)..., STEP; density = NODAL)
    # Lorentz factors up to 7e5.
    check_step(chain(; speeds = (2^21, 2^19))..., STEP; density = NODAL)
end

@testset "Relativistic orbits in a plane solve the midpoint equations" begin
    # Each orbit passes a node with an edge or the center of its cloud up to three times.
    check_step(plane(; max_orbit_segments = 4)..., STEP; density = UNIFORM)
end

@testset "Substeps in space solve the midpoint equations" begin
    check_step(space()..., STEP)
end

@testset "The inverse of the vacuum equations leaves one Krylov vector for each iteration" begin
    # Heavy particles at rest do not see the light, which crosses twelve cells in each step.
    vacuum = (; masses = (2.0^60, 2.0^60), speeds = (0, 0), nonlinear_rtol = 1e-12)
    slow, slow_species = line(; vacuum..., cells = (16,))
    fast, fast_species = chain(; vacuum..., cells = (16,), density = repeat(NODAL, 4))
    deep, deep_species = space(; vacuum...)
    step!(slow, slow_species, 4)
    step!(fast, fast_species, 4)
    step!(deep, deep_species, 4)
    for report in (fast.last_report.solve, deep.last_report)
        @test report.linear_iterations == report.newton_iterations <= 3
    end
    @test slow.last_report.linear_iterations >= 20 * fast.last_report.solve.linear_iterations
    for (a, b) in ((slow.fields.E, fast.fields.E), (slow.fields.B, fast.fields.B)), c = 2:3
        @test near(a[c], b[c], 1e-9)
    end

    # In a shorter step, light crosses 3/8 of a cell.
    step!(fast, fast_species, 1 / 8)
    N = H._implicit_pic_right_preconditioner(fast)
    inverse(x) = mul!(fill(NaN, length(x)), N, x)
    # A uniform field is no wave, and velocities are no field.
    @test inverse(fill(0.1, length(fast.work.z))) == fill(0.1, length(fast.work.z))
    # Waves of E2 and B3 that change sign from cell to cell, with the signs at which each one
    # adds to the other: E2 grows by more than 1 + 3/8 and shrinks by 1 + 9/64.
    huge, signs = zeros(length(fast.work.z)), repeat([1, -1], 8)
    huge[(end-63):(end-48)], huge[(end-15):end] = 1.7e308 * signs, -1.7e308 * signs
    check_inputs(
        "vector dimensions differ" => () -> mul!(zeros(3), N, zeros(3)),
        "vacuum_maxwell_input" => () -> inverse(replace(huge, 0 => NaN)),
        "vacuum_maxwell_input" => () -> inverse(replace(huge, 0 => 5e-324)),
        "vacuum_maxwell_range" => () -> inverse(huge),
    )
end

@testset "Exact numbers enclose the Lorentz factor" begin
    bounds(square) = H._pyee_gamma_bounds(Q(square), Q(9), Float64)
    # sqrt(1 + 9/16) = 5/4.
    @test (bounds(0), bounds(81 // 16)) == ((1, 1), (5 // 4, 5 // 4))
    for square in (1 // big(10)^40, 2, big(10)^40, big(10)^70)
        low, high = bounds(square)
        @test low^2 < 1 + square // 9 < high^2
        @test high - low <= low / big(2)^105
    end
end

# Copy a structure with some fields replaced.
function replaced(x; changes...)
    values = (; changes...)
    return typeof(x)(map(name -> get(values, name, getfield(x, name)), fieldnames(typeof(x)))...)
end
edit(; changes...) = state -> merge(state, (; changes...))
unstepped = (; time = 0.0, step = 0, last_dt = 0.0, last_report = nothing)
advance!(st, species) = step!(st, species, STEP)

@testset "Restarts continue straight orbits, and damaged files are refused" begin
    report(; changes...) = s -> merge(s, (; last_report = replaced(s.last_report; changes...)))
    refused = [
        "unsupported fields" => edit(; extra = 1),
        "unsupported fields" => s -> merge(s, (; fields = merge(s.fields, (; extra = 1)))),
        "unsupported fields" =>
            s -> merge(s, (; species = [merge(p, (; extra = 1)) for p in s.species])),
        "family/schema/phase" => edit(; schema = 3),
        "solver policies must match" =>
            s -> merge(s, (; configuration = merge(s.configuration, (; c = 2.0)))),
        "clock/history is invalid" => edit(; time = NaN),
        "zero history and no report" => edit(; step = 0),
        "0 < last dt <= time" => edit(; last_dt = 1.0),
        "compatible Yee history requires" => edit(; last_dt = 1e-308),
        "completed clock/history" => report(; step = 2),
        "exact scalar must be finite" => report(; gauss = big(1) // 0),
        "compatible Yee scalar must be finite" => report(; tolerance = NaN),
        "residual/scale policy" => report(; scales = (0.5, 1.0, 1.0)),
        "counters differ" => report(; backtracks = -1),
        "constraint/bound values" => report(; path_error = big(4) // 1),
        "work identities" => report(; energy_change = big(1) // 1),
        "ordered species count" => s -> merge(s, (; species = s.species[1:1])),
        "original factors" => s -> (s.species[1] = merge(s.species[1], (; m = 9.0)); s),
        "coordinate chart" => s -> (s.species[1].x[1][1] = 4; s),
        "exact physical neutrality" => s -> (s.species[1].weight[1] = 1; s),
        "fields must be finite" => s -> (s.fields.E[2][1] = NaN; s),
        "ordinary matching arrays" => s -> merge(s, (; current = map(a -> Float32.(a), s.current))),
        "current must be finite" => s -> (s.current[1][1] = NaN; s),
        "matching exact-Q arrays" => edit(; charge_n = zeros(4)),
        "exact scalar must be finite" => s -> (s.charge_n[1] = big(1) // 0; s),
        "roles must be independent" => s -> merge(s, (; charge_n = s.charge_np1)),
        "Bx must be exactly constant" => s -> (s.fields.B[1][1] += 1; s),
        "charge differs from its sources" => s -> (s.species[1].x[1][1] = 1; s),
        "zero current/equal sources" => edit(; unstepped...),
        "constraint_tolerance" => s -> (s.fields.E[1][1] += 1; s),
        "current/source/field constraints" => report(; gauss = 1 // big(2)^60),
    ]
    check_restart(line, advance!; refused)

    # A file may hold other particle numbers than the model that receives it, and the first
    # format differs from the second one only in two names.
    st, species = line()
    advance!(st, species)
    saved = H._checkpoint_state(st, species)
    path = :straight_less_than_one_period_v1
    old = merge(saved, (; schema = 1, configuration = merge(saved.configuration, (; path))))
    other, few = line(; numbers = (2, 1))
    H._restore_checkpoint_state!(other, few, old)
    advance!(other, few)
    live = merge(saved, (; current = st.J))
    check_rejected("detached from the destination", st, species) do
        H._restore_checkpoint_state!(st, species, live)
    end
    advance!(st, species)
    @test isempty(differences(saved_state(other, few), saved_state(st, species)))
end

@testset "Restarts continue substeps at their exact positions, and damaged files are refused" begin
    small(; options...) = chain(; numbers = (2, 1), subcycles = (2, 1), options...)
    report(; changes...) = s -> merge(s, (; last_report = replaced(s.last_report; changes...)))
    solve(; changes...) = s -> report(; solve = replaced(s.last_report.solve; changes...))(s)
    phase(change!) = s -> (change!(s.orbit_phase); s)
    function interval(; changes...)
        return function (s)
            changed = replaced(s.orbit_phase.interval; changes...)
            return merge(s, (; orbit_phase = replaced(s.orbit_phase; interval = changed)))
        end
    end
    instant = (; time = 1e-307, dt = 1e-307)
    function wrong_start(s)
        (; nonlinear_rtol, nonlinear_atol) = s.configuration
        initial_residual = 2 * s.last_report.solve.initial_residual
        tolerance = Float64(Q(nonlinear_atol) + Q(nonlinear_rtol) * Q(initial_residual))
        return solve(; initial_residual, tolerance)(s)
    end
    refused = [
        "relativistic kinetic report" => s -> merge(s, (; last_report = s.last_report.solve)),
        "enclosure is invalid" => report(; kinetic_after = (big(2) // 1, big(1) // 1)),
        "enclosures disagree" => report(; kinetic_before = (big(99) // 1, big(99) // 1)),
        "coordinate-rounding error" => solve(; path_error = 1 // big(2)^60),
        "population layout" => phase(o -> pop!(o.positions)),
        "exact subcycle coordinate" => phase(o -> o.positions[1] += 1 // 8),
        "phase differs from its geometry" => edit(; orbit_phase = nothing),
        "have interval history" => edit(; unstepped...),
        "each particle half interval" =>
            s -> merge(solve(; instant...)(s), (; time = 1e-307, last_dt = 1e-307)),
        "opening clock differs" => interval(; opening_time = 1.0),
        "opening position differs" => phase(o -> o.interval.opening[1] = 5),
        "solution differ in layout" => phase(o -> pop!(o.interval.solution)),
        "Bx must be exactly constant" => phase(o -> o.interval.fields.B[1][1] += 1),
        "saved proper momenta differ" => s -> (s.species[1].v[1][1] += 1; s),
        "opening charge or charge scale" => phase(o -> o.interval.opening[1] += 1 // 8),
        "initial residual differs" => wrong_start,
        "paths, fields or work differ" => s -> (s.fields.E[2][1] += 1; s),
        # The electron without weight moves by less than its represented position can show.
        "subcycle coordinates differ" => phase(o -> o.positions[2] += 1 // big(2)^80),
    ]
    check_restart(small, advance!; refused)
    check_restart(space, advance!)
end

@testset "Each combination of options has its own file format" begin
    # A cloud wider than half the period or a rounded period adds 8, a background adds 4 to the
    # numbers 2 to 5, a cloud for each axis 16, the preconditioner 32, and substeps 128.
    schema(run) = H._pyee_checkpoint_schema(first(run))
    @test schema(line()) == schema(line(; density = zeros(4))) == 2
    @test schema(line(; background_charge = nothing)) == 2
    @test schema(line(; cells = (3,), lengths = (2.75,))) == 10
    @test schema(line(; shape = cloud(2.5))) == 10
    @test schema(chain()) == 3 + 4 + 32 + 128
    @test schema(plane()) == 4 + 4 + 16
    @test schema(plane(; shape = cloud.((0.5, 1.0)))) == 4 + 4 + 8 + 16
    @test schema(space()) == 5 + 32 + 128
    @test schema(space(; shape = cloud(0.5))) == 5 + 8 + 32 + 128
end

@testset "A failed solve leaves the model unchanged" begin
    # Change a model and initialize it again.
    function changed(change!, run)
        change!(run...)
        init!(run...)
        return run
    end
    amplify!(F, factor) = F .*= factor
    weigh!(_, species) = foreach(p -> amplify!(p.weight, 2.0^1023), species)
    # Charges of 2^1000 separate in the largest uniform field.
    function meet!(st, species)
        foreach(p -> (p.x[1] .= 1; p.weight .*= 2.0^1000), species)
        st.fields.E[1] .= floatmax()
    end
    # Charges at the nodes give a field without a rounding error.
    function round!(st, species)
        foreach(p -> p.x[1] .= eachindex(p.x[1]), species)
        st.fields.E[1] .= 0
    end
    strict = (; shape = cloud(3 / 4), constraint_rtol = 0, constraint_atol = 1e-300, ready = false)
    # The state at the start solves the equations to this tolerance. The field that satisfies
    # Gauss's law at the new positions does not.
    loose = (; lengths = (16.0, 1.5), nonlinear_rtol = 0, nonlinear_atol = 0.5)
    dark!(st, _) = foreach(a -> fill!(a, 0), (st.fields.E..., st.fields.B...))
    heavy = (; masses = (2.0^60, 2.0^60))
    resting = (; speeds = (0, 0))
    failures = [
        "implicit EM nonlinear_limit; velocity/E/B residuals=" => (STEP, line(; max_newton = 0)),
        ["initial_domain", "field_range"] => (STEP, changed(meet!, line())),
        ["initial_domain", "current_range"] => (STEP, changed(weigh!, line(; speeds = (64, 64)))),
        # The force, the curl of B and the curl of E exceed the largest number.
        ["initial_domain", "residual_range"] =>
            (1e10, changed((st, _) -> st.fields.E[1] .= 1e300, line())),
        ["initial_domain", "residual_range"] =>
            (1e10, changed((st, _) -> amplify!(st.fields.B[2], 1e300), line(; resting...))),
        ["initial_domain", "residual_range"] =>
            (1e10, changed((st, _) -> amplify!(st.fields.E[2], 1e300), line(; heavy...))),
        ["initial_domain", "orbit_segment_limit"] => (STEP, plane(; max_orbit_segments = 3)),
        ["initial_domain", "orbit_segment_limit"] => (1e30, plane()),
        ["endpoint_domain", "constraint_tolerance"] => (STEP, changed(round!, line(; strict...))),
        ["endpoint_domain", "exact_final_residual"] => (STEP, changed(dark!, plane(; loose...))),
        # The coupling of waves of E and B grows with the ratio of the units of B and E.
        "vacuum_maxwell_symbol" => (
            STEP,
            changed(
                (st, _) -> st.fields.B[1] .= 1.7e308,
                chain(; heavy..., resting..., density = NODAL / 16),
            ),
        ),
    ]
    for (message, (dt, (st, species))) in failures
        check_rejected(() -> step!(st, species, dt), message, st, species)
        @test !st.busy[]
    end
end

@testset "Invalid arguments are refused" begin
    st, species = line()
    walls = YeeGrid((4, 3), (4.0, 1.5); boundaries = (:periodic, :pec))
    direct(g, list) = ImplicitYeeEMPICStepper(g, list; shape = cloud(0.5))
    on(build; options...) = () -> build(; options...)
    check_inputs(
        "periodic axes or a 1D PEC cavity" => () -> direct(walls, last(plane())),
        "typed ordinary Vector" => () -> direct(st.g, Any[species...]),
        "one triangular cloud or one per tensor axis" => on(line; shape = (cloud(0.5),)),
        "0 < half-width <= n*dx on axis 1" => on(line; shape = cloud(nextfloat(4.0))),
        "0 < half-width <= n*dx on axis 2" => on(plane; shape = cloud.((0.5, 1.75))),
        "orbit_tiles applies to nonuniform" => on(line; orbit_tiles = 2),
        "requires particle_boundary=:periodic" => on(line; particle_boundary = :reject),
        "requires particle_boundary=:specular" => on(line; max_wall_contacts = 3),
        "preconditioner must be" => on(line; preconditioner = :hall),
        "max_orbit_segments applies to" => on(line; max_orbit_segments = 4),
        "positive integer within the storage range" => on(plane; max_orbit_segments = 0),
        "positive integer within the storage range" => on(plane; max_orbit_segments = true),
        "positive integer within the storage range" => on(plane; max_orbit_segments = typemax(Int)),
        "kinematics must be" => on(line; kinematics = :classical),
        "compatible Yee c must be" => on(line; c = 0),
        "compatible implicit Yee requires rtol < 1" => on(line; nonlinear_rtol = 1),
        "define a positive gate" => on(line; constraint_rtol = 0),
        "must match the ordered populations" => on(line; subcycles = (2,)),
        "positive power-of-two" => on(line; subcycles = 3),
        "background density must be finite" => on(line; background_charge = NaN),
        "must match the grid size" => on(line; background_charge = zeros(3)),
        "nodal background must be finite" => on(line; background_charge = [NaN, 0, 0, 0]),
        "scalar or a nodal array at grid precision" =>
            on(line; background_charge = zeros(Float32, 4)),
    )
    # Exact differences need subnormal numbers. All later tests need them too.
    set_zero_subnormals(true)
    try
        check_inputs("gradual underflow" => line)
    finally
        set_zero_subnormals(false)
    end
end

@testset "Damaged models are refused" begin
    # The action follows a change of the model or of its particles.
    function after(change!, action! = advance!; build = line, options...)
        return function ()
            run = build(; options...)
            change!(run...)
            return action!(run...)
        end
    end
    after_step(change!) = after((st, s) -> (advance!(st, s); change!(st, s)))
    drop!(p) = foreach(pop!, (p.x..., p.v..., p.weight, p.id, p.tag))
    short = zeros(Q, 3)
    check_inputs(
        "finite coordinate chart" => after((_, s) -> s[1].x[1][1] = 4),
        "finite coordinate chart" => after((_, s) -> s[1].x[1][1] = -1, init!),
        "finite coordinate chart" => after((_, s) -> s[1].x[1][1] = NaN, init!),
        "weights must be finite nonnegative" => after((_, s) -> s[1].weight[1] = -1, init!),
        "exact physical neutrality" => after((_, s) -> s[1].weight[1] = 1, init!),
        "velocity component 1 must be finite" => after((_, s) -> s[1].v[1][1] = NaN),
        "Bx must be exactly constant" => after((st, _) -> st.fields.B[1][1] += 1),
        "magnetic_gauss_tolerance" =>
            after((st, _) -> st.fields.B[1][1] += 1, init!; build = plane),
        "initial electric field does not round finite" => after(init!) do st, s
            foreach(p -> p.weight .*= 2.0^1000, s)
            st.fields.E[1] .= floatmax()
        end,
        "fixed configuration changed" => after((st, _) -> st._species_scalars[1] = (1.0, 1.0)),
        "requires its ordered species" => after(tuple, (st, s) -> step!(st, s[1:1], STEP)),
        "identity/order changed" => after((_, s) -> s[1] = deepcopy(s[1])),
        "original q/m changed" => after((_, s) -> s[1].m = 3),
        "count changed outside" => after((_, s) -> drop!(s[1])),
        "frozen weights/provenance changed" => after((_, s) -> s[1].id[1] = 9),
        "cached endpoint charge differs" => after((_, s) -> s[1].x[1][1] = 1),
        "clock/history is invalid" => after((st, _) -> st.time[] = NaN),
        "zero current/equal charges" => after((st, _) -> st.J[1][1] = 1),
        "current must be finite" => after((st, _) -> st.J[1][1] = NaN),
        "exact scalar must be finite" => after((st, _) -> st.charge_n[1] = big(1) // 0),
        "source snapshots" => after_step((st, _) -> st.charge_n[1] += 1),
        "history differs from its report" =>
            after_step((st, _) -> st.J[1][1] += 1e-14),
        "nonzero dt must survive" => after(tuple, (st, s) -> step!(st, s, big"1e-400")),
        "each particle half interval" =>
            after(tuple, (st, s) -> step!(st, s, 1e-307); build = chain),
        # Each private array has a fixed size and its own memory.
        "binding/cache row count" => after((st, _) -> pop!(st._population_counts)),
        "has the wrong shape" => after((st, _) -> pop!(st.work.old_fields.E[1])),
        "charge work differs" => after((st, _) -> st.work.charge0 = short),
        "field work differs" => after((st, _) -> st.work.exact_current = (short, short, short)),
        "private species count" => after((st, _) -> pop!(st.work.old_species)),
        "nonlinear work differs" => after((st, _) -> pop!(st.work.rhs)),
        "GMRES workspace dimensions" => after((st, _) -> pop!(st.work.solver.c)),
        "GMRES work differs" => after((st, _) -> pop!(st.work.solver.x)),
        "roles must be independent" => after((st, _) -> st.work.rhs = st.work.zero),
        "clock references" =>
            after(tuple, (st, s) -> step!(replaced(st; last_dt = st.time), s, STEP)),
        "vacuum inverse grid dimensions" =>
            after((st, _) -> pop!(st.work.maxwell.buffer); build = chain),
        "vacuum inverse field layout" =>
            after((st, _) -> pop!(st.work.maxwell.spectra[2]); build = chain),
        # The exact positions of substeps belong to a model with substeps.
        "carries subcycle state" =>
            after((st, _) -> st.orbit_phase = first(chain()).orbit_phase),
        "one-dimensional geometry" => after((st, _) -> st.orbit_phase = nothing; build = chain),
        "tensor geometry" => after((st, _) -> st.orbit_phase = nothing; build = space),
        "storage differs from its schedule" =>
            after((st, _) -> pop!(st.work.orbits.opening); build = chain),
        "exact subcycle coordinate" => after((_, s) -> s[1].x[1][1] = 1; build = chain),
    )

    # Every function needs a model that no other call uses, and most need an initialized one.
    started = (
        advance!,
        implicit_yee_em_diagnostics,
        (st, s) -> save_checkpoint("unused", st, s),
        (st, s) -> archive_run("unused", st, s),
    )
    others = (
        init!,
        (st, s) -> load_checkpoint!(st, s, "unused"),
        (st, s) -> load_archive!(st, s, "unused"),
    )
    for action! in started
        check_inputs("initialize compatible Yee" => after(tuple, action!; ready = false))
    end
    for action! in (started..., others...)
        check_inputs("already in use" => after((st, _) -> st.busy[] = true, action!))
    end
end
