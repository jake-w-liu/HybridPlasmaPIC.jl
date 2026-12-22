# Implicit midpoint ions, magnetic field and electron pressure on a periodic Fourier grid.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# One plasma serves every test. The cells are so small that one step turns the shortest
# whistler by 20 radians, and only an implicit step stays stable.
const CELLS, LENGTHS, STEP = (5, 3), (5 / 8, 1 / 2), 1 / 16
const SPACING = LENGTHS ./ CELLS
const VOLUME = prod(SPACING)
const GUIDE, DRIFT = (1 / 2, 1 / 4, 1), (1 / 2, 1 / 4, 1 / 8)

const ISOTHERMAL, EVOLVING = IsothermalElectrons(1 / 2), EvolvingElectrons(5 / 3)
const GYROTROPIC = EvolvingCGLElectrons()
aligned(along, across) =
    FieldAlignedConductingElectrons(5 / 3; κ_parallel = along, κ_perpendicular = across)
const LIMITED = FieldAlignedSpitzerConductingElectrons(
    5 / 3;
    κ_parallel = 1 / 8,
    κ_perpendicular = 1 / 32,
    electron_mass = 1,
    reference_temperature = 3 / 4,
)

# Fifteen ions with q = m = 1, one for each cell, and three with q = 2 and m = 3 carry a wave of
# all quantities. Without the wave the plasma is uniform, and the three ions have no weight.
function plasma(
    closure;
    wave = 1 / 4,
    drift = DRIFT,
    shape = CIC(),
    resistivity = 0,
    ready = true,
    options...,
)
    species = [ParticleSet{2,Float64}(15; q = 1, m = 1), ParticleSet{2,Float64}(3; q = 2, m = 3)]
    for (s, p) in enumerate(species), i in eachindex(p.weight)
        p.weight[i] = s == 1 ? VOLUME : wave * VOLUME / 4
        cell = Tuple(CartesianIndices(CELLS)[i])
        for d = 1:2
            p.x[d][i] = SPACING[d] * (cell[d] - 1 / 2 + wave * sin(3i + d) / 3)
        end
        for c = 1:3
            p.v[c][i] = drift[c] + wave * sin(i + 2c + s) / 2
        end
    end
    grid, model = FourierGrid(CELLS, LENGTHS), HybridModel(closure; η = resistivity)
    controls = (; nonlinear_rtol = 1e-12, max_newton = 60)
    st = ImplicitHybridStepper(grid, model, shape, species; controls..., options...)
    for j = 1:3, i = 1:5
        st.fields.B[1][i, j] = GUIDE[1] + wave * cospi(2j / 3) / 4
        st.fields.B[2][i, j] = GUIDE[2] + wave * sinpi(2i / 5) / 2
        st.fields.B[3][i, j] = GUIDE[3] + wave * cos(i - 2j) / 2
        st.fields.pe[i, j] = 1 / 2 + wave * sin(i + 2j) / 8
        closure === GYROTROPIC || continue
        gyrotropic_electron_pressures(st).parallel[i, j] = 3 / 4 + wave * cos(2i - j) / 8
    end
    ready && init!(st, species)
    return st, species
end

# Scalar fields are vectors over the nodes, and vector fields have a column for each component.
# The derivative is that of the trigonometric interpolant through an odd number of nodes.
derivative(n, L) =
    [j == k ? 0.0 : pi / L * cospi(j - k) / sinpi((j - k) / n) for j = 1:n, k = 1:n]
const DX = kron(I(3), derivative(5, LENGTHS[1]))
const DY = kron(derivative(3, LENGTHS[2]), I(5))
gradient(f) = hcat(DX * f, DY * f, zero(f))
divergence(F) = DX * F[:, 1] + DY * F[:, 2]
curl(F) = hcat(DY * F[:, 3], -DX * F[:, 3], DX * F[:, 2] - DY * F[:, 1])
dots(a, b) = vec(sum(a .* b; dims = 2))
function crossed(a, b)
    return stack(((2, 3), (3, 1), (1, 2))) do (c, d)
        a[:, c] .* b[:, d] - a[:, d] .* b[:, c]
    end
end

# Share of a spline cloud in a node at a distance of r cells.
share(::CIC, r) = max(0, 1 - r)
share(::PCS, r) = r < 1 ? 2 / 3 - r^2 + r^3 / 2 : max(0, 2 - r)^3 / 6
# Shares of each particle (column) in all nodes, which lie at multiples of the spacing.
function clouds(shape, positions)
    function axis(s, d)
        node(j) = sum(m -> share(shape, abs(s / SPACING[d] - j + m * CELLS[d])), -2:2)
        return map(node, 0:(CELLS[d]-1))
    end
    return stack(kron(axis(y, 2), axis(x, 1)) for (x, y) in eachrow(positions))
end

# Heat flux -q/(1 + |q|/cap) with q = s*A*grad(T), where the conductivity is A = k1 along B and k2
# across it, s = (T/T0)^(5/2), and the cap is 0.4*sqrt(2/pi)*p*sqrt(T/m).
heat_flux(closure, p, T, B) = zero(B)
function heat_flux(c::FieldAlignedConductingElectrons, p, T, B)
    along = dots(B, gradient(T)) ./ dots(B, B) .* B
    return -c.κ_parallel * along - c.κ_perpendicular * (gradient(T) - along)
end
function heat_flux(c::FieldAlignedSpitzerConductingElectrons, p, T, B)
    along = dots(B, gradient(T)) ./ dots(B, B) .* B
    reference = c.κ_parallel * along + c.κ_perpendicular * (gradient(T) - along)
    q = (T / c.reference_temperature) .^ (5 / 2) .* reference
    cap = 0.4 * sqrt(2 / pi) * p .* sqrt.(T / c.electron_mass)
    return -q ./ (1 .+ sqrt.(dots(q, q)) ./ cap)
end

# Current J, electron velocity w = (M - J)/n, force of the pressure, electric field that moves the
# ions E = -w x B - force/n, and the rates of the evolving pressures.
function electrons(model, n, M, B, p)
    closure, J = model.closure, curl(B)
    w = (M - J) ./ n
    if closure isa IsothermalElectrons
        force, rate = closure.Te * gradient(n), p
    elseif closure isa EvolvingCGLElectrons
        # The tensor P = p1*I + (p2 - p1)*b*b' follows the unit vector b of B. The strain along b
        # is a = b'*grad(w)*b. It does the work of p2, and the strain across b that of p1.
        p1, p2, b = p[:, 1], p[:, 2], B ./ sqrt.(dots(B, B))
        row(c) = divergence((c .== [1 2]) .* p1 + (p2 - p1) .* b[:, c] .* b[:, 1:2])
        a = sum(c -> b[:, c] .* dots(b, gradient(w[:, c])), 1:3)
        force = stack(row, 1:3)
        across = -divergence(p1 .* w) - p1 .* (divergence(w) - a)
        rate = hcat(across, -divergence(p2 .* w) - 2 * p2 .* a)
    else
        # dp/dt = -w*grad(p) - g*p*div(w) + (g - 1)*(eta*J^2 - div(heat flux))
        p, T, g = p[:, 1], p[:, 1] ./ n, closure.γ
        force = gradient(p)
        heating = model.η * dots(J, J) - divergence(heat_flux(closure, p, T, B))
        rate = hcat(-dots(w, force) - g * p .* divergence(w) + (g - 1) * heating)
    end
    return (; J, w, E = crossed(B, w) - force ./ n, force, rate)
end

# Plain arrays of the state.
function snapshot(st, species)
    f, closure = st.fields, st.model.closure
    pressures = closure === GYROTROPIC ? (f.pe, f.cgl_dp) : (f.pe,)
    p = closure === ISOTHERMAL ? zeros(15, 0) : stack(vec, pressures)
    particles = map(species) do s
        (; x = stack(s.x), v = stack(s.v), weight = copy(s.weight), s.q, s.m)
    end
    B, E, J, u = map(F -> stack(vec, F), (f.B, f.E, f.J, f.ui))
    return (; n = copy(vec(f.n)), u, B, E, J, p, particles)
end

# The midpoint equations for the new velocities, field and pressures z. Without an index, fields
# are means of the old and the new value. Each of the N substeps of tau = h/N has a mean velocity
# v and moves its ion by tau*v:
#
#     v1 = v0 + tau*q/m*(E + v x B) at x0 + tau/2*v,
#     B1 = B0 - h*curl(E + eta*J),    p1 = p0 + h*rate + heat.
#
# The density n and the flux M are means of the clouds in the middle of all substeps. Return the
# right-hand sides in the order of z.
function midpoint(st, old, z, h; heat = 0)
    N, tau, done = st.subcycles, h / st.subcycles, 0
    n, M, legs, ends = zeros(15), zeros(15, 3), [], []
    for p in old.particles
        x, v, count = p.x, p.v, length(p.weight)
        for _ = 1:N
            next = reshape(z[done.+(1:3count)], count, 3)
            done += 3count
            mean = (v + next) / 2
            G = clouds(st.shape, x + tau / 2 * mean[:, 1:2])
            charge = p.q / N / VOLUME * p.weight
            n += G * charge
            M += G * (charge .* mean)
            push!(legs, (; p, v, mean, G))
            x, v = x + tau * mean[:, 1:2], next
        end
        push!(ends, (; x, v))
    end
    new = reshape(z[(done+1):end], 15, :)
    B, pressures = (old.B + new[:, 1:3]) / 2, (old.p + new[:, 4:end]) / 2
    e = electrons(st.model, n, M, B, pressures)
    rhs, work = Float64[], 0.0
    for (; p, v, mean, G) in legs
        E = G' * e.E
        append!(rhs, v + tau * p.q / p.m * (E + crossed(mean, G' * B)))
        work += tau * p.q * dot(p.weight, dots(mean, E))
    end
    append!(rhs, old.B - h * curl(e.E + st.model.η * e.J), old.p + h * e.rate .+ heat)
    return (; e..., n, M, rhs, work, ends, new)
end

near(a, b, limit) = all(<=(limit), abs.(a .- b))
kinetic(s) = sum(p -> p.m / 2 * dot(p.weight, dots(p.v, p.v)), s.particles)
momentum(s) = sum(p -> p.m * p.v' * p.weight, s.particles)
magnetic(s) = VOLUME / 2 * dot(s.B, s.B)
# Isothermal electrons have the free energy T*n*log(n) for each volume.
thermal(closure, s) = VOLUME * sum(s.p) / (closure.γ - 1)
thermal(closure::IsothermalElectrons, s) = VOLUME * closure.Te * dot(s.n, log.(s.n))
thermal(::EvolvingCGLElectrons, s) = VOLUME * sum(s.p * [1, 1 / 2])

# Take one step, compare it with the equations above and check the books. Return the report.
function check_step(st, species, h; heat = 0)
    old, clock = snapshot(st, species), (st.time[] + h, st.step[] + 1, h)
    step!(st, species, h)
    new, z, closure, eta = snapshot(st, species), st.work.z, st.model.closure, st.model.η
    report = st.last_report
    solver = report isa ImplicitHybridSolveReport ? report : report.solver
    solved, rounded = 32 * (solver.tolerance + eps()), 1024eps()
    mid = midpoint(st, old, z, h; heat)
    @test near(z, mid.rhs, solved)
    @test near(momentum(new), momentum(old), solved)

    # The published state is that solution with fresh moments and fields.
    @test hcat(new.B, new.p) == mid.new
    n, M = zeros(15), zeros(15, 3)
    for (p, goal) in zip(new.particles, mid.ends)
        @test p.v == goal.v
        @test near(rem.(p.x - goal.x, [LENGTHS...]', RoundNearest), 0, 8eps())
        G, charge = clouds(st.shape, p.x), p.q / VOLUME * p.weight
        n += G * charge
        M += G * (charge .* p.v)
    end
    e = electrons(st.model, n, M, new.B, new.p)
    @test near(hcat(new.n, new.u, new.J), hcat(n, M ./ n, e.J), rounded)
    @test near(new.E, e.E + eta * e.J, rounded)

    # Works of the electric field on the ions, on their flux and on the current, and of the
    # electron flow against the pressure force. Resistivity turns field energy into heat.
    volume = h * VOLUME
    joule = volume * eta * dot(mid.J, mid.J)
    work = -volume * dot(mid.w, mid.force)
    works = [mid.work, volume * dot(mid.M, mid.E), volume * dot(mid.J, mid.E) + joule, work]
    energies = map(s -> [kinetic(s), magnetic(s), thermal(closure, s)], (old, new))
    supplied = closure === ISOTHERMAL ? 0 : thermal(closure, (; p = heat))
    continuity = maximum(abs, new.n - old.n + h * divergence(mid.M))
    defect = energies[2][3] - energies[1][3] + work - joule - supplied
    reported = (solver.electron_free_energy_before, solver.electron_free_energy_after)
    @test near(reported, (energies[1][3], energies[2][3]), rounded)
    reported = (solver.pressure_work, solver.continuity_defect, solver.free_energy_defect)
    @test near(reported, (work, continuity, defect), rounded)
    if closure !== ISOTHERMAL
        # With an evolving pressure the works cancel, and the heat is the only gain.
        ledger = closure === GYROTROPIC ? report.gyrotropic_pressure : report.pressure
        gains = (ledger.delta_kinetic, ledger.delta_magnetic, ledger.delta_electron)
        @test near(gains, energies[2] - energies[1], rounded)
        books = (ledger.particle_work, ledger.ion_current_work, ledger.current_work)
        @test near((books..., ledger.pressure_work), works, rounded)
        @test near(ledger.pressure_rate_work, joule - work, rounded)
        @test near(ledger.defects, 0, solved)
        @test near(ledger.energy_change, supplied, solved)
        @test ledger.scale == max(1, maximum(old.p))
        eta == 0 || @test near(report.joule_work, joule, rounded)
        heat == 0 || @test near(report.external_heat_work, supplied, rounded)
    end

    d = implicit_hybrid_diagnostics(st, species)
    parts = (d.energy.kinetic, d.energy.magnetic, d.energy.electron_internal)
    @test near(parts, energies[2], rounded)
    @test d.energy.total ≈ sum(parts) && d.energy.electron_inertia == 0
    @test near(d.momentum.total, momentum(new), rounded)
    @test (d.time, d.step, d.last_dt) == clock && d.velocity_time_offset == 0

    # Residuals are relative to the largest old value, but at least to one. The residual is
    # evaluated at both ends, for each Krylov vector, and twice for each Newton iteration, to
    # verify the linear solution and to try it.
    speeds = [abs(v) for p in old.particles for v in p.v]
    scales = (solver.velocity_scale, solver.magnetic_scale)
    @test scales == (max(1, maximum(speeds)), max(1, maximum(abs, old.B)))
    @test solver.tolerance ≈ 64eps() + 1e-12 * solver.initial_residual
    fixed = 2 + solver.linear_iterations + 2 * solver.newton_iterations
    @test solver.residual_evaluations == fixed + solver.backtracks
    return solver
end

# The gain of the heating rises from 0 to 1 in one unit of time and falls back in another.
const PULSE = (times = (0, 1, 2), gains = (0, 1, 0))
const POWER = [64.0 + 8i - 4j for i = 1:5, j = 1:3]

@testset "One step solves the midpoint equations and conserves energy and momentum" begin
    @testset "isothermal electrons" begin
        st, species = plasma(ISOTHERMAL)
        slow = check_step(st, species, STEP)
        check_step(st, species, STEP / 2)
        fast = check_step(plasma(ISOTHERMAL; preconditioner = :hall)..., STEP)
        @test 8 * fast.linear_iterations <= slow.linear_iterations
    end
    @testset "heated electrons" begin
        heating = (; electron_heat_power_density = POWER, electron_heat_envelope = PULSE)
        options = (; shape = PCS(), subcycles = 2, preconditioner = :hall_advection)
        st, species = plasma(EVOLVING; heating..., options...)
        # The dose is the integral of the gain, h^2/2, and the pressure takes 5/3 - 1 of it.
        check_step(st, species, STEP; heat = 2 / 3 * vec(POWER) * STEP^2 / 2)
    end
    @testset "resistive electrons with limited heat conduction" begin
        options = (; subcycles = 4, preconditioner = :hall_advection_chain)
        fast = check_step(plasma(LIMITED; resistivity = 1 / 16, options...)..., STEP)
        @test fast.linear_iterations <= 3 * fast.newton_iterations
    end
    @testset "gyrotropic electrons" begin
        check_step(plasma(GYROTROPIC; subcycles = 2, preconditioner = :hall)..., STEP)
    end
end

@testset "Resistive heating and heat conduction enter the pressure equation" begin
    # The residual of arbitrary new values shows the law without a solution.
    for closure in (aligned(0, 0), aligned(1 / 8, 1 / 8), aligned(1 / 8, 1 / 32))
        st, species = plasma(closure; resistivity = 1 / 16, ready = false)
        old = snapshot(st, species)
        H._implicit_hybrid_stage!(st, species, STEP)
        z = st.work.z + [sin(i) / 16 for i in eachindex(st.work.z)]
        residual = similar(z)
        H._implicit_hybrid_residual!(residual, st, z)
        expected = z - midpoint(st, old, z, STEP).rhs
        # After the 54 velocities come 45 values of B, relative to the largest one, and 15 of p.
        residual[55:99] *= maximum(abs, old.B)
        @test near(residual[55:end], expected[55:end], 1024eps())
    end
end

@testset "A heat source delivers the dose of its schedule up to its energy limit" begin
    # A uniform plasma at rest takes all heat into its pressure.
    full = prod(LENGTHS) / 4
    for (schedule, doses) in (
        (; electron_heat_envelope = PULSE) => (9 / 32, 7 / 16, 9 / 32, 0),
        (; electron_heat_envelope = PULSE, electron_heat_energy_limit = full / 2) =>
            (9 / 32, 7 / 32, 0, 0),
        (; electron_heat_energy_limit = 3full / 2) => (3 / 4, 1 / 2, 1 / 4, 0),
    )
        heating = (; electron_heat_power_density = 1 / 4, schedule...)
        st, species = plasma(EVOLVING; wave = 0, drift = (0, 0, 0), shape = PCS(), heating...)
        delivered = 0.0
        for (h, dose) in zip((3 / 4, 1 / 2, 1, 1 / 4), doses)
            step!(st, species, h)
            delivered += dose
            heat = implicit_hybrid_diagnostics(st, species).external_heat
            @test (heat.power_density, heat.elapsed) == (1 / 4, st.time[])
            @test heat.gain_one_power ≈ full
            @test heat.last_work ≈ st.last_report.external_heat_work ≈ dose * full
            @test heat.cumulative_work ≈ delivered * full
            @test all(≈(1 / 2 + 2 / 3 * delivered / 4), st.fields.pe)
            limit = get(schedule, :electron_heat_energy_limit, nothing)
            if limit === nothing
                @test heat.reservoir === nothing
            else
                @test heat.reservoir.initial_energy == limit
                @test near(heat.reservoir.remaining_energy, limit - delivered * full, 8eps())
            end
        end
    end
end

@testset "An infinite electron energy is reported without a defect" begin
    # A uniform plasma at rest keeps its pressure. Its energy p*V/(1.01 - 1) is about 3e309.
    st, species = plasma(EvolvingElectrons(1.01); wave = 0, drift = (0, 0, 0), shape = PCS())
    st.fields.pe .= 1e308
    step!(st, species, STEP)
    solver = st.last_report.solver
    @test (solver.electron_free_energy_before, solver.electron_free_energy_after) == (Inf, Inf)
    @test solver.range_status === :unresolved_free_energy_range
    @test solver.free_energy_defect === nothing && all(==(1e308), st.fields.pe)
    # Isothermal electrons have another report.
    other, ions = plasma(ISOTHERMAL; wave = 0, drift = (0, 0, 0))
    step!(other, ions, STEP)
    other.last_report = st.last_report
    check_inputs("isothermal report policy" => () -> implicit_hybrid_diagnostics(other, ions))
end

@testset "The recommended step resolves the fastest process" begin
    # The advice is a quarter of the shortest time, with the largest wave numbers of the grid.
    kx, ky = 4pi / LENGTHS[1], 2pi / LENGTHS[2]
    k, B = hypot(kx, ky), hypot(GUIDE...)
    uniform(closure; options...) = plasma(closure; wave = 0, drift = (0, 0, 0), options...)
    fastest(st, rate) = recommended_dt(st) ≈ 1 / 4 / rate
    # A whistler has the rate H = k^2*B/n and a compression F = k*sqrt(B^2/n + c), where c is the
    # slope of the pressure over the density. Together they have H/2 + sqrt(H^2/4 + F^2).
    waves(b, c) = k^2 * b / 2 + hypot(k^2 * b / 2, k * sqrt(b^2 + c))

    st, _ = uniform(ISOTHERMAL)
    foreach(b -> b ./= 64, st.fields.B)
    @test fastest(st, waves(B / 64, 1 / 2))
    # The electrons flow with the ions and carry the current.
    st.fields.ui[1][2], st.fields.ui[2][1], st.fields.J[1][3] = -100, 300, 50
    @test fastest(st, kx * (100 + 50) + ky * 300)

    st, species = uniform(EVOLVING; shape = PCS(), subcycles = 2)
    st.fields.pe[1] = 2
    @test fastest(st, waves(B, 5 / 3 * 2))
    # The orbits are resolved by the substeps.
    st.fields.n .= 2.0^40
    @test fastest(st, B / 2)
    species[1].v[2][1] = -1000
    @test fastest(st, 1000 / SPACING[2] / 2)

    st, _ = uniform(GYROTROPIC)
    @test fastest(st, waves(B, 3 * 3 / 4))
    st, _ = uniform(LIMITED; resistivity = 1 / 16)
    foreach(b -> b ./= 1024, st.fields.B)
    st.fields.pe .= 1e-6
    @test fastest(st, k^2 / 16)
    st.fields.pe .= 16
    @test fastest(st, 2 / 3 * (16 / (3 / 4))^(5 / 2) / 8 * k^2)

    @test recommended_dt(st; safety = 1) ≈ 4 * recommended_dt(st)
    @test recommended_dt(st; max_dt = 1e-9) == 1e-9
    @test recommended_dt(st; max_dt = floatmin()) == 0
    check_inputs(
        "safety must be finite and positive" => () -> recommended_dt(st; safety = 0),
        "safety must be in (0, 1]" => () -> recommended_dt(st; safety = 2),
        "max_dt must be finite and positive" => () -> recommended_dt(st; max_dt = 0),
    )
    # A late clock cannot count a short step.
    st, species = uniform(EVOLVING; shape = PCS())
    step!(st, species, 2.0^60)
    @test recommended_dt(st) == 0
    # Nothing happens in a cold plasma without a field, and the clock itself sets the limit.
    st, species = uniform(EVOLVING; shape = PCS())
    foreach(a -> a .= 0, (st.fields.B..., st.fields.pe))
    @test recommended_dt(st) == floatmax()
    step!(st, species, 2.0^1000 + 3 * 2.0^970)
    dt = recommended_dt(st)
    @test isfinite(st.time[] + dt) && isinf(st.time[] + nextfloat(dt))
end

@testset "The number of a file format names the electrons, the shape and the solver" begin
    # The table in docs/IMPLICIT_HYBRID.md.
    modes = (
        (:identity, 1),
        (:hall, 1),
        (:hall_advection, 1),
        (:identity, 2),
        (:hall, 2),
        (:hall_advection, 2),
        (:boris_chain, 2),
        (:hall_advection_chain, 2),
    )
    for (closure, shape, formats) in (
        (ISOTHERMAL, CIC(), (1, 3, 5, 10, 12, 14, 25, 26)),
        (EVOLVING, PCS(), 512 .+ (2, 4, 6, 11, 13, 15, 25, 26)),
        (TransportElectrons(5 / 3), TSC(), 256 .+ (7, 8, 9, 16, 17, 18, 25, 26)),
        (ConductingElectrons(5 / 3; κ = 1 / 8), CIC(), 19:26),
        (aligned(1 / 8, 1 / 32), CIC(), 27:34),
        (LIMITED, CIC(), 35:42),
    )
        for ((preconditioner, subcycles), format) in zip(modes, formats)
            st, _ = plasma(closure; shape, preconditioner, subcycles, ready = false)
            @test H._implicit_hybrid_checkpoint_schema(st) == format
        end
    end
    @test H._implicit_hybrid_checkpoint_schema(first(plasma(GYROTROPIC; ready = false))) == 211
    for (electron_heat_power_density, electron_heat_energy_limit, format) in
        ((1, nothing, 42), (POWER, nothing, 84), (1, 1, 126), (POWER, 1, 168))
        heating = (; electron_heat_power_density, electron_heat_energy_limit)
        st, _ = plasma(EVOLVING; shape = PCS(), ready = false, heating...)
        @test H._implicit_hybrid_checkpoint_schema(st) == 512 + 2 + format
    end
    # A file also holds the coefficients of the closure.
    for (closure, other) in (
        (ConductingElectrons(5 / 3; κ = 1 / 8), ConductingElectrons(5 / 3; κ = 1 / 4)),
        (aligned(1 / 8, 1 / 32), aligned(1 / 8, 0)),
    )
        content(c) = H._implicit_hybrid_configuration(
            first(plasma(c; preconditioner = :hall_advection, ready = false)),
        )
        @test isequal(content(closure), content(closure))
        @test !isequal(content(closure), content(other))
    end
end
