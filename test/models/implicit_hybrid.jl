# Implicit midpoint ions, magnetic field and electron pressure on a periodic Fourier grid.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
include("support/implicit_hybrid.jl")

const ISOTHERMAL, EVOLVING = IsothermalElectrons(1 / 2), EvolvingElectrons(5 / 3)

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
#     B1 = B0 - h*curl(field),    p1 = p0 + h*rate + heat.
#
# Here E is the field without the friction of this species. The densities and the fluxes are
# means of the clouds in the middle of all substeps. Return the right-hand sides in the order
# of z.
function midpoint(st, old, z, h; heat = 0)
    N, tau, done = st.subcycles, h / st.subcycles, 0
    parts, legs, ends = [], [], []
    for (s, p) in enumerate(old.particles)
        r, F = zeros(15), zeros(15, 3)
        x, v, count = p.x, p.v, length(p.weight)
        for _ = 1:N
            next = reshape(z[done.+(1:3count)], count, 3)
            done += 3count
            mean = (v + next) / 2
            G = clouds(st.shape, x + tau / 2 * mean[:, 1:2])
            charge = p.q / N / VOLUME * p.weight
            r += G * charge
            F += G * (charge .* mean)
            push!(legs, (; s, p, v, mean, G))
            x, v = x + tau * mean[:, 1:2], next
        end
        push!(parts, (p.q, r, F))
        push!(ends, (; x, v))
    end
    new = reshape(z[(done+1):end], 15, :)
    B, pressures = (old.B + new[:, 1:3]) / 2, (old.p + new[:, 4:end]) / 2
    n, M = sum(part -> part[2], parts), sum(part -> part[3], parts)
    e = electrons(st.model, n, M, B, pressures; parts)
    rhs, work = Float64[], 0.0
    for (; s, p, v, mean, G) in legs
        E = G' * e.pushes[s]
        append!(rhs, v + tau * p.q / p.m * (E + crossed(mean, G' * B)))
        work += tau * p.q * dot(p.weight, dots(mean, E))
    end
    append!(rhs, old.B - h * curl(e.field), old.p + h * e.rate .+ heat)
    pushed = sum(dot(F, E) for ((_, _, F), E) in zip(parts, e.pushes))
    return (; e..., n, pushed, M, rhs, work, ends, new)
end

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
    parts = map(new.particles, mid.ends) do p, goal
        @test p.v == goal.v
        @test near(rem.(p.x - goal.x, [LENGTHS...]', RoundNearest), 0, 8eps())
        G, charge = clouds(st.shape, p.x), p.q / VOLUME * p.weight
        (p.q, G * charge, G * (charge .* p.v))
    end
    n, M = sum(part -> part[2], parts), sum(part -> part[3], parts)
    e = electrons(st.model, n, M, new.B, new.p; parts)
    @test near(hcat(new.n, new.u, new.J), hcat(n, M ./ n, e.J), rounded)
    @test near(new.E, e.field, rounded)

    # Works of the electric field on the ions, on their flux and on the current, and of the
    # electron flow against the pressure force. Friction turns these works into heat.
    volume = h * VOLUME
    joule = volume * sum(mid.friction_heat)
    work = -volume * dot(mid.w, mid.force)
    works = [mid.work, volume * mid.pushed, volume * dot(mid.J, mid.field), work]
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
    # verify the linear solution and to try it. No linear solution fills the memory and restarts.
    speeds = [abs(v) for p in old.particles for v in p.v]
    scales = (solver.velocity_scale, solver.magnetic_scale)
    @test scales == (max(1, maximum(speeds)), max(1, maximum(abs, old.B)))
    @test solver.tolerance ≈ 64eps() + 1e-12 * solver.initial_residual
    fixed = 2 + solver.linear_iterations + 2 * solver.newton_iterations
    @test solver.residual_evaluations == fixed + solver.backtracks
    return solver
end

@testset "One step solves the midpoint equations and conserves energy and momentum" begin
    @testset "isothermal electrons" begin
        st, species = plasma(ISOTHERMAL)
        slow = check_step(st, species, STEP)
        check_step(st, species, STEP / 2)
        fast = check_step(plasma(ISOTHERMAL; preconditioner = :hall)..., STEP)
        # Without restarts even the slow solution takes the fewest possible iterations.
        @test 6 * fast.linear_iterations <= slow.linear_iterations
        @test fast.linear_iterations <= 24
        plain, hall = map((:identity, :hall)) do preconditioner
            check_step(plasma(ISOTHERMAL; preconditioner)..., 2 * STEP).linear_iterations
        end
        @test 8 * hall <= plain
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
        fast = check_step(plasma(CONDUCTING; resistivity = 1 / 16, options...)..., STEP)
        # Together the solutions reduce the residual by about 1e12 = 4^20.
        @test fast.linear_iterations <= 30
        # Without resistivity nothing warms cold electrons.
        st, species = plasma(CONDUCTING; options...)
        st.fields.pe .= 0
        step!(st, species, STEP)
        @test all(iszero, st.fields.pe) && st.last_report.solver.newton_iterations > 0
    end
    @testset "gyrotropic electrons" begin
        options = (; subcycles = 2, preconditioner = :hall)
        check_step(plasma(GYROTROPIC; options...)..., STEP)
        # A plasma at rest leaves no residual, which its next step must accept.
        st, species = plasma(GYROTROPIC; wave = 0, drift = REST, options...)
        foreach(_ -> step!(st, species, STEP), 1:2)
        ledger = st.last_report.gyrotropic_pressure
        @test ledger.exact_perpendicular_residual == ledger.exact_parallel_residual == 0
        @test st.step[] == 2 && all(==(1 / 2), st.fields.pe)
    end
end

@testset "Resistive heating and heat conduction enter the pressure equation" begin
    # The residual of arbitrary new values shows the law without a solution.
    for closure in (aligned(0, 0), aligned(1 / 8, 1 / 8), aligned(1 / 8, 1 / 32))
        st, species = plasma(closure; resistivity = 1 / 16, ready = false)
        st.fields.pe .*= 4
        old = snapshot(st, species)
        H._implicit_hybrid_stage!(st, species, STEP)
        z = st.work.z + [sin(i) / 16 for i in eachindex(st.work.z)]
        residual = similar(z)
        H._implicit_hybrid_residual!(residual, st, z)
        expected = z - midpoint(st, old, z, STEP).rhs
        # After 54 velocities below one come 45 values of B and 15 of p. The solver divides each
        # group and its residuals by the largest old value.
        units = [ones(54); fill(maximum(abs, old.B), 45); fill(maximum(old.p), 15)]
        @test [H._implicit_pic_scale(st, i, 54) for i in eachindex(z)] == units
        @test near((units.*residual)[55:end], expected[55:end], 1024eps())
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
        st, species = plasma(EVOLVING; wave = 0, drift = REST, shape = PCS(), heating...)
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
    st, species = plasma(EvolvingElectrons(1.01); wave = 0, drift = REST, shape = PCS())
    st.fields.pe .= 1e308
    step!(st, species, STEP)
    solver = st.last_report.solver
    @test (solver.electron_free_energy_before, solver.electron_free_energy_after) == (Inf, Inf)
    @test solver.range_status === :unresolved_free_energy_range
    @test solver.free_energy_defect === nothing && all(==(1e308), st.fields.pe)
    # Isothermal electrons have another report.
    other, ions = plasma(ISOTHERMAL; wave = 0, drift = REST)
    step!(other, ions, STEP)
    other.last_report = st.last_report
    check_inputs("isothermal report policy" => () -> implicit_hybrid_diagnostics(other, ions))
end

@testset "The recommended step resolves the fastest process" begin
    # The advice is a quarter of the shortest time, with the largest wave numbers of the grid.
    kx, ky = 4pi / LENGTHS[1], 2pi / LENGTHS[2]
    k, B = hypot(kx, ky), hypot(GUIDE...)
    uniform(closure; options...) = plasma(closure; wave = 0, drift = REST, options...)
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
    # A half of each substep must be a normal number.
    smallest = 4 * floatmin()
    @test recommended_dt(st; max_dt = smallest) == smallest
    @test recommended_dt(st; max_dt = prevfloat(smallest)) == 0
    # The orbits are resolved by the substeps.
    st.fields.n .= 2.0^40
    @test fastest(st, B / 2)
    species[1].v[2][1] = -1000
    @test fastest(st, 1000 / SPACING[2] / 2)

    st, _ = uniform(GYROTROPIC)
    @test fastest(st, waves(B, 3 * 3 / 4))
    st, _ = uniform(CONDUCTING; resistivity = 1 / 16)
    foreach(b -> b ./= 1024, st.fields.B)
    st.fields.pe .= 1e-6
    @test fastest(st, k^2 / 16)
    st.fields.pe .= 16
    @test fastest(st, 2 / 3 * (16 / (3 / 4))^(5 / 2) / 8 * k^2)

    @test recommended_dt(st; safety = 1) ≈ 4 * recommended_dt(st)
    @test recommended_dt(st; max_dt = 1e-9) == 1e-9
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
        (CONDUCTING, CIC(), 35:42),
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
    # A file also holds the coefficients of the closure and the number of substeps.
    content(closure, shape = CIC(); options...) = H._implicit_hybrid_configuration(
        first(plasma(closure; shape, preconditioner = :hall_advection, ready = false, options...)),
    )
    @test !isequal(content(CONDUCTING; subcycles = 2), content(CONDUCTING; subcycles = 4))
    isotropic(κ) = ConductingElectrons(5 / 3; κ)
    models = (
        (TransportElectrons(5 / 3), TSC()) => (TransportElectrons(3 / 2), TSC()),
        (isotropic(1 / 8),) => (isotropic(1 / 4),),
        (aligned(1 / 8, 1 / 32),) => (aligned(1 / 8, 0),),
        (CONDUCTING,) => (conducting(1 / 8, 0),),
    )
    inverses = map(models) do (closure, other)
        @test isequal(content(closure...), content(closure...))
        @test !isequal(content(closure...), content(other...))
        return content(closure...).preconditioner
    end
    # The inverse of the first closure knows no conductivity, and each other one has its own.
    @test allunique(inverses)
    # The ratio of the specific heats counts with all digits, also beyond those of the grid.
    ratio = big(5) / 3
    first_file, other_file = map((ratio, nextfloat(ratio))) do γ
        content(EvolvingElectrons(γ), PCS())
    end
    @test !isequal(first_file, other_file)
end
