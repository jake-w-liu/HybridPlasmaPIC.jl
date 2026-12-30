# Implicit midpoint particles and fields on periodic Yee grids with triangular clouds.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
include("support/implicit_yee.jl")

const STEP = 1 / 4
const CELLS, SPACING, GUIDE = (4, 3, 3), (1.0, 0.5, 0.25), (0.5, 1.0, -1.0)
const NODAL, UNIFORM = [2, -3, 1 / 2, 1 / 4], -1 / 16

advance!(st, species) = step!(st, species, STEP)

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

@testset "Zero Newton updates constrain the previous periodic current" begin
    function resting()
        grid = YeeGrid((4,), (4.0,); boundaries = (:periodic,))
        species = [ParticleSet{1,Float64}(1; q, m = 1) for q in (-1, 1)]
        for ps in species
            ps.x[1][1] = 1.5
            ps.weight[1] = 1
        end
        st = ImplicitYeeEMPICStepper(grid, species; shape = cloud(1 / 4))
        return init!(st, species), species
    end
    message = "current violates the recorded Ampère residual"
    refused = [message => s -> (s.current[2][1] = 1; s)]
    check_restart(resting, advance!; refused)
    st, species = resting()
    advance!(st, species)
    @test iszero(st.last_report.newton_iterations) && iszero(st.last_report.exact_residuals[2])
    st.J[2][1] = 1
    @test_throws message implicit_yee_em_diagnostics(st)
    @test_throws message step!(st, species, 0.0)
    @test_throws message advance!(st, species)
    st.J[2][1] = 0
    @test advance!(st, species) === st

    st, species = resting()
    species[1].v[2][1] = 1 / 2
    step!(st, species, eps())
    @test iszero(st.last_report.newton_iterations) && any(!iszero, st.J[2])
    @test step!(st, species, 0) === st
    # A small z current fits under the y Ampère row. No particle
    # moved along z, and the first iterate kept every velocity.
    r = st.last_report
    @test r.exact_residuals[2] >= eps() / 8
    motion = "current has no motion along its axis"
    moments = "particle moments changed without a Newton update"
    st.J[3][1] = 1 / 8
    @test_throws motion implicit_yee_em_diagnostics(st)
    @test_throws motion step!(st, species, 0)
    st.J[3][1] = 0
    z = zero(r.delta_kinetic)
    bad = replaced(r; momentum_change = (z, big(1) // 2, z))
    st.last_report = bad
    @test_throws moments step!(st, species, eps())
    st.last_report = r
    @test step!(st, species, 0) === st
    function moving()
        model, rows = resting()
        rows[1].v[2][1] = 1 / 2
        return model, rows
    end
    check_restart(
        moving,
        (st, ps) -> step!(st, ps, eps());
        refused = [
            motion => s -> (s.current[3][1] = 1 / 8; s),
            moments => edit(; last_report = bad),
        ],
    )
end

@testset "Periodic line subcycles preserve the initial motion" for law in
                                                                   (:nonrelativistic, :relativistic)
    grid = YeeGrid((4,), (4.0,); boundaries = (:periodic,))
    rows = [ParticleSet{1,Float64}(1; q, m = 1) for q in (-1, 1)]
    for ps in rows
        ps.x[1][1] = 1.5
    end
    rows[1].v[2][1] = 1 / 2
    st = ImplicitYeeEMPICStepper(
        grid,
        rows;
        shape = cloud(1 / 4),
        kinematics = law,
        subcycles = (2, 1),
    )
    init!(st, rows)
    step!(st, rows, eps())
    r = H._pyee_common_report(st.last_report)
    @test iszero(r.newton_iterations) && r.exact_residuals[2] >= eps() / 8
    @test step!(st, rows, 0) === st
    st.J[3][1] = 1 / 8
    @test_throws "current has no motion along its axis" implicit_yee_em_diagnostics(st)
    @test_throws "current has no motion along its axis" step!(st, rows, 0)
    st.J[3][1] = 1
    @test_throws "current violates the recorded Ampère residual" step!(st, rows, eps())
    @test st.step[] == 1 && st.time[] == eps()
    st.J[3][1] = 0
    @test step!(st, rows, eps()) === st
end

@testset "Periodic tensor currents require an admissible mean and motion" for D in (2, 3)
    function pair(speed = 0.0; balanced = false, subcycles = 1)
        n = ntuple(_ -> 2, D)
        g = YeeGrid(n, Float64.(n); boundaries = ntuple(_ -> :periodic, D))
        species = [ParticleSet{D,Float64}(1; q, m = 1) for q in (-1, 1)]
        species[1].v[3][1] = speed
        motion = D == 2 ? :relativistic : :nonrelativistic
        balanced && (species[2].v[3][1] = speed)
        st = ImplicitYeeEMPICStepper(
            g,
            species;
            shape = cloud(1 / 4),
            kinematics = motion,
            subcycles,
        )
        return init!(st, species), species
    end
    function shear!(a)
        for i in CartesianIndices(a)
            a[i] = isodd(i[1]) ? 1 : -1
        end
    end
    mean_error = "mean current violates the Ampère residual"
    motion_error = "current has no motion along its axis"
    refused = [
        mean_error => s -> (fill!(s.current[3], 1); s),
        motion_error => s -> (shear!(s.current[3]); s),
    ]
    check_restart(pair, advance!; refused)
    st, ps = pair()
    advance!(st, ps)
    fill!(st.J[3], 1)
    @test_throws mean_error implicit_yee_em_diagnostics(st)
    shear!(st.J[3])
    @test_throws motion_error step!(st, ps, 0)
    @test_throws motion_error advance!(st, ps)
    @test st.step[] == 1 && st.time[] == STEP
    fill!(st.J[3], 0)
    @test advance!(st, ps) === st

    # Opposite charges can move together. A spurious z current varying
    # only in x then passes motion, mean, continuity and work checks.
    row_error = "current violates the recorded Ampère residual"
    check_restart(
        () -> pair(0.5; balanced = true),
        advance!;
        refused = [row_error => s -> (shear!(s.current[3]); s)],
    )
    for subcycles in (1, 2)
        st, ps = pair(0.5; balanced = true, subcycles)
        advance!(st, ps)
        r = H._pyee_common_report(st.last_report)
        @test iszero(r.newton_iterations) && all(iszero, r.exact_residuals)
        @test all(iszero, st.J)
        shear!(st.J[3])
        @test_throws row_error implicit_yee_em_diagnostics(st)
        @test_throws row_error step!(st, ps, 0)
        @test_throws row_error advance!(st, ps)
        @test st.step[] == 1 && st.time[] == STEP
        fill!(st.J[3], 0)
        @test advance!(st, ps) === st
    end

    # The original iteration can also carry a nonzero mean current.
    st, ps = pair(0.5)
    step!(st, ps, eps())
    @test any(!iszero, st.J[3]) && step!(st, ps, 0) === st
    fill!(st.J[3], 2)
    @test_throws mean_error implicit_yee_em_diagnostics(st)
end

@testset "Vacuum and tracers cannot carry a transverse current" begin
    function source_free(empty)
        grid = YeeGrid((4,), (4.0,); boundaries = (:periodic,))
        species = ParticleSet{1,Float64}[]
        if !empty
            for (q, weight) in ((0, 1), (1, 0))
                ps = ParticleSet{1,Float64}(1; q, m = 1)
                ps.x[1][1] = 0
                ps.weight[1] = weight
                ps.v[1][1] = 1 / 2
                push!(species, ps)
            end
        end
        st = ImplicitYeeEMPICStepper(grid, species; shape = cloud(0.5))
        st.fields.E[2][1] = 1 / 4
        return init!(st, species), species
    end
    message = "without mobile charge"
    # Jy is divergence free on a line and so escapes the continuity test.
    refused = [message => s -> (s.current[2][1] = 1; s)]
    check_restart(() -> source_free(true), advance!; refused)
    st, species = source_free(false)
    advance!(st, species)
    @test all(iszero, st.J) && species[1].x[1][1] == STEP / 2
    st.J[2][1] = 1
    @test_throws message implicit_yee_em_diagnostics(st)
    @test_throws message step!(st, species, 0.0)
    @test_throws message advance!(st, species)
    st.J[2][1] = 0
    @test advance!(st, species) === st
end

@testset "Periodic line Ampère uses the stored endpoint" begin
    for T in (Float32, Float64), direction in (-1, 1), scale in (T(64), T(128), inv(eps(T)))
        grid = YeeGrid((4,), (T(4),); boundaries = (:periodic,))
        species = [ParticleSet{1,T}(1; q, m = 1) for q in (1, -1, 1)]
        for (ps, v, w) in zip(species, (3 / 4, 3 / 8, 0), (1, 2, 1))
            ps.x[1][1] = 1.5
            ps.v[1][1] = direction * v
            ps.weight[1] = w * scale
        end
        st = ImplicitYeeEMPICStepper(grid, species; shape = cloud(T(1 / 4)), nonlinear_rtol = 0)
        h = eps(T)
        init!(st, species)
        step!(st, species, h / 2)
        @test iszero(st.last_report.energy_change)
        # The edge currents cancel. Only the first marker changes stored position at h.
        # Its rounded displacement moves h*scale between the two adjacent nodes.
        if scale == 64
            step!(st, species, h)
            r = st.last_report
            @test iszero(r.gauss) && all(iszero, st.J[1])
            @test r.exact_residuals[2] == maximum(abs, st.fields.E[1]) == 48h
            @test r.residuals[2] == 48h
            @test r.delta_field == 3 * (h * scale)^2 / 8
        else
            check_rejected(
                () -> step!(st, species, h),
                ["endpoint_domain", "exact_final_residual"],
                st,
                species,
            )
            @test !st.busy[]
            @test step!(st, species, h / 2) === st
            @test iszero(st.last_report.energy_change)
        end
    end
end

@testset "The conditioned electric field must pass its own Gauss check" for T in (Float32, Float64)
    grid = YeeGrid((4,), (T(4),); boundaries = (:periodic,))
    species = [ParticleSet{1,T}(1; q, m = 1) for q in (-1, 1)]
    species[1].x[1][1], species[2].x[1][1] = 0.85, 1.6
    st = ImplicitYeeEMPICStepper(grid, species; shape = cloud(T(0.7)))
    # The alternating seed vanishes in the prefix solve. Its large differences
    # must not hide the charge lost when adding the mean field to the prefix.
    original() = contents(st.fields, species, st.initialized[], st.time[], st.step[])
    for amplitude in (zero(T), T(1e8))
        st.fields.E[1] .= T(1e5) .+ amplitude .* [1, -1, 1, -1]
        before = original()
        @test_throws "constraint_tolerance" init!(st, species)
        @test isempty(differences(original(), before))
    end
    st.fields.E[1] .-= 1e5
    @test init!(st, species) === st
    @test implicit_yee_em_diagnostics(st).gauss <= 256eps(T)
    @test step!(st, species, 0) === st
end

@testset "Gauss still holds when a transverse wave loses its electric amplitude" begin
    grid = YeeGrid((2, 2), (2.0, 2.0); boundaries = (:periodic, :periodic))
    species = ParticleSet{2,Float64}[]
    st = ImplicitYeeEMPICStepper(
        grid,
        species;
        shape = cloud(0.5),
        background_charge = [0.1 0.1; -0.1 -0.1],
    )
    # At h*sqrt(8) = 2 the midpoint map rotates the checkerboard by pi/2.
    # Without it the scale falls to one. The mean Ex is then too large for
    # differences of its rounded values to resolve the fixed column charge.
    wave = 1e3 .* [1 -1; -1 1]
    st.fields.E[1] .= 1e6 .+ wave
    st.fields.E[2] .= .-wave
    init!(st, species)
    check_rejected(
        () -> step!(st, species, inv(sqrt(2.0))),
        ["endpoint_domain", "constraint_tolerance"],
        st,
        species,
    )
    @test advance!(st, species) === st
    @test implicit_yee_em_diagnostics(st).gauss <= 256eps()
    # The two fluxes can cancel. Their absolute sum still cannot exceed
    # twice the opening electric norm on each of the two unit faces.
    report = st.last_report
    impossible = 4 * Q(report.scales[2]) + 1
    st.last_report = replaced(report; charge_scale = impossible)
    @test_throws "opening charge scale" implicit_yee_em_diagnostics(st)
end

@testset "Exactly zero defects cannot certify an arbitrary opening charge scale" begin
    species = [ParticleSet{1,Float64}(1; q, m = 1) for q in (-1, 1)]
    foreach(ps -> fill!(ps.x[1], 0.25), species)
    grid = YeeGrid((4,), (4.0,); boundaries = (:periodic,))
    st = ImplicitYeeEMPICStepper(grid, species; shape = cloud(0.5))
    # Both populations share the exact E cross B drift, so J and the force vanish.
    fill!(st.fields.E[2], 4)
    fill!(st.fields.B[1], 1)
    foreach(ps -> fill!(ps.v[3], -4), species)
    init!(st, species)
    advance!(st, species)
    report = st.last_report
    @test iszero(report.gauss) && iszero(report.continuity) && report.charge_scale == 2
    saved = H._checkpoint_state(st, species)
    # The transverse field makes the electric norm alone an insufficient bound.
    for scale in Q[1, 3, big(10)^99]
        wrong = replaced(report; charge_scale = scale)
        damaged = merge(saved, (; last_report = wrong))
        check_rejected(
            () -> H._restore_checkpoint_state!(st, species, damaged),
            "opening charge scale",
            st,
            species,
        )
        st.last_report = wrong
        @test_throws "opening charge scale" implicit_yee_em_diagnostics(st)
        @test_throws "opening charge scale" advance!(st, species)
        st.last_report = report
    end
    @test advance!(st, species) === st
end

@testset "Live fields match the conditioned subcycle solution" begin
    for build in (chain, space)
        st, species = build()
        advance!(st, species)
        for field in (st.fields.E[2], st.fields.B[1])
            original = copy(field)
            field .*= -1
            @test_throws "closing fields differ" implicit_yee_em_diagnostics(st)
            @test_throws "closing fields differ" step!(st, species, 0)
            @test_throws "closing fields differ" advance!(st, species)
            copyto!(field, original)
        end
        original = copy(st.J[2])
        fill!(st.J[2], 0)
        @test_throws "current differs from the reported grid work" implicit_yee_em_diagnostics(st)
        copyto!(st.J[2], original)
        @test advance!(st, species) === st
    end
end

@testset "The completed interval agrees with the live velocities" begin
    for (options, message) in (
        ((kinematics = :relativistic,), "proper momenta differ"),
        ((subcycles = (4, 2),), "velocities differ"),
        ((kinematics = :relativistic, subcycles = (2, 1)), "velocities differ"),
    )
        st, species = line(; options...)
        advance!(st, species)
        saved = saved_state(st, species)
        v = species[2].v[2]
        original = v[1]
        # A sign flip preserves kinetic energy but changes the last substep.
        v[1] = haskey(options, :subcycles) ? -original : original + 1
        @test_throws message implicit_yee_em_diagnostics(st)
        @test_throws message step!(st, species, 0)
        @test_throws message advance!(st, species)
        v[1] = original
        @test isempty(differences(saved_state(st, species), saved))
        @test advance!(st, species) === st
    end
    st, species = chain()
    advance!(st, species)
    saved = saved_state(st, species)
    # Changing an opening proper velocity preserves the closing solution
    # but invalidates the reported change in particle momentum.
    v = st.orbit_phase.interval.velocity[2]
    v[end] = -v[end]
    @test_throws "momentum change" implicit_yee_em_diagnostics(st)
    @test_throws "momentum change" step!(st, species, 0)
    @test_throws "momentum change" advance!(st, species)
    v[end] = -v[end]
    @test isempty(differences(saved_state(st, species), saved))
    @test advance!(st, species) === st
end

@testset "Straight orbits on a line solve the midpoint equations" begin
    st, species = line(; nonlinear_rtol = 1e-12)
    check_step(st, species, STEP)
    check_step(st, species, STEP / 2)
    before = saved_state(st, species)
    @test step!(st, species, 0) === st
    @test isempty(differences(saved_state(st, species), before))
    # A new start forgets the last step.
    init!(st, species)
    @test st.step[] == 0 && all(J -> all(iszero, J), st.J)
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
    st, species = chain(; nonlinear_rtol = 1e-12)
    check_step(st, species, STEP; density = NODAL)
    # The second step starts where the first one ended exactly, not at the stored place.
    check_step(st, species, STEP / 2; density = NODAL)
    # Lorentz factors up to 7e5.
    check_step(chain(; speeds = (2^21, 2^19))..., STEP; density = NODAL)
end

@testset "Relativistic orbits in a plane solve the midpoint equations" begin
    # Each orbit passes a node with an edge or the center of its cloud up to three times.
    check_step(plane(; max_orbit_segments = 4)..., STEP; density = UNIFORM)
end

# Heavy particles fly two cells along each axis in every substep. The centers and the edges of
# their clouds pass nodes at seven different times, often together, which leaves eight pieces.
function diagonal(max_orbit_segments)
    masses = (2.0^60, 2.0^60)
    st, species = space(; masses, max_orbit_segments, ready = false)
    for (p, substeps) in zip(species, (2, 1)), d = 1:3
        p.x[d] .= 0
        p.v[d] .= 2 * SPACING[d] * substeps / STEP
    end
    return init!(st, species), species
end

@testset "Substeps in space solve the midpoint equations" begin
    check_step(space()..., STEP)
    check_step(diagonal(8)..., STEP)
end

# The electrons and ions creep along the line by 2^-106 to 2^-108 in each substep, but move fast
# across it. They are so heavy that no force changes their speeds by more than 2^-106.
function creeping()
    masses = (2.0^110, 2.0^110)
    st, species = chain(; kinematics = :nonrelativistic, masses, ready = false)
    foreach(p -> p.v[1] .= 2.0^-104, species)
    return init!(st, species), species
end

@testset "Trial points agree with exact numbers, which decide in case of doubt" begin
    for build in (line, chain, plane, space)
        check_trial(build()..., STEP)
    end
    # The average over an orbit divides by its length. The trial points cannot resolve such short
    # orbits, so the solve starts again in exact numbers.
    st, species = creeping()
    H._pyee_stage!(st, species, STEP)
    check_inputs("final_residual" => () -> H._implicit_pic_solve!(st, Float64))
    st, species = creeping()
    check_step(st, species, STEP; density = NODAL)
    check_restart(creeping, advance!)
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
        "clock cannot follow" => s -> merge(report(; time = 2STEP)(s), (; time = 2STEP)),
        "exact scalar must be finite" => report(; gauss = big(1) // 0),
        "compatible Yee scalar must be finite" => report(; tolerance = NaN),
        "residual/scale policy" => report(; scales = (0.5, 1.0, 1.0)),
        "counters differ" => report(; backtracks = -1),
        "counters differ" => report(; residual_evaluations = 2),
        "constraint/bound values" => report(; path_error = big(4) // 1),
        "opening charge scale" => report(; charge_scale = big(1) // 1),
        "opening charge scale" => report(; charge_scale = big(10)^99 // 1),
        "work identities" => report(; energy_change = big(1) // 1),
        "ordered species count" => s -> merge(s, (; species = s.species[1:1])),
        "original factors" => s -> (s.species[1] = merge(s.species[1], (; m = 9.0)); s),
        "coordinate chart" => s -> (s.species[1].x[1][1] = 4; s),
        "exact physical neutrality" => s -> (s.species[1].weight[1] = 1; s),
        "fields must be finite" => s -> (s.fields.E[2][1] = NaN; s),
        "ordinary matching arrays" =>
            s -> merge(s, (; current = map(a -> Float32.(a), s.current))),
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

    # The schema-1 writer at 18989472 used the original GMRES target. Keep
    # the short-path records with the current target readable as well.
    st, species = line()
    advance!(st, species)
    saved = H._checkpoint_state(st, species)
    path = :straight_less_than_one_period_v1
    original = :newton_forward_jv_gmres_identity_armijo_v1
    record(schema; changes...) =
        (; saved..., schema, configuration = merge(saved.configuration, (; changes...)))
    advance!(st, species)
    for accepted in (
        record(1; path, solver = original),
        record(1; path, solver = saved.configuration.solver),
        record(2; solver = original),
    )
        other, few = line(; numbers = (2, 1))
        H._restore_checkpoint_state!(other, few, accepted)
        @test isempty(differences(contents(H._checkpoint_state(other, few)), contents(saved)))
        advance!(other, few)
        @test isempty(differences(saved_state(other, few), saved_state(st, species)))
    end
    for bad in (
        record(1; path, solver = :unknown),
        record(1; solver = original),
        record(1; path, solver = original, nonlinear_rtol = 1e-2),
        record(2; path, solver = original),
        record(2; solver = :newton_forward_jv_gmres_vacuum_maxwell_right_armijo_v1),
    )
        restore!() = H._restore_checkpoint_state!(st, species, bad)
        check_rejected(restore!, "solver policies must match", st, species)
    end
end

@testset "The saved opening must allow every earlier half leg in $T" for T in (Float32, Float64)
    valid(t, count) = H._pyee_opening_clock((2, 4), t, one(T), count + 1, one(T))
    unit = 8 * floatmin(T)
    n = Int(1) << precision(T)
    # After n minimum steps the clock spacing doubles. Another step must
    # reach at least the next float, even when the last addition masks it.
    for (count, earliest) in ((3, 3unit), (n, n * unit), (n + 1, nextfloat(n * unit)))
        @test valid(earliest, count)
        @test !valid(prevfloat(earliest), count)
    end
    @test !valid(eps(T) / 4, typemax(Int) - 1)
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
    # The smallest step for two substeps is 8.9e-308.
    instant = (; time = 6e-308, dt = 6e-308)
    function wrong_start(s)
        (; nonlinear_rtol, nonlinear_atol) = s.configuration
        initial_residual = 2 * s.last_report.solve.initial_residual
        tolerance = Float64(Q(nonlinear_atol) + Q(nonlinear_rtol) * Q(initial_residual))
        return solve(; initial_residual, tolerance)(s)
    end
    refused = [
        "relativistic kinetic report" => s -> merge(s, (; last_report = s.last_report.solve)),
        "enclosure is invalid" => report(; kinetic_before = (big(2) // 1, big(1) // 1)),
        "enclosure is invalid" => report(; kinetic_after = (big(2) // 1, big(1) // 1)),
        "enclosures disagree" => report(; kinetic_before = (big(99) // 1, big(99) // 1)),
        "counters differ" => solve(; linear_iterations = 0),
        "counters differ" => solve(; residual_evaluations = typemax(Int)),
        "coordinate-rounding error" => solve(; path_error = 1 // big(2)^60),
        "population layout" => phase(o -> pop!(o.positions)),
        "exact subcycle coordinate" => phase(o -> o.positions[1] += 1 // 8),
        "phase differs from its geometry" => edit(; orbit_phase = nothing),
        "have interval history" => edit(; unstepped...),
        "each particle half interval" =>
            s -> merge(solve(; instant...)(s), (; time = 6e-308, last_dt = 6e-308)),
        "opening clock differs" => interval(; opening_time = 1.0),
        "opening clock differs" =>
            s -> merge(
                interval(; opening_time = 2floatmin(Float64))(solve(; step = 2)(s)),
                (; step = 2),
            ),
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
    # The model that receives a file needs neither a start nor as many particles.
    st, species = small()
    advance!(st, species)
    other, few = small(; numbers = (1, 1), ready = false)
    H._restore_checkpoint_state!(other, few, H._checkpoint_state(st, species))
    @test isempty(differences(saved_state(other, few), saved_state(st, species)))
    # The old vacuum preconditioner must still pass the accepted orbit replay.
    saved = H._checkpoint_state(st, species)
    solver = :newton_forward_jv_gmres_vacuum_maxwell_right_armijo_v1
    previous = (; saved..., configuration = (; saved.configuration..., solver))
    H._restore_checkpoint_state!(other, few, previous)
    @test isempty(differences(saved_state(other, few), saved_state(st, species)))
    wrong = deepcopy(previous)
    wrong.orbit_phase.interval.opening[1] += 1 // 8
    check_rejected(
        () -> H._restore_checkpoint_state!(other, few, wrong),
        "opening charge or charge scale",
        other,
        few,
    )
    # The exact integrals over short orbits have few pieces.
    check_restart(() -> space(; speeds = (1 / 8, 1 / 8)), advance!)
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
    # Charges at the same place cancel, and any uniform field satisfies Gauss's law.
    function meet!(charge, field)
        return function (st, species)
            foreach(p -> (p.x[1] .= 1; p.weight .*= charge), species)
            st.fields.E[1] .= field
        end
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
        "implicit EM nonlinear_limit; velocity/E/B residuals=" =>
            (STEP, line(; max_newton = 0)),
        ["initial_domain", "field_range"] =>
            (STEP, changed(meet!(2.0^1000, floatmax()), line())),
        ["initial_domain", "current_range"] =>
            (STEP, changed(weigh!, line(; speeds = (64, 64)))),
        # The force, the curl of B and the curl of E exceed the largest number.
        ["initial_domain", "residual_range"] => (1e10, changed(meet!(1, 1e300), line())),
        ["initial_domain", "residual_range"] =>
            (1e10, changed((st, _) -> amplify!(st.fields.B[2], 1e300), line(; resting...))),
        ["initial_domain", "residual_range"] =>
            (1e10, changed((st, _) -> amplify!(st.fields.E[2], 1e300), line(; heavy...))),
        ["initial_domain", "orbit_segment_limit"] => (STEP, plane(; max_orbit_segments = 3)),
        ["initial_domain", "orbit_segment_limit"] => (STEP, diagonal(7)),
        ["initial_domain", "orbit_segment_limit"] => (1e30, plane()),
        ["endpoint_domain", "constraint_tolerance"] =>
            (STEP, changed(round!, line(; strict...))),
        ["endpoint_domain", "exact_final_residual"] =>
            (STEP, changed(dark!, plane(; loose...))),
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
        # Three rounded cells of 2.75/3 are shorter than 2.75.
        "0 < half-width <= n*dx on axis 1" =>
            on(line; cells = (3,), lengths = (2.75,), shape = cloud(2.75)),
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
    without_subnormals(() -> check_inputs("gradual underflow" => line))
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
        "history differs from its report" => after_step((st, _) -> st.J[1][1] += 1e-14),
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
        "roles must be independent" => after((st, _) -> st.work.rhs = st.work.action),
        "clock references" =>
            after(tuple, (st, s) -> step!(replaced(st; last_dt = st.time), s, STEP)),
        "vacuum inverse grid dimensions" =>
            after((st, _) -> pop!(st.work.maxwell.buffer); build = chain),
        "vacuum inverse field layout" =>
            after((st, _) -> pop!(st.work.maxwell.spectra[2]); build = chain),
        # The exact positions of substeps belong to a model with substeps.
        "carries subcycle state" => after((st, _) -> st.orbit_phase = first(chain()).orbit_phase),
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

@testset "Subcycle coordinates retain the exact dyadic representation" begin
    grid = YeeGrid((4,), (4.0,); boundaries = (:periodic,))
    period = big(4) // 1
    check(x, initial = true) = H._pyee_orbit_coordinate(grid, x, period, Float64, initial)
    @test check(big(1) // 2)
    @test !check(1)
    @test !check(1 // 2)
    @test !check(complex(1, 0))
    @test !check(big(1) // 3, false)
    @test !check(period)
    moved = 1 + 1 // (big(1) << 55)
    @test !check(moved)
    @test check(moved, false)
end
