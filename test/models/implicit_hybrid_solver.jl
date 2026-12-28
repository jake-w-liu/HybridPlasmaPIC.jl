# Preconditioners, failures, restarts and refused states of the implicit hybrid model.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
include("support/implicit_hybrid.jl")

# Heat conduction comes with a resistivity.
function setup(closure = CONDUCTING; options...)
    resistive = !(closure isa EvolvingCGLElectrons || closure === ADIABATIC)
    return plasma(closure; resistivity = resistive ? 1 / 16 : 0, nonlinear_rtol = 1e-4, options...)
end

scale!(arrays, factor) = foreach(a -> a .*= factor, arrays)
drop!(p) = foreach(pop!, (p.x..., p.v..., p.weight, p.id, p.tag))

# The matrix A of the linearized equations of one step from the present state, and the
# approximate inverse N of it that the solver uses. The model divides each equation by the unit of
# its unknown, and A counts the unknowns in the same units.
function linearized(st, species, h)
    H._implicit_hybrid_stage!(st, species, h)
    H._implicit_hybrid_residual!(st.work.residual, st, st.work.z)
    A = H._ImplicitHybridJacobian(st)
    ions = 3length(st.work.Ep[1])
    A.scale .= [H._implicit_pic_scale(st, i, ions) for i in eachindex(st.work.z)]
    return A, H._implicit_pic_right_preconditioner(st)
end
apply(A, s) = mul!(similar(s), A, s)

@testset "Each preconditioner inverts its part of the equations" begin
    # Small changes of a uniform plasma obey linear equations with constant coefficients. The
    # inverses are then exact for a change s of all fields, which are the last 60 unknowns, or
    # of the velocities of ions without weight, which are the 36 unknowns before them.
    function check_inverse(closure, preconditioner, rows; drift = DRIFT, subcycles = 1)
        st, species = setup(closure; wave = 0, preconditioner, drift, subcycles)
        A, N = linearized(st, species, 1 / 4)
        checked = length(st.work.z) .- rows
        s = [i in checked ? sin(i) : 0.0 for i in eachindex(st.work.z)]
        # The difference quotient has a relative error of about sqrt(eps).
        solved = apply(A, apply(N, s))
        @test near(solved[checked], s[checked], 1e-5)
        @test norm(apply(A, s) - s) > 1
        # Large numbers do not overflow on the way.
        @test near(apply(N, 2.0^1020 * s) / 2.0^1020, apply(N, s), 64eps())
        return N, s
    end
    fields, velocities, isotropic = 0:59, 60:95, conducting(1 / 8, 1 / 8)
    hall, waves = check_inverse(ADIABATIC, :hall, fields; drift = REST)
    advection, _ = check_inverse(aligned(1 / 8, 1 / 8), :hall_advection, fields)
    check_inverse(isotropic, :hall_advection_chain, fields; subcycles = 4)
    check_inverse(isotropic, :hall_advection_chain, velocities; subcycles = 4)
    chain, v = check_inverse(ADIABATIC, :boris_chain, velocities; subcycles = 4)
    # A sum of large numbers may be small. The second substep adds about 1 to -1/2 here.
    v .= [181 <= i <= 189 ? 1.0 : 190 <= i <= 198 ? -1 / 2 : 0.0 for i in eachindex(v)]
    @test near(apply(chain, floatmax() * v) / floatmax(), apply(chain, v), 8eps())
    # Without a magnetic field, each of the four substeps adds the changes of those before it.
    st, species = setup(ADIABATIC; wave = 0, preconditioner = :boris_chain, subcycles = 4)
    scale!(st.fields.B, 0)
    _, sums = linearized(st, species, 1 / 4)
    @test apply(sums, one.(v)) == [repeat(1:4; inner = 45); repeat(1:4; inner = 9); ones(60)]

    wide = [i == 55 ? floatmax() / 4 : i == 56 ? 5e-324 : 0.0 for i = 1:114]
    check_inputs(
        "field inverse vector dimensions differ" => () -> apply(hall, waves[2:end]),
        "Hall inverse vector dimensions differ" => () -> apply(hall.uniform, zeros(44)),
        "advection inverse vector dimensions differ" => () -> apply(advection.uniform, zeros(44)),
        "Boris-chain inverse vector dimensions differ" => () -> apply(chain, v[2:end]),
        "hall_preconditioner_input" => () -> apply(hall, NaN * waves),
        "hall_preconditioner_input" => () -> apply(hall, wide),
        "hall_preconditioner_input" => () -> apply(advection, NaN * waves),
        "hall_preconditioner_input" => () -> apply(advection, [i > 99 ? NaN : 0.0 for i = 1:114]),
        "boris_chain_preconditioner_input" => () -> apply(chain, NaN * v),
        # The fields of both signs and the sum over the substeps grow beyond the largest number.
        "hall_preconditioner_output" => () -> apply(hall, floatmax() * sign.(waves)),
        "boris_chain_preconditioner_range" => () -> apply(chain, floatmax() * one.(v)),
    )
end

@testset "The inverse of the magnetic rows follows the density, the flow and the field" begin
    # The wave changes all of them from cell to cell. The exact inverse for their means then leaves
    # more than a change s of the magnetic field, and the iteration at most a tenth of it.
    for (closure, preconditioner) in ((ADIABATIC, :hall), (CONDUCTING, :hall_advection))
        st, species = setup(closure; preconditioner)
        A, N = linearized(st, species, 1 / 4)
        rows = 55:99
        s = [i in rows ? sin(i) : 0.0 for i = 1:114]
        left(solved) = norm((apply(A, solved)-s)[rows]) / norm(s)
        @test left(apply(N, s)) <= 0.1 + 1e-5
        means = zeros(114)
        means[rows] = apply(N.uniform, s[rows])
        @test left(means) > 1
        # The rows of the particles stay as they are.
        @test apply(N, sin.(1:114))[1:54] == sin.(1:54)
    end
end

@testset "The inverses hold for each wave in three dimensions" begin
    # A wave b*exp(i*k*x) has the current J = i*k x b. In a plasma with the flow u and the field B,
    # half a step of dB/dt = -curl(E) with E = -u x b - B x J/n + eta*J gives the matrix A of b.
    skew(a) = [0 -a[3] a[2]; a[3] 0 -a[1]; -a[2] a[1] 0]
    lengths, h, n = (1.0, 2.0, 4.0), 1 / 4, 2
    for (preconditioner, u, η) in ((:hall, REST, 0), (:hall_advection, DRIFT, 1 / 16))
        grid, model = FourierGrid((3, 3, 3), lengths), HybridModel(ADIABATIC; η)
        ions = [ParticleSet{3,Float64}(1; q = 1, m = 1)]
        st = ImplicitHybridStepper(grid, model, CIC(), ions; preconditioner)
        (; old, midpoint, hall, advection) = st.work
        for f in (old, midpoint)
            fill!(f.n, n)
            foreach(fill!, f.B, GUIDE)
            foreach(fill!, f.ui, u)
        end
        st.work.h = h
        H._implicit_hybrid_field_inverse(st)
        inverse = preconditioner === :hall ? hall.inverse : advection.magnetic_inverse
        for (mode, N) in pairs(inverse)
            J = im * skew(2pi ./ lengths .* (0, 1, -1)[[Tuple(mode)...]])
            A = I + h / 2 * J * (η * J - skew(u) - skew(GUIDE) * J / n)
            @test near(transpose(reshape([N...], 3, 3)) * A, I(3), 1e-12)
        end
    end
end

@testset "Preconditioners stay bounded and are left out where they do nothing" begin
    uniform(closure, preconditioner; drift = REST) = setup(closure; wave = 0, drift, preconditioner)
    # In a very long step the inverse for uniform fields of a wave along x levels off at a fixed
    # strength.
    for (closure, preconditioner, drift, rows, strength) in (
        (ADIABATIC, :hall, REST, 70:84, eps()^(1 / 2)),
        (ADIABATIC, :hall_advection, (1, 0, 0), 100:114, eps()^(1 / 4)),
        (CONDUCTING, :hall_advection, REST, 100:114, eps()^(1 / 4)),
    )
        _, N = linearized(uniform(closure, preconditioner; drift)..., 1e12)
        # The pressure has no other inverse.
        magnetic = last(rows) < 100
        s = [i in rows ? cospi(2i / 5) : 0.0 for i = 1:114]
        inverted = magnetic ? apply(N.uniform, s[55:99]) : apply(N, s)
        @test norm(inverted) / norm(s) ≈ strength rtol = 1e-3
    end
    for (preconditioner, field, h) in
        ((:hall, 0, 1 / 4), (:hall, 1e-30, 1e-300), (:hall_advection, 0, 1 / 4))
        st, species = uniform(ADIABATIC, preconditioner)
        scale!(st.fields.B, field)
        @test last(linearized(st, species, h)) === I
    end
    # The wave numbers must be odd, and their squares for the heat conduction even.
    for (preconditioner, name) in ((:hall, :ik), (:hall_advection, :ik), (:hall_advection, :kfull))
        st, species = uniform(CONDUCTING, preconditioner)
        getfield(st.g, name)[1][2] *= 2
        check_inputs("hall_preconditioner_symbol" => () -> linearized(st, species, 1 / 4))
    end

    # The substeps of ions without weight are a chain that nothing else couples. GMRES needs one
    # vector for each of eight substeps, but only one in all when the chain is inverted.
    solutions = map((:identity => 8, :boris_chain => 1)) do (preconditioner, iterations)
        options = (; preconditioner, subcycles = 8, nonlinear_rtol = 1e-6)
        st, species = setup(ADIABATIC; wave = 0, options...)
        species[2].v[1] .+= 1
        step!(st, species, 1 / 4)
        @test st.last_report.solver.linear_iterations == iterations
        return stack(species[2].v)
    end
    @test near(solutions..., 1e-6)
end

@testset "A failed solve leaves the model unchanged" begin
    # Change a model and take a step h, or initialize the model once more.
    function check_failure(message, closure, h, change! = tuple; options...)
        st, species = setup(closure; options...)
        change!(st, species)
        action = h === nothing ? () -> init!(st, species) : () -> step!(st, species, h)
        check_rejected(action, message, st, species)
        @test !st.busy
    end
    faster!(species, factor) = foreach(p -> scale!(p.v, factor), species)
    parallel!(species, v) = foreach(p -> foreach((a, x) -> a .= x, p.v, (v, 0, 0)), species)
    uniform!(st, factor) = foreach((b, x) -> b .= factor * x, st.fields.B, GUIDE)
    waves!(st, factor) = scale!(st.fields.B, factor)
    # A pressure of one except in the first cell.
    spike!(st, value) = (st.fields.pe .= 1; st.fields.pe[1] = value)

    message = ["nonlinear_limit after 0 Newton iterations", "pressure residual"]
    check_failure(message, CONDUCTING, STEP; max_newton = 0)
    # Almost cold electrons would need a negative pressure.
    message = ["backtrack_limit", "pressure_positivity"]
    check_failure(message, CONDUCTING, STEP, (st, _) -> st.fields.pe .*= 1e-6)
    # The field grows during the step, but ends below its smallest admitted value.
    options = (; subcycles = 2, preconditioner = :hall, nonlinear_rtol = 1e-12)
    backwards!(st, species) = (faster!(species, -1); init!(st, species))
    message = ["endpoint_domain", "magnetic magnitude is below minimum_B"]
    check_failure(message, EvolvingCGLElectrons(1.022), STEP / 2, backwards!; options...)
    large!(st, _) = foreach(p -> p .= 5e307, gyrotropic_electron_pressures(st))
    message = ["initial_domain", "gyrotropic pressure rate must be finite"]
    check_failure(message, GYROTROPIC, STEP, (st, s) -> (large!(st, s); init!(st, s)); options...)

    # The numbers of the model may be large, but no result may exceed the largest number. All ions
    # cross the grid once in half a step. They see a finite field v x B with an infinite curl.
    cross!(st, species) = (parallel!(species, 1.25 * 2.0^523); waves!(st, 1.2 * 2.0^500))
    # Cold ions move freely, and only the slope of their flux is infinite.
    glide!(st, species) = (parallel!(species, 2.0^1023); uniform!(st, 0); st.fields.pe .= 0)
    for (phase, reason, closure, h, change!) in (
        ("initialization", "strict_density", ADIABATIC, nothing, (_, s) -> s[1].weight .*= 1e-7),
        ("initialization", "momentum_range", ADIABATIC, nothing, (_, s) -> parallel!(s, 1.7e308)),
        ("initialization", "field_range", ADIABATIC, nothing, (st, _) -> waves!(st, 1e200)),
        ("initial", "lift_range", ADIABATIC, floatmax(), (_, s) -> faster!(s, 8)),
        ("initial", "faraday_range", ADIABATIC, 2.0^-523, cross!),
        ("initial", "faraday_range", CONDUCTING, 2.0^-523, cross!),
        ("initial", "residual_range", ADIABATIC, 2.0^1021, (_, s) -> faster!(s, 0)),
        ("initial", "boris_range", ADIABATIC, 1e6, (st, _) -> st.fields.pe .*= 1e305),
        ("initial", "field_range", ADIABATIC, STEP, (st, _) -> spike!(st, 1.7e308)),
        ("initial", "ion_force_range", CONDUCTING, STEP, (st, _) -> spike!(st, 1.7e308)),
        ("initial", "pressure_rate_range", ADIABATIC, STEP, (st, _) -> st.fields.pe .= 1e308),
        ("initial", "conductive_pressure_rate", CONDUCTING, STEP, (st, _) -> st.fields.pe .= 1e210),
        ("endpoint", "continuity_range", ADIABATIC, 1e-307, glide!),
    )
        check_failure(["$(phase)_domain", reason], closure, h, change!)
    end

    # The equations see the middle of the step only, so its end is checked separately.
    for (message, change!) in (
        ["pressure_positivity", "requires positive pressure"] => w -> w.z[114] = 0,
        "pressure_positivity" => w -> w.z[114] = -1,
        ["conductive_direction", "nonzero magnetic direction"] => w -> w.z[[55, 70, 85]] .= 0,
        "exact_pressure_residual" => w -> w.exact_pressure_residual = 1,
    )
        st, species = setup()
        step!(st, species, STEP)
        change!(st.work)
        check_inputs(message => () -> H._implicit_hybrid_endpoint!(st))
    end
end

@testset "A probe outside the domain of the equations is shortened" begin
    # The field may not fall below a bound just under its smallest value. It grows there during
    # the step, but the first difference quotients would lower it by up to 1e-8.
    options = (; subcycles = 2, preconditioner = :hall, nonlinear_rtol = 1e-12)
    free, ions = setup(GYROTROPIC; options...)
    smallest = sqrt(minimum(sum(b -> b .^ 2, free.fields.B)))
    closure = EvolvingCGLElectrons(smallest * (1 - 5e-11))
    bounded, others = setup(closure; options...)
    step!(free, ions, STEP)
    step!(bounded, others, STEP)
    evaluations(st) = st.last_report.solver.residual_evaluations
    @test evaluations(free) < evaluations(bounded) <= evaluations(free) + 8
    @test near(stack(free.fields.B), stack(bounded.fields.B), 1e-10)
    strict, ions = setup(closure; max_jv_shrink = 0, options...)
    message = ["jv_domain", "magnetic magnitude is below minimum_B"]
    check_rejected(() -> step!(strict, ions, STEP), message, strict, ions)
end

# Copy a structure or a named tuple with some fields replaced, also deep inside a state.
function replaced(x; changes...)
    x isa NamedTuple && return merge(x, (; changes...))
    values = (; changes...)
    return typeof(x)(map(name -> get(values, name, getfield(x, name)), fieldnames(typeof(x)))...)
end
function edit(x, path...; changes...)
    isempty(path) && return replaced(x; changes...)
    return replaced(x; path[1] => edit(getfield(x, path[1]), path[2:end]...; changes...))
end

# The total power of 25 delivers 25*h^2/2 in the first step h and three times as much in the second.
const HEATING = (; electron_heat_power_density = POWER, electron_heat_envelope = PULSE)

@testset "Restarts continue heated electrons, and damaged files are refused" begin
    # The second step uses up the energy of the source.
    options = (; electron_heat_energy_limit = 1 / 10, subcycles = 2, preconditioner = :boris_chain)
    heated(; numbers = (15, 3)) = setup(; HEATING..., options..., numbers)
    advance!(st, species) = step!(st, species, STEP)
    solver(; changes...) = s -> edit(s, :last_report, :solver; changes...)
    pressure(; changes...) = s -> edit(s, :last_report, :pressure; changes...)
    unit = big(1) // 1
    # Move one unit of energy from the heat to the error of the solution. All sums still agree.
    function shifted(s)
        solved, p = s.last_report.solver, s.last_report.pressure
        heat, rest = s.last_report.external_heat_work + unit, p.pressure_residual_energy - unit
        before = H._exact_rational(solved.electron_free_energy_before)
        after = H._exact_rational(solved.electron_free_energy_after)
        supplied = heat + s.last_report.joule_work
        defect = H._from_exact(Float64, after - before + p.pressure_work - supplied)
        defects = (p.defects[1:4]..., rest, p.defects[6])
        s = edit(s, :last_report; external_heat_work = heat)
        s = edit(s, :last_report, :solver; free_energy_defect = defect)
        return edit(s, :last_report, :pressure; pressure_residual_energy = rest, defects)
    end
    old_identity = :newton_forward_jv_gmres_identity_armijo_v1
    old_chain = :newton_forward_jv_gmres_boris_chain_right_armijo_v1
    refused = [
        "unsupported fields" => s -> edit(s; extra = 1),
        "family, schema or phase" => s -> edit(s; schema = 1),
        "fixed configuration" => s -> edit(s, :configuration; max_newton = 1),
        "fixed configuration" => s -> edit(s, :configuration; solver_policy = old_identity),
        # The v1 chain tag does not identify the resistive force on each species.
        "fixed configuration" => s -> edit(s, :configuration; solver_policy = old_chain),
        "clock/history types differ" => s -> edit(s; time = 1),
        "phase/clock is invalid" => s -> edit(s; time = NaN),
        "history must be finite and nonnegative" => s -> edit(s; last_dt = -1.0),
        "clock/history with last_dt <= time" => s -> edit(s; last_dt = 1.0),
        "half steps are not resolved" => s -> edit(s; last_dt = 5e-324),
        "substep dt/subcycles must be at least" =>
            s -> edit(edit(s; last_dt = 8e-308), :last_report, :solver; dt = 8e-308),
        "requires zero clock/history" => s -> edit(s; step = 0),
        "must match its completed clock/history" => s -> edit(s; step = 2),
        "invalid residual metrics" => solver(; velocity_residual = 1.0),
        "invalid counters or work values" => solver(; newton_iterations = -1),
        "range status does not match" => solver(; free_energy_defect = nothing),
        "exact values must be finite" => s -> edit(s, :last_report; joule_work = -unit),
        "pressure report residual policy" => pressure(; scale = 0.5),
        "complete pressure work identities" => pressure(; energy_change = unit),
        "externally heated electron work" => solver(; free_energy_defect = 1.0),
        "evolving report/model policy" => pressure(; gamma = 1.5),
        "heated report/model policy" => s -> edit(s; last_report = s.last_report.solver),
        "fixed solver policy" => solver(; backtracks = 10^6),
        "fixed solver policy" => solver(; linear_iterations = 0),
        "fixed solver policy" => solver(; residual_evaluations = typemax(Int)),
        "heat phase is malformed" => s -> edit(s; heat_phase = nothing),
        "heat clock differs" => s -> edit(s, :heat_phase; elapsed = unit),
        "heat clock must be zero" =>
            s -> edit(s; time = 0.0, step = 0, last_dt = 0.0, last_report = nothing),
        "heating differs from the bound schedule" => shifted,
        "exceeds the exact pressure residual bound" =>
            pressure(; residual = 0.0, exact_residual = zero(unit)),
        "inactive density floor" => s -> edit(s; floor_count = 1),
        "unsupported fields" => s -> edit(s, :fields; extra = 1),
        "checkpoint n axes" => s -> edit(s, :fields; n = zeros(3, 3)),
        "finite ordinary matching Arrays" => s -> (s.fields.E[1][1] = NaN; s),
        "strict floor bound" => s -> (s.fields.n[1] = 1e-7; s),
        "checkpoint electron pressure must be" => s -> (s.fields.pe[1] = -1; s),
        "requires positive pressure" => s -> (s.fields.pe[1] = 0; s),
        "nonzero magnetic direction" => s -> (foreach(b -> b[1] = 0, s.fields.B); s),
        "endpoint thermal energy differs" => s -> (s.fields.pe[1] += 1; s),
        "ordered population count" => s -> edit(s; species = s.species[1:1]),
        "unsupported fields" =>
            s -> edit(s; species = [edit(s.species[1]; extra = 1), s.species[2]]),
        "fixed cached charges/masses" => s -> (s.species[1] = edit(s.species[1]; m = 2.0); s),
        "weights must be finite and nonnegative" => s -> (s.species[1].weight[1] = -1; s),
        "heat profile differs from the fixed source" => s -> (s.heat_power_profile[1] = 0; s),
        "storage roles must be independent" => s -> edit(s, :fields; n = s.fields.pe),
    ]
    check_restart(heated, advance!; refused)
    # A file from after the second step also continues the clock of the source.
    check_restart(heated, (st, species) -> foreach(_ -> advance!(st, species), 1:2))

    # The old particles of the model that receives a file do not matter, nor does their number.
    st, species = heated()
    other, ions = heated(; numbers = (15, 0))
    drop!(ions[1])
    ions[1].m, ions[1].weight[1] = 2, NaN
    mktempdir() do directory
        path = joinpath(directory, "state")
        save_checkpoint(path, st, species)
        load_checkpoint!(other, ions, path)
    end
    advance!(st, species)
    advance!(other, ions)
    @test isempty(differences(saved_state(other, ions), saved_state(st, species)))
end

@testset "A constant heater cannot report work for an impossible duration" begin
    run = setup(ADIABATIC; wave = 0, drift = REST, electron_heat_power_density = 1 / 8)
    foreach(_ -> step!(run..., STEP), 1:2)
    saved = H._checkpoint_state(run...)
    # The last dose of a constant heater cannot detect either change.
    # The opening of step two must be exactly its first duration.
    for offset in (big(1) // (3 * 2^60), big(1) // 2^60)
        shifted = edit(saved, :heat_phase; elapsed = saved.heat_phase.elapsed + offset)
        @test_throws "heat clock differs" H._restore_checkpoint_state!(run..., shifted)
    end
    @test isempty(differences(contents(H._checkpoint_state(run...)), contents(saved)))
end

@testset "The previous Boris-chain target preserves the heat ledger and next dose" begin
    # No resistivity, so the v1 configuration identifies the ion force.
    fresh() = setup(ADIABATIC; HEATING..., subcycles = 2, preconditioner = :boris_chain)
    st, species = fresh()
    step!(st, species, STEP)
    saved = H._checkpoint_state(st, species)
    policy = :newton_forward_jv_gmres_boris_chain_right_armijo_v1
    previous = edit(saved, :configuration; solver_policy = policy)
    other, ions = fresh()
    H._restore_checkpoint_state!(other, ions, previous)
    @test isempty(differences(saved_state(other, ions), saved_state(st, species)))
    step!(st, species, STEP)
    step!(other, ions, STEP)
    @test isempty(differences(saved_state(other, ions), saved_state(st, species)))
    identity = :newton_forward_jv_gmres_identity_armijo_v1
    for wrong in (
        edit(previous, :configuration; max_newton = 1),
        edit(previous, :configuration; solver_policy = identity),
    )
        check_rejected(
            () -> H._restore_checkpoint_state!(other, ions, wrong),
            "fixed configuration",
            other,
            ions,
        )
    end
end

# Transfer energy between the pressure rate and residual to preserve every
# signed work identity. Zero cell residuals cannot integrate to one unit.
function impossible_residual(s)
    unit = big(1) // 1
    name, rows = if hasproperty(s.last_report, :pressure)
        :pressure, (; exact_residual = zero(unit))
    else
        :gyrotropic_pressure,
        (; exact_perpendicular_residual = zero(unit), exact_parallel_residual = zero(unit))
    end
    p = getfield(s.last_report, name)
    change = p.pressure_residual_energy - unit
    return edit(
        s,
        :last_report,
        name;
        rows...,
        residual = 0.0,
        pressure_rate_work = p.pressure_rate_work + change,
        pressure_residual_energy = unit,
        defects = (p.defects[1:4]..., unit, p.defects[6] + change),
    )
end

@testset "Unheated scalar restarts check the thermal budget" begin
    refused = [
        "clock cannot follow" =>
            s -> edit(edit(s; time = 2STEP), :last_report, :solver; time = 2STEP),
        "electron work differs" =>
            s -> edit(s, :last_report, :solver; free_energy_defect = 1.0),
        "endpoint thermal energy differs" => s -> (s.fields.pe[1] += 1; s),
        "exceeds the exact pressure residual bound" => impossible_residual,
    ]
    for closure in (ADIABATIC, CONDUCTING)
        check_restart(() -> setup(closure), (st, species) -> step!(st, species, STEP); refused)
    end
end

@testset "Restarts continue gyrotropic electrons, and damaged files are refused" begin
    fresh() = setup(GYROTROPIC; subcycles = 2, preconditioner = :hall)
    solver(; changes...) = s -> edit(s, :last_report, :solver; changes...)
    pressure(; changes...) = s -> edit(s, :last_report, :gyrotropic_pressure; changes...)
    unit = big(1) // 1
    refused = [
        "gyrotropic pressure work must be finite" => pressure(; particle_work = big(1) // 0),
        "gyrotropic pressure residual policy" => pressure(; scale = 0.5),
        "exceeds the exact pressure residual bound" => impossible_residual,
        "gyrotropic reported reservoirs" => pressure(; electron_before = unit),
        "gyrotropic pressure work identities" => pressure(; energy_change = unit),
        "gyrotropic solver energy defect" => solver(; free_energy_defect = 1.0),
        "gyrotropic report/model policy" => s -> edit(s; last_report = s.last_report.solver),
        "finite and strictly positive" => s -> (s.fields.cgl_dp[1] = 0; s),
        "below minimum_B" => s -> (foreach(b -> b[1] = 0, s.fields.B); s),
        "endpoint thermal energy differs" => s -> (s.fields.pe[1] += 1; s),
        "derived endpoint fields differ" => s -> (s.fields.E[1][1] += 1; s),
        "cannot reproduce its fields" => s -> (foreach(p -> p.weight .= 0, s.species); s),
    ]
    check_restart(fresh, (st, species) -> step!(st, species, STEP); refused)
end

@testset "Invalid arguments are refused" begin
    model(closure = CONDUCTING; options...) = () -> setup(closure; ready = false, options...)
    heat(power; options...) = model(; electron_heat_power_density = power, options...)
    pulse(times, gains) = heat(1; electron_heat_envelope = (; times, gains))
    isothermal, (_, species) = IsothermalElectrons(1 / 2), setup(; ready = false)
    # Models and lists of species that skip the checks of their own constructors.
    function direct(closure = isothermal; list = species, coefficients = (0.0, 0.0, 1e-6, 0.0))
        hybrid = HybridModel(closure, coefficients...)
        return () -> ImplicitHybridStepper(FourierGrid(CELLS, LENGTHS), hybrid, CIC(), list)
    end
    supported = "requires etaH = de2 = 0 and a transport closure for eta > 0"
    check_inputs(
        "unsupported implicit hybrid right preconditioner" => model(; preconditioner = :none),
        "positive power-of-two" => model(; subcycles = 3),
        "positive power-of-two" => model(; subcycles = 0),
        "positive power-of-two" => model(; subcycles = true),
        "requires subcycles > 1" => model(; preconditioner = :boris_chain),
        "requires identity, Hall or Boris-chain" =>
            model(GYROTROPIC; preconditioner = :hall_advection),
        "requires isothermal, evolving scalar" => direct(PolytropicElectrons(1.0, 1.0, 2.0)),
        "implicit hybrid Te must be" => direct(IsothermalElectrons{Float64}(-1.0)),
        "greater than one at grid precision" => direct(EvolvingElectrons(1 + big(2.0)^-60)),
        supported => direct(; coefficients = (1.0, 0.0, 1e-6, 0.0)),
        supported => direct(; coefficients = (0.0, 1.0, 1e-6, 0.0)),
        "implicit hybrid nfloor must be" => direct(; coefficients = (0.0, 0.0, 0.0, 0.0)),
        supported => direct(; coefficients = (0.0, 0.0, 1e-6, 1.0)),
        "ordinary Vector of Vector-backed matching species" => direct(; list = Any[species...]),
        "implicit hybrid requires rtol < 1" => model(; nonlinear_rtol = 1),
        "heat power density must be finite and nonnegative" => heat(-1),
        "heat power density must survive grid conversion" => heat(big"1e-400"),
        "heat power density must use the Fourier grid" => heat(ones(3, 5)),
        "heat energy limit must be finite" => heat(1; electron_heat_energy_limit = -1),
        "requires a power density" => heat(nothing; electron_heat_energy_limit = 1),
        "requires a power density" => heat(nothing; electron_heat_envelope = PULSE),
        "electron heat envelope times must increase strictly" => pulse((1, 1), (0, 1)),
        "electron heat gains must be nonnegative" => pulse((0, 1), (0, -1)),
        "heating requires evolving pressure" => model(GYROTROPIC; electron_heat_power_density = 1),
    )
    @test first(heat(0)()).external_heat === nothing
    built = setup()
    without_subnormals() do
        check_inputs(
            "implicit hybrid requires CPU Float32/64 nearest rounding" => direct(),
            "gradual underflow" => () -> step!(built..., STEP),
        )
    end
end

@testset "Damaged models are refused" begin
    advance!(st, species) = step!(st, species, STEP)
    # Change a model or its particles and use it. A change may also return another model.
    function check_damage(message, change!, action! = advance!; closure = CONDUCTING, options...)
        st, species = setup(closure; options...)
        changed = change!(st, species)
        model = changed isa ImplicitHybridStepper ? changed : st
        @test_throws message action!(model, species)
    end
    stepped, ions = setup()
    advance!(stepped, ions)
    small = zeros(3, 3)
    scratch(st, _) = edit(st, :work; external_pressure_profile = zeros(Rational{BigInt}, CELLS))
    source(st) = st.external_heat
    # Before a step the state must be complete and consistent, and each private array must have
    # its size and its own memory.
    for (options, rows) in (
        (;) => (
            "owner identity/order" => (_, s) -> s[1] = deepcopy(s[1]),
            "cached ion charge must be" => (st, _) -> st._species_scalars[1] = (-1.0, 1.0),
            "charge/mass binding changed" => (_, s) -> s[1].m = 2,
            "population counts changed" => (_, s) -> drop!(s[1]),
            "must use one-based axes" => (_, s) -> pop!(s[1].weight),
            "weights must be finite and nonnegative" => (_, s) -> s[1].weight[1] = -1,
            "phase/clock is invalid" => (st, _) -> st.time[] = NaN,
            "history must be finite" => (st, _) -> st.last_dt[] = NaN,
            "requires zero clock/history" => (st, _) -> st.time[] = 1,
            "with last_dt <= time" => (st, s) -> (advance!(st, s); st.last_dt[] = 1),
            "completed clock/history" => (st, s) -> (advance!(st, s); st.last_report = nothing),
            "evolving report/model policy" =>
                (st, s) -> (advance!(st, s); st.last_report = st.last_report.solver),
            "inactive density floor" => (st, _) -> st.fields.E[1][1] = NaN,
            "inactive density floor" => (st, _) -> st.fields.n[1] = 1e-7,
            "inactive density floor" => (st, _) -> st.fields.floor_count[] = 1,
            "has an electron heat phase" =>
                (st, _) -> st.heat_phase = (elapsed = big(0) // 1, opening_time = 0.0),
            "owns electron heat profile scratch" => scratch,
            "binding storage differs" => (st, _) -> pop!(st._population_counts),
            "n storage differs" => (st, _) -> st.work.old = H.HybridFields{2,Float64}((3, 3)),
            "clock and field references" => (st, _) -> replaced(st; last_dt = st.time),
            "stage species count" => (st, _) -> pop!(st.work.old_species),
            "Fourier work dimensions" =>
                (st, _) -> edit(st, :g; tbuf = zeros(ComplexF64, 3, 3)),
            "Fourier metadata dimensions" => (st, _) -> pop!(st.g.kvec[1]),
            "grid work dimensions" => (st, _) -> st.work.density_scratch = small,
            "conduction scratch" => (st, _) -> edit(st, :work; conductivity = 1.0),
            "conduction scratch" => (st, _) -> edit(st, :work; conduction = nothing),
            "conduction work dimensions" =>
                (st, _) -> edit(st, :work, :conduction; odd = (small, small)),
            "GMRES workspace dimensions" => (st, _) -> pop!(st.work.solver.c),
            "GMRES vector lengths" => (st, _) -> pop!(st.work.solver.x),
            "nonlinear vector dimensions" => (st, _) -> pop!(st.work.rhs),
            "pressure-rate storage" => (st, _) -> st.work.pressure_rate = small,
            "particle work dimensions" => (st, _) -> pop!(st.work.Ep[1]),
            "roles must be independent" => (st, _) -> st.work.rhs = st.work.action,
            "alias Fourier metadata" =>
                (st, s) -> edit(st, :g; kvec = (st.g.kvec[1], s[2].v[1])),
        ),
        HEATING => (
            "heat phase is malformed" => (st, _) -> st.heat_phase = nothing,
            "schedule inventory differs" =>
                (st, _) -> edit(st, :external_heat; envelope = nothing),
            "schedule changed" => (st, _) -> source(st).envelope.gains[2] = 2,
            "profile changed" => (st, _) -> source(st).power_density[1] = 0,
            "profile storage differs" =>
                (st, _) -> edit(st, :external_heat; power_density = small),
            "schedule storage overlaps" =>
                (st, _) ->
                    edit(st, :external_heat; profile_reference = source(st).power_density),
            "alias electron heat schedule" =>
                (st, _) -> st.work.pressure_rate = source(st).power_density,
        ),
        (; electron_heat_power_density = 1) => ("disagrees with the uniform source" => scratch,),
        (; preconditioner = :hall) => (
            "Hall work dimensions" =>
                (st, _) ->
                    edit(st, :work, :hall; inverse = similar(st.work.hall.inverse, 3, 3)),
            "magnetic work disagrees" => (st, _) -> edit(st, :work; magnetic = nothing),
            "magnetic work dimensions" => (st, _) -> pop!(st.work.magnetic.input),
            "magnetic work dimensions" =>
                (st, _) -> edit(st, :work, :magnetic; flow = (small, small, small)),
            "GMRES workspace dimensions" => (st, _) -> pop!(st.work.magnetic.solver.c),
            "magnetic GMRES vector lengths" => (st, _) -> pop!(st.work.magnetic.solver.x),
            "GMRES workspace dimensions" => (st, _) -> pop!(st.work.solver.Z[1]),
        ),
        (; preconditioner = :hall_advection) => (
            "advection work dimensions" =>
                (st, _) -> edit(
                    st,
                    :work,
                    :advection;
                    magnetic_inverse = similar(st.work.advection.magnetic_inverse, 3, 3),
                ),
            "pressure inverse dimensions" =>
                (st, _) -> edit(st, :work, :advection; pressure_inverse = complex(small)),
        ),
        (; preconditioner = :boris_chain, subcycles = 2) =>
            ("Boris-chain work dimensions" => (st, _) -> pop!(st.work.chain),),
        (; closure = GYROTROPIC) => (
            "gyrotropic storage differs" => (st, _) -> edit(st, :work; gyrotropic = nothing),
            "gyrotropic work must match" =>
                (st, _) -> edit(st, :work, :gyrotropic; parallel_rate = small),
        ),
    )
        for (message, change!) in rows
            check_damage(message, change!; options...)
        end
    end
    # Both the initialization and a step check the electrons.
    electrons = (
        ("must be finite and nonnegative", CONDUCTING, st -> st.fields.pe[1] = -1),
        ("requires positive pressure", CONDUCTING, st -> st.fields.pe[1] = 0),
        ("nonzero magnetic direction", CONDUCTING, st -> foreach(b -> b[1] = 0, st.fields.B)),
        ("strictly positive", GYROTROPIC, st -> st.fields.cgl_dp[1] = 0),
    )
    for action! in (init!, advance!), (message, closure, change!) in electrons
        check_damage(message, (st, _) -> change!(st), action!; closure)
    end
    check_damage("magnetic field must be finite", (st, _) -> st.fields.B[1][1] = NaN, init!)
    check_inputs(
        "fixed ordinary ordered species Vector" => () -> step!(stepped, ions[1:1], STEP),
        "nonzero dt must survive conversion" => () -> step!(stepped, ions, big"1e-400"),
        "EvolvingCGLElectrons" => () -> gyrotropic_electron_pressures(stepped),
    )
    small_step!(st, species) = step!(st, species, 4.5e-308)
    check_damage("substep dt/subcycles must be at least", tuple, small_step!; subcycles = 2)
    before = saved_state(stepped, ions)
    step!(stepped, ions, 0)
    @test isempty(differences(saved_state(stepped, ions), before))

    # Every function needs a model that no other call uses, and most need an initialized one.
    started = (
        advance!,
        implicit_hybrid_diagnostics,
        (st, _) -> recommended_dt(st),
        (st, s) -> save_checkpoint("unused", st, s),
        (st, s) -> archive_run("unused", st, s),
    )
    others = (
        init!,
        (st, s) -> load_checkpoint!(st, s, "unused"),
        (st, s) -> load_archive!(st, s, "unused"),
    )
    for action! in started
        check_damage("initialize implicit hybrid", tuple, action!; ready = false)
    end
    for action! in (started..., others...)
        check_damage("concurrent or reentrant", (st, _) -> H._acquire_implicit_hybrid!(st), action!)
    end
end
