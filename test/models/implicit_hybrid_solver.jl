# Preconditioners, failures, restarts and refused states of the implicit hybrid model.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const CELLS, LENGTHS, STEP = (5, 3), (5 / 8, 1 / 2), 1 / 16
const SPACING = LENGTHS ./ CELLS
const VOLUME = prod(SPACING)
const GUIDE, DRIFT, REST = (1 / 2, 1 / 4, 1), (1 / 2, 1 / 4, 1 / 8), (0, 0, 0)

# The same type of electrons conducts heat along and across the field, or not at all.
conducting(along, across) = FieldAlignedSpitzerConductingElectrons(
    5 / 3;
    κ_parallel = along,
    κ_perpendicular = across,
    electron_mass = 1,
    reference_temperature = 3 / 4,
)
const CONDUCTING, ADIABATIC = conducting(1 / 8, 1 / 32), conducting(0, 0)
const GYROTROPIC = EvolvingCGLElectrons()

# Fifteen ions with q = m = 1, one for each cell, and three with q = 2 and m = 3 carry a wave of
# all quantities. Without the wave the plasma is uniform, and the three ions have no weight.
# Heat conduction comes with a resistivity.
function plasma(
    closure = CONDUCTING;
    wave = 1 / 4,
    drift = DRIFT,
    numbers = (15, 3),
    ready = true,
    resistivity = closure isa EvolvingCGLElectrons || closure === ADIABATIC ? 0 : 1 / 16,
    options...,
)
    species = map((n, q, m) -> ParticleSet{2,Float64}(n; q, m), [numbers...], [1, 2], [1, 3])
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
    controls = (; nonlinear_rtol = 1e-4, max_newton = 60)
    st = ImplicitHybridStepper(grid, model, CIC(), species; controls..., options...)
    for j = 1:3, i = 1:5
        st.fields.B[1][i, j] = GUIDE[1] + wave * cospi(2j / 3) / 4
        st.fields.B[2][i, j] = GUIDE[2] + wave * sinpi(2i / 5) / 2
        st.fields.B[3][i, j] = GUIDE[3] + wave * cos(i - 2j) / 2
        st.fields.pe[i, j] = 1 / 2 + wave * sin(i + 2j) / 8
        closure isa EvolvingCGLElectrons || continue
        gyrotropic_electron_pressures(st).parallel[i, j] = 3 / 4 + wave * cos(2i - j) / 8
    end
    ready && init!(st, species)
    return st, species
end

near(a, b, limit) = all(<=(limit), abs.(a .- b))
scale!(arrays, factor) = foreach(a -> a .*= factor, arrays)

# The matrix A of the linearized equations of one step from the present state, and the
# approximate inverse N of it that the solver uses.
function linearized(st, species, h)
    H._implicit_hybrid_stage!(st, species, h)
    H._implicit_hybrid_residual!(st.work.residual, st, st.work.z)
    A = H._ImplicitHybridJacobian(st)
    A.qscale .= 1
    A.z_exact .= H._exact_rational.(st.work.z)
    return A, H._implicit_pic_right_preconditioner(st)
end
apply(A, s) = mul!(similar(s), A, s)

@testset "Each preconditioner inverts its part of the equations" begin
    # Small changes of a uniform plasma obey linear equations with constant coefficients. The
    # inverses are then exact for a change s of all fields, which are the last 60 unknowns, or
    # of the velocities of ions without weight, which are the 36 unknowns before them.
    function check_inverse(closure, preconditioner, rows; drift = DRIFT, subcycles = 1)
        st, species = plasma(closure; wave = 0, preconditioner, drift, subcycles)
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
    advection, _ = check_inverse(isotropic, :hall_advection, fields)
    check_inverse(isotropic, :hall_advection_chain, fields; subcycles = 4)
    check_inverse(isotropic, :hall_advection_chain, velocities; subcycles = 4)
    chain, v = check_inverse(ADIABATIC, :boris_chain, velocities; subcycles = 4)
    # A sum of large numbers may be small. The second substep adds about 1 to -1/2 here.
    v .= [181 <= i <= 189 ? 1.0 : 190 <= i <= 198 ? -1 / 2 : 0.0 for i in eachindex(v)]
    @test near(apply(chain, floatmax() * v) / floatmax(), apply(chain, v), 8eps())

    wide = [i == 55 ? floatmax() / 4 : i == 56 ? 5e-324 : 0.0 for i = 1:114]
    check_inputs(
        "Hall inverse vector dimensions differ" => () -> apply(hall, waves[2:end]),
        "advection inverse vector dimensions differ" => () -> apply(advection, waves[2:end]),
        "Boris-chain inverse vector dimensions differ" => () -> apply(chain, v[2:end]),
        "hall_preconditioner_input" => () -> apply(hall, NaN * waves),
        "hall_preconditioner_input" => () -> apply(hall, wide),
        "hall_preconditioner_input" => () -> apply(advection, NaN * waves),
        "hall_preconditioner_input" =>
            () -> apply(advection, [i > 99 ? NaN : 0.0 for i = 1:114]),
        "boris_chain_preconditioner_input" => () -> apply(chain, NaN * v),
        # The fields of both signs and the sum over the substeps grow beyond the largest number.
        "hall_preconditioner_output" => () -> apply(hall, floatmax() * sign.(waves)),
        "boris_chain_preconditioner_range" => () -> apply(chain, floatmax() * one.(v)),
    )
end

@testset "Preconditioners stay bounded and are left out where they do nothing" begin
    uniform(closure, preconditioner; drift = REST) =
        plasma(closure; wave = 0, drift, preconditioner)
    # In a very long step the inverse of a wave along x levels off at a fixed strength.
    for (closure, preconditioner, drift, rows, strength) in (
        (ADIABATIC, :hall, REST, 70:84, eps()^(1 / 2)),
        (ADIABATIC, :hall_advection, (1, 0, 0), 100:114, eps()^(1 / 4)),
        (CONDUCTING, :hall_advection, REST, 100:114, eps()^(1 / 4)),
    )
        _, N = linearized(uniform(closure, preconditioner; drift)..., 1e12)
        s = [i in rows ? cospi(2i / 5) : 0.0 for i = 1:114]
        @test norm(apply(N, s)) / norm(s) ≈ strength rtol = 1e-3
    end
    for (preconditioner, field, h) in
        ((:hall, 0, 1 / 4), (:hall, 1e-30, 1e-300), (:hall_advection, 0, 1 / 4))
        st, species = uniform(ADIABATIC, preconditioner)
        scale!(st.fields.B, field)
        @test last(linearized(st, species, h)) === I
    end
    # The wave numbers must be odd, and their squares for the heat conduction even.
    for (preconditioner, name) in
        ((:hall, :ik), (:hall_advection, :ik), (:hall_advection, :kfull))
        st, species = uniform(CONDUCTING, preconditioner)
        getfield(st.g, name)[1][2] *= 2
        check_inputs("hall_preconditioner_symbol" => () -> linearized(st, species, 1 / 4))
    end

    # The substeps of ions without weight are a chain that nothing else couples. GMRES needs one
    # vector for each of eight substeps, but only one in all when the chain is inverted.
    solutions = map((:identity => 8, :boris_chain => 1)) do (preconditioner, iterations)
        options = (; preconditioner, subcycles = 8, nonlinear_rtol = 1e-6)
        st, species = plasma(ADIABATIC; wave = 0, options...)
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
        st, species = plasma(closure; options...)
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
        st, species = plasma()
        step!(st, species, STEP)
        change!(st.work)
        check_inputs(message => () -> H._implicit_hybrid_endpoint!(st))
    end
end

@testset "A probe outside the domain of the equations is shortened" begin
    # The field may not fall below a bound just under its smallest value. It grows there during
    # the step, but the first difference quotients would lower it by up to 1e-8.
    options = (; subcycles = 2, preconditioner = :hall, nonlinear_rtol = 1e-12)
    free, ions = plasma(GYROTROPIC; options...)
    smallest = sqrt(minimum(sum(b -> b .^ 2, free.fields.B)))
    closure = EvolvingCGLElectrons(smallest * (1 - 5e-11))
    bounded, others = plasma(closure; options...)
    step!(free, ions, STEP)
    step!(bounded, others, STEP)
    evaluations(st) = st.last_report.solver.residual_evaluations
    @test evaluations(free) < evaluations(bounded) <= evaluations(free) + 8
    @test near(stack(free.fields.B), stack(bounded.fields.B), 1e-10)
    strict, ions = plasma(closure; max_jv_shrink = 0, options...)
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

# The gain of the heating rises from 0 to 1 in one unit of time and falls back in another. The
# power of 25 delivers 25*h^2/2 in the first step h and three times as much in the second.
const PULSE = (times = (0, 1, 2), gains = (0, 1, 0))
const POWER = [64.0 + 8i - 4j for i = 1:5, j = 1:3]
const HEATING = (; electron_heat_power_density = POWER, electron_heat_envelope = PULSE)

@testset "Restarts continue heated electrons, and damaged files are refused" begin
    # The second step uses up the energy of the source.
    options = (; electron_heat_energy_limit = 1 / 10, subcycles = 2, preconditioner = :boris_chain)
    heated(; numbers = (15, 3)) = plasma(; HEATING..., options..., numbers)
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
    refused = [
        "unsupported fields" => s -> edit(s; extra = 1),
        "family, schema or phase" => s -> edit(s; schema = 1),
        "fixed configuration" => s -> edit(s, :configuration; max_newton = 1),
        "clock/history types differ" => s -> edit(s; time = 1),
        "phase/clock is invalid" => s -> edit(s; time = NaN),
        "history must be finite and nonnegative" => s -> edit(s; last_dt = -1.0),
        "clock/history with last_dt <= time" => s -> edit(s; last_dt = 1.0),
        "half steps are not resolved" => s -> edit(s; last_dt = 5e-324),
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
        "heat phase is malformed" => s -> edit(s; heat_phase = nothing),
        "heat clock differs" => s -> edit(s, :heat_phase; elapsed = unit),
        "heat clock must be zero" =>
            s -> edit(s; time = 0.0, step = 0, last_dt = 0.0, last_report = nothing),
        "heating differs from the bound schedule" => shifted,
        "exceeds the exact pressure residual bound" =>
            pressure(; residual = 0.0, exact_residual = zero(unit)),
        "inactive density floor" => s -> edit(s; floor_count = 1),
        "unsupported fields" => s -> edit(s, :fields; extra = 1),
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

    # A file may hold other particle numbers than the model that receives it.
    st, species = heated()
    other, ions = heated(; numbers = (15, 0))
    mktempdir() do directory
        path = joinpath(directory, "state")
        save_checkpoint(path, st, species)
        load_checkpoint!(other, ions, path)
    end
    advance!(st, species)
    advance!(other, ions)
    @test isempty(differences(saved_state(other, ions), saved_state(st, species)))
    # Live arrays are not a saved state.
    live = merge(H._checkpoint_state(st, species), (; fields = H._hybrid_field_state(st.fields)))
    check_rejected(() -> H._restore_checkpoint_state!(st, species, live), "detached", st, species)
end

@testset "Restarts continue gyrotropic electrons, and damaged files are refused" begin
    fresh() = plasma(GYROTROPIC; subcycles = 2, preconditioner = :hall)
    solver(; changes...) = s -> edit(s, :last_report, :solver; changes...)
    pressure(; changes...) = s -> edit(s, :last_report, :gyrotropic_pressure; changes...)
    unit = big(1) // 1
    refused = [
        "gyrotropic pressure work must be finite" => pressure(; particle_work = big(1) // 0),
        "gyrotropic pressure residual policy" => pressure(; scale = 0.5),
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
    model(closure = CONDUCTING; options...) = () -> plasma(closure; ready = false, options...)
    heat(power; options...) = model(; electron_heat_power_density = power, options...)
    pulse(times, gains) = heat(1; electron_heat_envelope = (; times, gains))
    isothermal, (_, species) = IsothermalElectrons(1 / 2), plasma(; ready = false)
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
        "heating requires evolving pressure" =>
            model(GYROTROPIC; electron_heat_power_density = 1),
    )
    @test first(heat(0)()).external_heat === nothing
    built = plasma()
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
        st, species = plasma(closure; options...)
        changed = change!(st, species)
        model = changed isa ImplicitHybridStepper ? changed : st
        @test_throws message action!(model, species)
    end
    drop!(p) = foreach(pop!, (p.x..., p.v..., p.weight, p.id, p.tag))
    stepped, ions = plasma()
    advance!(stepped, ions)
    small, exact = zeros(3, 3), zeros(Rational{BigInt}, 3, 3)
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
            "n storage differs" =>
                (st, _) -> st.work.old = H.HybridFields{2,Float64}((3, 3)),
            "clock and field references" => (st, _) -> replaced(st; last_dt = st.time),
            "stage species count" => (st, _) -> pop!(st.work.old_species),
            "Fourier work dimensions" =>
                (st, _) -> edit(st, :g; tbuf = zeros(ComplexF64, 3, 3)),
            "Fourier metadata dimensions" => (st, _) -> pop!(st.g.kvec[1]),
            "grid work dimensions" => (st, _) -> st.work.density_scratch = small,
            "conduction scratch" => (st, _) -> edit(st, :work; conductivity = 1.0),
            "flux scratch" => (st, _) -> edit(st, :work; conduction_work = nothing),
            "flux work dimensions" => (st, _) -> edit(st, :work, :conduction_work; channel = exact),
            "GMRES workspace dimensions" => (st, _) -> pop!(st.work.solver.c),
            "GMRES vector lengths" => (st, _) -> pop!(st.work.solver.x),
            "nonlinear vector dimensions" => (st, _) -> pop!(st.work.rhs),
            "pressure-rate storage" => (st, _) -> st.work.pressure_rate = small,
            "particle work dimensions" => (st, _) -> pop!(st.work.Ep[1]),
            "roles must be independent" => (st, _) -> st.work.rhs = st.work.zero,
            "alias Fourier metadata" =>
                (st, s) -> edit(st, :g; kvec = (st.g.kvec[1], s[2].v[1])),
        ),
        HEATING => (
            "heat phase is malformed" => (st, _) -> st.heat_phase = nothing,
            "schedule inventory differs" => (st, _) -> edit(st, :external_heat; envelope = nothing),
            "schedule changed" => (st, _) -> source(st).envelope.gains[2] = 2,
            "profile changed" => (st, _) -> source(st).power_density[1] = 0,
            "profile storage differs" => (st, _) -> edit(st, :external_heat; power_density = small),
            "schedule storage overlaps" =>
                (st, _) -> edit(st, :external_heat; profile_reference = source(st).power_density),
            "alias electron heat schedule" =>
                (st, _) -> st.work.pressure_rate = source(st).power_density,
        ),
        (; electron_heat_power_density = 1) => ("disagrees with the uniform source" => scratch,),
        (; preconditioner = :hall) => (
            "Hall work dimensions" =>
                (st, _) -> edit(st, :work, :hall; inverse = similar(st.work.hall.inverse, 3, 3)),
        ),
        (; preconditioner = :hall_advection) => (
            "advection work dimensions" => (st, _) -> edit(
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
                (st, _) -> edit(st, :work, :gyrotropic; aligned = exact),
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
        check_damage("concurrent or reentrant", (st, _) -> st.busy = true, action!)
    end
end
