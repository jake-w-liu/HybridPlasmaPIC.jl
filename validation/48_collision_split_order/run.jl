#!/usr/bin/env julia
#
# Case 48: the order in the time step of the models with Coulomb collisions.
#
# Waves that start with moving particles lose their energy to friction between two cold species.
# reference.jl gives their exact mean on the same grid. The second part compares both angle laws in
# a warm plasma, whose collision rate depends on the velocity.
using HybridPlasmaPIC, Random, Statistics

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_split_reference)
    include(joinpath(@__DIR__, "reference.jl"))
end
if !isdefined(@__MODULE__, :_relaxed_temperatures)
    include(joinpath(@__DIR__, "..", "47_collisional_relaxation", "reference.jl"))
end

# All limits were fixed before the first run. The orders come from the two smallest steps.
# `uncertainty` limits the standard error of each order.
const _SPLIT_LIMITS = (first_order = 0.35, second_order = 0.3, uncertainty = 0.1)

# The waves have a small amplitude, so that every pair is slower than the speed floor of one and
# collides at a constant rate. The mean of all runs then obeys linear equations.
const _SPLIT_SETTING = (
    cells = 4,
    rate = 0.5,
    amplitude = 1e-6,
    per_cell = 65536, # of each species
    seeds = 16,
    times = 1:8,
)

# The steps of a run are `step` times the factors in `pattern`, in turn.
const _SPLIT_RUNS = (
    one_sided = (
        two_sided = false,
        angle_law = :exact_mean,
        steps = (1 / 2, 1 / 4, 1 / 8),
        pattern = (1.0,),
        order = 1,
    ),
    two_sided = (
        two_sided = true,
        angle_law = :exact_mean,
        steps = (1.0, 1 / 2, 1 / 4),
        pattern = (1.0,),
        order = 2,
    ),
    unequal = (
        two_sided = true,
        angle_law = :exact_mean,
        steps = (1 / 2, 1 / 4),
        pattern = (4 / 3, 2 / 3),
        order = 2,
    ),
    takizuka_abe = (
        two_sided = true,
        angle_law = :takizuka_abe,
        steps = (1 / 2, 1 / 4, 1 / 8),
        pattern = (1.0,),
        order = 1,
    ),
)
# The method of Heun in the coupled model has larger errors. They would hide the first order of the
# law of Takizuka and Abe at these steps.
const _SPLIT_FAMILIES = (
    electrostatic = (; k = 0.5, runs = keys(_SPLIT_RUNS), error = 0.015),
    electromagnetic = (; k = 0.5, runs = keys(_SPLIT_RUNS), error = 0.015),
    coupled = (; k = 0.5, runs = (:one_sided, :two_sided, :unequal), error = 0.05),
    hybrid = (; k = 1.0, runs = keys(_SPLIT_RUNS), error = 0.015),
)

# One Coulomb logarithm for which the relative velocity of slow pairs decays at the `rate`.
function _split_logarithm(family, rate, u_floor)
    (; q, m, density) = _split_plasma(family)
    reduced_mass = prod(m) / sum(m)
    logarithm = 4π * rate * (reduced_mass / prod(q))^2 * u_floor^3 / density
    return [0 logarithm; logarithm 0]
end

# The particles sit in the middle of the cells. The velocities form a wave along x, or a helical
# wave across it.
function _split_particles(family, grid, k, amplitude, per_cell)
    (; q, m, density) = _split_plasma(family)
    # The waves with electrons have no total momentum. In the hybrid model only the first ions move.
    shares = family === :hybrid ? (1.0, 0.0) : (m[2] / sum(m), -m[1] / sum(m))
    return map(collect(zip(q, m, shares))) do (charge, mass, share)
        ps = ParticleSet{1,Float64}(per_cell * grid.n[1]; q = charge, m = mass)
        x = ps.x[1]
        x .= repeat(((1:grid.n[1]) .- 0.5) .* grid.dx[1]; inner = per_cell)
        ps.weight .= density * grid.dx[1] / per_cell
        if family === :electrostatic
            ps.v[1] .= amplitude * share .* cos.(k .* x)
        else
            ps.v[2] .= amplitude * share .* cos.(k .* x)
            ps.v[3] .= amplitude * share .* sin.(k .* x)
        end
        ps
    end
end

# The controller of the coupled model must take every step as it is. The tolerances are far above
# the waves, and the species have no deadline before the end.
function _split_control(dt)
    tolerance = (x = 1.0, v = 1.0, E = 1.0, B = 1.0, clock = 1e-12)
    error_control = (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = :cic_tsc_continuous_v1,
        atol = tolerance,
        rtol = map(zero, tolerance),
        h_min = dt / 1024,
        h_max = 2dt,
        max_trials = 16,
        # All but the transforms grow with the number of particles.
        max_force_evals = 10^9,
        max_deposits = 10^9,
        max_fft_calls = 100_000,
        max_report_cells = 10^9,
    )
    return (; species_dt = [1000.0, 1000.0], event_budget = 64, error_control)
end

"Return a model with collisions and its particles."
function _split_model(family, run, setting, dt, seed)
    k, (; cells, rate, amplitude, per_cell) = _SPLIT_FAMILIES[family].k, setting
    grid, shape, u_floor = FourierGrid((cells,), (2π / k,)), CIC(), 1.0
    species = _split_particles(family, grid, k, amplitude, per_cell)
    options = (;
        dt,
        rng = Xoshiro(seed),
        coulomb_log = _split_logarithm(family, rate, u_floor),
        epsilon0 = 1,
        weight_to_number = 1,
        u_floor,
        run.angle_law,
    )
    split = run.two_sided ? :coulomb_field_coulomb : :field_then_coulomb
    if family === :electrostatic
        split = run.two_sided ? :coulomb_verlet_coulomb : :field_then_coulomb
        inner = ElectrostaticPIC(grid, species; shape)
        st = CollisionalElectrostaticPIC(inner, species; options..., split)
    elseif family === :electromagnetic
        inner = EMPIC(grid, species; c = 1, shape)
        collision_velocity_policy = :integer_endpoint
        st = CollisionalEMPICStepper(inner, species; options..., split, collision_velocity_policy)
    elseif family === :coupled
        inner = EMPIC(grid, species; c = 1, shape, _split_control(dt)...)
        collision_velocity_policy = :full_time_endpoint
        st = CollisionalEMPICStepper(inner, species; options..., split, collision_velocity_policy)
    else
        inner = HybridStepper(grid, HybridModel(IsothermalElectrons(0.1)), shape, 0)
        fill!(inner.fields.B[1], 1)
        variable_intervals = run.two_sided
        run.two_sided && (split = get(setting, :hybrid_split, split))
        st = CollisionalHybridStepper(inner, species; options..., split, variable_intervals)
    end
    return init!(st, species), species
end

function _split_step!(family, st, species, h)
    family === :hybrid && return step!(st, species, h; NB = 4)
    step!(st, species, h)
    # Refinement measures the requested field step. A shorter accepted interval would
    # change it, even when the controller reaches the same final time.
    if family === :coupled && st.inner.last_sub_dt[] != h
        error("the coupled controller subdivided a wave step of $h")
    end
    return st
end

# The part of the wave cos(kx), or exp(ikx) for the helical waves, in the fields on the corners.
function _split_amplitude(family, st)
    k, dx = _SPLIT_FAMILIES[family].k, st.inner.g.dx[1]
    if family === :electrostatic
        return 2 * mean(E * cos(k * (i - 1) * dx) for (i, E) in enumerate(st.inner.E[1]))
    end
    _, Fy, Fz = family === :hybrid ? st.inner.fields.B : st.inner.E
    return mean((Fy[i] + im * Fz[i]) * cis(-k * (i - 1) * dx) for i in eachindex(Fy))
end

# The amplitudes of one run at the output times, for initial velocities of one.
function _split_history(family, run, setting, step, seed)
    intervals = step .* run.pattern
    st, species = _split_model(family, run, setting, maximum(intervals), seed)
    amplitudes, taken = ComplexF64[], 0
    for time in setting.times
        total = round(Int, time / step)
        total * step == time && total % length(intervals) == 0 ||
            throw(ArgumentError("the output times must end whole patterns of steps"))
        while taken < total
            _split_step!(family, st, species, intervals[mod1(taken + 1, length(intervals))])
            taken += 1
        end
        push!(amplitudes, _split_amplitude(family, st) / setting.amplitude)
    end
    return amplitudes
end

"""
    _split_square(amplitudes, reference)

Return an estimate of |a - reference|²/|reference|², summed over the output times, where a is the
mean over infinitely many seeds. The columns of `amplitudes` belong to independent seeds. Products
of different seeds only enter it, so the noise of the seeds adds nothing on average.
"""
function _split_square(amplitudes, reference)
    deviations, seeds = amplitudes .- reference, size(amplitudes, 2)
    products = sum(abs2, sum(deviations; dims = 2)) - sum(abs2, deviations)
    return products / (seeds * (seeds - 1)) / sum(abs2, reference)
end

"The base-two logarithm of the error, and its variance after the jackknife over the seeds."
function _split_logarithmic_error(amplitudes, reference)
    logarithm(a) = (s = _split_square(a, reference); s > 0 ? log2(s) / 2 : NaN)
    seeds = axes(amplitudes, 2)
    without = [logarithm(amplitudes[:, setdiff(seeds, seed)]) for seed in seeds]
    variance = (length(seeds) - 1) * mean(abs2, without .- mean(without))
    return logarithm(amplitudes), variance
end

# The rows of one run, and a table with the errors of all of its steps.
function _split_rows(family, name, run, histories, reference; model = family)
    errors = [_split_logarithmic_error(amplitudes, reference) for amplitudes in histories]
    ((coarse, a), (fine, b)) = errors[end-1:end]
    ratio = log2(run.steps[end-1] / run.steps[end])
    order, uncertainty = (coarse - fine) / ratio, sqrt(a + b) / ratio
    limits, label = _SPLIT_LIMITS, "$(model)_$name"
    limit = run.order == 1 ? limits.first_order : limits.second_order
    rows = Any[
        ("$(label)_order", order, run.order, "absolute", abs(order - run.order), limit),
        ("$(label)_uncertainty", uncertainty, 0.0, "absolute", uncertainty, limits.uncertainty),
    ]
    if run.order == 2
        last_error, limit = exp2(fine), _SPLIT_FAMILIES[family].error
        push!(rows, ("$(label)_error", last_error, 0.0, "relative", last_error, limit))
    end
    table = [
        (model, name, step, exp2(e), exp2(e) * log(2) * sqrt(v)) for
        (step, (e, v)) in zip(run.steps, errors)
    ]
    return rows, table
end

# Keep only the output of each seed. Log each group before starting it, since a runner that
# reaches its memory limit cannot write a final report. Peak RSS belongs to the whole process.
function _split_batch!(simulate, results, offset, label)
    seeds = (offset+1):(offset+length(results))
    println("starting $label, seeds $seeds, $(Threads.nthreads()) threads")
    flush(stdout)
    cost = @timed begin
        Threads.@threads :greedy for i in eachindex(results)
            results[i] = simulate(seeds[i])
        end
    end
    println((; label, seeds, cost.time, cost.bytes, cost.gctime, peak_rss = Sys.maxrss()))
    flush(stdout)
    return results
end

function _split_waves(families, runs, setting)
    rows, table = Any[], Any[]
    # Seeds are the indices in the full case, even in a job running just one family.
    offset = 0
    for family in keys(_SPLIT_FAMILIES), name in keys(runs)
        name in _SPLIT_FAMILIES[family].runs || continue
        k, run, (; cells, rate, times) = _SPLIT_FAMILIES[family].k, runs[name], setting
        start = offset
        offset += setting.seeds * length(run.steps)
        family in families || continue
        reference = _split_reference(family, k, 2π / k / cells, rate, times)
        histories = map(eachindex(run.steps)) do index
            step = run.steps[index]
            results = Vector{Vector{ComplexF64}}(undef, setting.seeds)
            prior = start + (index - 1) * setting.seeds
            _split_batch!(results, prior, "$family $name step=$step") do seed
                _split_history(family, run, setting, step, seed)
            end
            stack(results)
        end
        # Identify the whole comparison, including its one-sided controls. Keep
        # the reference, seeds and acceptance limits indexed by the physical family.
        direct =
            family === :hybrid && get(setting, :hybrid_split, nothing) === :coulomb_boris_coulomb
        model = direct ? :hybrid_boris : family
        new_rows, new_table = _split_rows(family, name, run, histories, reference; model)
        append!(rows, new_rows)
        append!(table, new_table)
    end
    return rows, table
end

# Hot He++ in eight times as many protons, without electrons. The electron mass switches off their
# friction in the reference of case 47.
const _LAW_SETTING = (
    temperatures = (0.3, 1.2),
    electron_temperature = 1.0,
    electron_mass = 1e-14,
    logarithm = 10.0,
    epsilon0 = sqrt(10),
    helium = 65536,
    seeds = 16,
    steps = (1.6, 0.8, 0.4, 0.2),
    time = 8.0,
)
# The error of the temperature of He++ with the exact mean, relative to that with the tangent, and
# its error at the smallest step.
const _LAW_LIMITS = (ratio = 0.8, error = 0.02)

function _law_ions(setting, rng)
    (; n, q, m) = _RELAX_IONS
    grid, numbers = FourierGrid((2,), (2.0,)), (8 * setting.helium, setting.helium)
    ions = map(collect(zip(n, q, m, numbers, setting.temperatures))) do parts
        density, charge, mass, number, temperature = parts
        ps = ParticleSet{1,Float64}(number; q = charge, m = mass)
        # Both cells hold the same number of each species.
        ps.x[1] .= 0.5 .+ (0:number-1) .% 2
        ps.weight .= density * grid.L[1] / number
        for v in ps.v
            randn!(rng, v)
            v .-= mean(v)
            v .*= sqrt(temperature / mass / mean(abs2, v))
        end
        ps
    end
    return grid, ions
end

# The temperature of He++ at the end.
function _law_temperature(setting, angle_law, dt, seed)
    rng = Xoshiro(seed)
    grid, ions = _law_ions(setting, rng)
    (; epsilon0, logarithm) = setting
    workspace = CoulombCollisionWorkspace(ions, grid)
    options = (; coulomb_log = logarithm, epsilon0, weight_to_number = 1, angle_law, rng, workspace)
    for _ = 1:round(Int, setting.time / dt)
        collide_coulomb!(ions, grid, dt; options...)
    end
    helium = ions[2]
    return helium.m / 3 * sum(v -> var(v; corrected = false), helium.v)
end

function _split_laws(setting)
    laws = (:takizuka_abe, :exact_mean)
    temperatures = Dict{Tuple{Symbol,Float64},Vector{Float64}}()
    offset = 0
    for law in laws, dt in setting.steps
        samples = Vector{Float64}(undef, setting.seeds)
        _split_batch!(samples, offset, "$law step=$dt") do seed
            _law_temperature(setting, law, dt, seed)
        end
        temperatures[(law, dt)] = samples
        offset += setting.seeds
    end
    times = 0:setting.time/2:setting.time
    reference = _relaxed_temperatures(setting, times).helium_temperature[end]
    chosen(law, dt) = temperatures[(law, dt)] ./ reference
    mean_error(law, dt) = mean(chosen(law, dt)) - 1
    noise(law, dt) = std(chosen(law, dt)) / sqrt(setting.seeds)
    rows = map(collect(setting.steps)) do dt
        old, new = abs(mean_error(:takizuka_abe, dt)), abs(mean_error(:exact_mean, dt))
        ("relaxation_ratio_$dt", new, old, "ratio", new / old, _LAW_LIMITS.ratio)
    end
    final = mean_error(:exact_mean, last(setting.steps))
    push!(rows, ("relaxation_error", final, 0.0, "relative", abs(final), _LAW_LIMITS.error))
    table = [
        (:relaxation, law, dt, mean_error(law, dt), noise(law, dt)) for law in laws for
        dt in setting.steps
    ]
    return rows, table
end

function _split_selection(part)
    isempty(part) && return (;)
    part == "relaxation" && return (; families = ())
    if part == "hybrid-boris"
        setting = (; _SPLIT_SETTING..., hybrid_split = :coulomb_boris_coulomb)
        return (; families = (:hybrid,), laws = nothing, setting)
    end
    family = Symbol(part)
    haskey(_SPLIT_FAMILIES, family) || throw(ArgumentError("unknown case 48 part $part"))
    return (; families = (family,), laws = nothing)
end

function case_48_collision_split_order(
    artifact_dir::AbstractString;
    families = keys(_SPLIT_FAMILIES),
    runs = _SPLIT_RUNS,
    setting = _SPLIT_SETTING,
    laws = _LAW_SETTING,
)
    id = "48_collision_split_order"
    all(family -> haskey(_SPLIT_FAMILIES, family), families) ||
        throw(ArgumentError("unknown family of waves"))
    mkpath(artifact_dir)
    rows, table = _split_waves(families, runs, setting)
    if laws !== nothing
        law_rows, law_table = _split_laws(laws)
        append!(rows, law_rows)
        append!(table, law_table)
    end
    isempty(rows) && throw(ArgumentError("case 48 needs at least one comparison"))
    header = ("model", "run", "step", "error", "standard_error")
    _write_csv(joinpath(artifact_dir, "$(id)_errors.csv"), header, table)
    artifact = joinpath(artifact_dir, "$id.csv")
    _write_metric_csv(artifact, rows)
    return _metric_rows_to_results(;
        id,
        category = "collision_split_order",
        reference_kind = "independent_linear_and_kinetic_solutions",
        reference = "Matrix exponential in reference.jl and the Landau equation of case 47",
        rows,
        artifact,
        notes = "The orders come from the two smallest steps of each run.",
    )
end

function _split_case(part)
    selection = _split_selection(part)
    return ValidationCase(
        id = "48_collision_split_order",
        default = false,
        description = "Order in the time step of all models with Coulomb collisions.",
        runner = directory -> case_48_collision_split_order(directory; selection...),
    )
end

VALIDATION_CASE = _split_case("")

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_case_main(
            _split_case(get(ENV, "HPIC_COLLISION_ORDER_PART", "")),
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
