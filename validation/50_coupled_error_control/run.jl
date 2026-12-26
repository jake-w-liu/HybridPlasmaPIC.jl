#!/usr/bin/env julia
#
# Case 50: the accuracy of the electromagnetic models that choose their intervals by an error
# estimate.
#
# Small plasmas whose particles cross many cells follow the same equations as in reference.jl,
# which solves them with continuous time. The difference is the error of the time steps.
using HybridPlasmaPIC, Random, Statistics

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_continuous_motion)
    include(joinpath(@__DIR__, "reference.jl"))
end

# All limits were fixed before the first run.
const _COUPLED_LIMITS = (
    order = 0.25, # of the exponent of the error, for the steps and for the tolerances
    reference = 0.05, # change of the reference with twice the steps, by the smallest error
    accepted = 1.0, # true error of an accepted interval in units of the tolerance
    smooth_low = 0.01, # effectivity for the methods of Euler and Heun without a crossing
    smooth_high = 0.05,
    estimate = 0.5, # how far the estimate may fall below the true error of the method of Euler
)

const _COUPLED_SETTING = (
    duration = 1 / 2,
    steps = 2.0 .^ (-4:-1:-8),
    tolerances = 2.0 .^ (-6:-2:-14),
    observed = 2.0^-12, # the tolerance of the run whose intervals are examined one by one
    reference_steps = 2^11,
)

const _LINE, _PLANE = (n = (8,), L = (1.0,)), (n = (8, 6), L = (1.0, 0.75))
# Both short axes retain nonzero wave numbers. Each also wraps two of
# the four cubic weights onto one node.
const _BOX_PCS = (n = (4, 3, 3), L = (1.0, 0.75, 0.75), shape = PCS(), relativistic = true)
const _COUPLED_CASES = (
    line_cic = (; _LINE..., shape = CIC(), relativistic = false),
    line_tsc = (; _LINE..., shape = TSC(), relativistic = false),
    line_pcs = (; _LINE..., shape = PCS(), relativistic = false),
    plane_cic = (; _PLANE..., shape = CIC(), relativistic = true),
    plane_tsc = (; _PLANE..., shape = TSC(), relativistic = true),
    plane_pcs = (; _PLANE..., shape = PCS(), relativistic = true),
    line_ngp = (; _LINE..., shape = NGP(), relativistic = false),
)

# Keep the original seven cases and their default selection. Additional runs
# change one policy at a time and carry distinct metric names.
const _COUPLED_ICN = (;
    (
        Symbol(:icn_, name) => (; case..., pair = :projected_euler_heun_icn_v1) for
        (name, case) in pairs(_COUPLED_CASES) if !(case.shape isa NGP)
    )...
)
const _COUPLED_PROFILES = (;
    _COUPLED_CASES...,
    _COUPLED_ICN...,
    event_line_ngp = (; _COUPLED_CASES.line_ngp..., event_growth = :recover_horizon_v1),
    box_pcs = _BOX_PCS,
    icn_box_pcs = (; _BOX_PCS..., pair = :projected_euler_heun_icn_v1),
)

_spline(::CIC) = r -> max(0, 1 - r)
_spline(::TSC) = r -> r <= 1 / 2 ? 3 / 4 - r^2 : max(0, 3 / 2 - r)^2 / 2
_spline(::PCS) = r -> r <= 1 ? 2 / 3 - r^2 + r^3 / 2 : max(0, 2 - r)^3 / 6
_spline(::NGP) = nothing

_domain(::Union{CIC,TSC}) = :cic_tsc_continuous_v1
_domain(::PCS) = :pcs_continuous_v1
_domain(::NGP) = :ngp_planar_one_sided_v1

# Fast electrons and slow ions with the density one, at irregular places.
function _coupled_species((; n, L))
    D, rng = length(n), Xoshiro(1)
    count = D == 1 ? 8 : 16
    return map([(-2, 1, 0.4), (2, 4, 0.05)]) do (q, m, speed)
        ps = ParticleSet{D,Float64}(count; q, m)
        foreach((x, length) -> x .= length .* rand(rng, count), ps.x, L)
        # Both directions along the first axis, with different speeds.
        ps.v[1] .= speed .* (-1) .^ (1:count) .* (0.8 .+ 0.4 .* rand(rng, count))
        foreach(v -> v .= speed .* (rand(rng, count) .- 0.5), ps.v[2:(D == 1 ? 2 : 3)])
        fill!(ps.weight, prod(L) / count)
        ps.id .= (q < 0 ? 0 : count) .+ (1:count)
        ps
    end
end

_coupled_fields(st) = st isa PlanarNGPEMPICStepper ? st.inner : st

function _coupled_model(case, duration; tolerance = 1.0, h_min = 2.0^-30, h_max = 1 / 4)
    (; n, L, shape, relativistic) = case
    control = (
        pair = get(case, :pair, :projected_euler_heun_v1),
        metric = :component_max_v1,
        domain = _domain(shape),
        atol = (x = tolerance, v = tolerance, E = tolerance, B = tolerance, clock = 1e-12),
        rtol = (x = 0.0, v = 0.0, E = 0.0, B = 0.0, clock = 0.0),
        h_min,
        h_max,
        max_trials = 10^9,
        max_force_evals = 10^9,
        max_deposits = 10^9,
        max_fft_calls = 10^9,
        max_report_cells = 10^9,
    )
    if haskey(case, :event_growth)
        control = merge(control, (event_growth = case.event_growth,))
    end
    options =
        (c = 1, species_dt = [duration, duration], event_budget = 10^6, error_control = control)
    species, grid = _coupled_species(case), FourierGrid(n, L)
    if shape isa NGP
        events = (max_evaluations = 10^9, max_crossings = 10^6)
        st = PlanarNGPEMPICStepper(grid, species; options..., events...)
    else
        model = length(n) == 1 ? EMPIC1D : EMPIC
        st = model(grid, species; shape, relativistic, options...)
    end
    fields = _coupled_fields(st)
    phase(d) = [2π * (I[d] - 1) / n[d] for I in CartesianIndices(n)]
    if length(n) == 1
        fields.Ey .= sin.(phase(1)) ./ 5
        fields.Bz .= 1 / 2 .+ cos.(phase(1)) ./ 5
    else
        length(n) == 3 && (fields.E[1] .= sin.(phase(3)) ./ 5)
        fields.E[2] .= sin.(phase(1)) ./ 5
        fields.E[3] .= cos.(phase(2)) ./ 5
        fields.B[2] .= cos.(phase(1)) ./ 5
        fields.B[3] .= 1 / 2 .+ sin.(phase(1)) ./ 5
    end
    init_empic!(st, species)
    return st, species
end

# The positions, the velocities, E and B as matrices with three components of the vectors.
function _coupled_state(species, fields)
    rows(f) = reduce(vcat, [Float64.(stack(f(ps))) for ps in species])
    E, B = if hasproperty(fields, :Ex)
        none = zero(fields.Ex)
        [fields.Ex fields.Ey none], [none none fields.Bz]
    else
        stack(vec, fields.E), stack(vec, fields.B)
    end
    return rows(ps -> ps.x), rows(ps -> ps.v), Float64.(E), Float64.(B)
end

# The differences of two states, with the shortest way between two positions in the box.
function _state_difference(a, b, L)
    x = a[1] .- b[1]
    x .-= collect(L)' .* round.(x ./ collect(L)')
    return (x, a[2] .- b[2], a[3] .- b[3], a[4] .- b[4])
end
_root_mean_square(difference) = sqrt(sum(part -> mean(abs2, part), difference))
_largest(difference) = maximum(part -> maximum(abs, part), difference)

# The exponent p of errors that are proportional to size^p.
function _exponent(sizes, errors)
    x, y = log2.(sizes), log2.(errors)
    return sum((x .- mean(x)) .* (y .- mean(y))) / sum(abs2, x .- mean(x))
end

_limit_row(name, measured, expected, limit) =
    (name, measured, expected, "absolute", abs(measured - expected), limit)

# The error at the end for each step and each tolerance.
function _sweep_rows(name, setting)
    (; duration, steps, tolerances, reference_steps) = setting
    case, limits = _COUPLED_PROFILES[name], _COUPLED_LIMITS
    st, species = _coupled_model(case, duration)
    (; n, L, relativistic) = case
    plasma = _periodic_plasma(species, n, L, _spline(case.shape); relativistic)
    start = _coupled_state(species, _coupled_fields(st))
    coarse, fine = map((1, 2)) do factor
        _continuous_motion(plasma, start, duration, factor * reference_steps)
    end
    function final_error(; options...)
        model, particles = _coupled_model(case, duration; options...)
        step_empic!(model, particles, duration)
        final = _coupled_state(particles, _coupled_fields(model))
        return _root_mean_square(_state_difference(final, fine, L))
    end
    by_step = [final_error(; h_max = h) for h in steps]
    by_tolerance = [final_error(; tolerance) for tolerance in tolerances]
    change = _root_mean_square(_state_difference(coarse, fine, L))
    smallest = min(minimum(by_step), minimum(by_tolerance))
    rows = [
        _limit_row("$(name)_reference", change / smallest, 0.0, limits.reference),
        _limit_row("$(name)_step_order", _exponent(steps, by_step), 2, limits.order),
        _limit_row("$(name)_tolerance_order", _exponent(tolerances, by_tolerance), 1, limits.order),
    ]
    sweeps = [
        [(name, "step", h, error) for (h, error) in zip(steps, by_step)]
        [(name, "tolerance", tol, error) for (tol, error) in zip(tolerances, by_tolerance)]
    ]
    return (; rows, sweeps, intervals = [])
end

# Where a particle has another cell of its spline than at the start.
function _cells(case, x)
    shift = case.shape isa TSC ? 1 / 2 : 0.0
    return mod.(floor.(Int, x ./ (collect(case.L) ./ case.n)' .+ shift), collect(case.n)')
end

# The accepted intervals of one run, each compared with the continuous motion from its own start.
function _interval_rows(name, setting)
    (; duration, observed) = setting
    case, limits = _COUPLED_PROFILES[name], _COUPLED_LIMITS
    st, species = _coupled_model(case, duration; tolerance = observed)
    (; n, L, relativistic) = case
    plasma = _periodic_plasma(species, n, L, _spline(case.shape); relativistic)
    step_empic!(st, species, duration)
    report = electromagnetic_diagnostics(st, species).last_error_control_report
    audit = empic_error_effectivity(st, species; interval = :, refinements = 3)
    length(audit.observations) == length(report.intervals) ||
        error("missing effectivity observation")
    state(record) = _coupled_state(record.species, record.fields)
    intervals = map(enumerate(report.intervals)) do (i, interval)
        start, euler, heun = state(interval.origin), state(interval.low), state(interval.high)
        exact = _continuous_motion(plasma, start, interval.dt, 32)
        miss(branch) = _largest(_state_difference(branch, exact, L)) / observed
        # A particle can also cross with one of the methods only.
        opening, closing = _cells(case, start[1]), _cells(case, heun[1])
        crossed = count(opening .!= closing) + count(closing .!= _cells(case, euler[1]))
        norm = Float64(maximum(interval.norms[role] for role in (:x, :v, :E, :B)))
        tool = audit.observations[i]
        tool.interval == i || error("effectivity observation out of order")
        found = Float64.((tool.effectivity.low, tool.effectivity.high))
        (name, i, interval.dt, crossed, norm, miss(euler), miss(heun), found...)
    end
    column(k) = [row[k] for row in intervals]
    crossings, estimate, low, high, tool_low, tool_high = map(column, 4:9)
    smooth = crossings .== 0
    worst(found, truth) =
        maximum(abs.(found .* truth ./ estimate .- 1)[smooth]; init = any(smooth) ? 0.0 : Inf)
    shortfall = max(0.0, 1 - minimum(estimate ./ low))
    rows = [
        _limit_row("$(name)_accepted_error", maximum(high), 0.0, limits.accepted),
        _limit_row("$(name)_effectivity_euler", worst(tool_low, low), 0.0, limits.smooth_low),
        _limit_row("$(name)_effectivity_heun", worst(tool_high, high), 0.0, limits.smooth_high),
        _limit_row("$(name)_estimate", shortfall, 0.0, limits.estimate),
    ]
    return (; rows, sweeps = [], intervals)
end

# Inspect the published arrays independently of the writer, including signed zeros.
function _state_bits(st, species)
    fields = _coupled_fields(st)
    buffer = IOBuffer()
    write(buffer, fields.step[], fields.time[], fields.last_dt[], fields.last_sub_dt[])
    for ps in species
        write(buffer, ps.q, ps.m, nparticles(ps), ps.id, ps.tag, ps.weight)
    end
    for values in _coupled_state(species, fields)
        write(buffer, size(values)...)
        write(buffer, values)
    end
    currents = hasproperty(fields, :Jx) ? (fields.Jx, fields.Jy) : fields.J
    for values in (currents..., fields.rho_n, fields.rho_np1)
        write(buffer, size(values)...)
        write(buffer, values)
    end
    return take!(buffer)
end

# The raw checkpoint also covers the exact clocks, controller proposals, owners,
# work and replay witnesses. Both processes use the same Julia and package builds.
function _record_continuation(path, st, species)
    write(path * ".arrays", _state_bits(st, species))
    save_checkpoint(path * ".state", st, species)
    return path
end

# Compare the values on the wire, independently of how Serialization numbers
# shared objects in each process. In particular, test all floating-point bits,
# even inside nested acceptance, rejection and event histories.
Base.@nospecializeinfer function _coupled_difference(@nospecialize(a), @nospecialize(b))
    a === b && return nothing
    typeof(a) === typeof(b) || return "type"
    if a isa AbstractArray
        axes(a) == axes(b) || return "axes"
        for i in eachindex(a, b)
            isassigned(a, i) == isassigned(b, i) || return "[$i] assignment"
            isassigned(a, i) || continue
            change = _coupled_difference(a[i], b[i])
            change === nothing || return "[$i]$change"
        end
    elseif isbitstype(typeof(a)) || a isa Union{Symbol,Type}
        # Nonidentical values of the same bit type already differ.
        return " value"
    elseif a isa Union{Number,AbstractString}
        return isequal(a, b) ? nothing : " value"
    else
        for i = 1:nfields(a)
            name = fieldname(typeof(a), i)
            isdefined(a, i) == isdefined(b, i) || return ".$name definition"
            isdefined(a, i) || continue
            change = _coupled_difference(getfield(a, i), getfield(b, i))
            change === nothing || return ".$name$change"
        end
    end
    return nothing
end

function _continuation_matches(name, kind, actual, wanted)
    arrays = read(actual * ".arrays") == read(wanted * ".arrays")
    a, b = read(actual * ".state"), read(wanted * ".state")
    change = _coupled_difference(deserialize(IOBuffer(a)), deserialize(IOBuffer(b)))
    println((; name, kind, arrays, identical_encoding = a == b, first_difference = change))
    return arrays && change === nothing
end

# Each restore writes a separate file. A missing continuation fails the read in the parent.
function _continue_saved(name, directory, duration)
    for kind in ("raw", "archive")
        st, species = _coupled_model(_COUPLED_PROFILES[name], duration)
        path = joinpath(directory, kind)
        kind == "raw" ? load_checkpoint!(st, species, path) : load_archive!(st, species, path)
        step_empic!(st, species, duration)
        _record_continuation(path * ".continued", st, species)
    end
end

# Runs that continue from a file in a new process must have the same bits as those that go on.
function _process_rows(names, (; duration))
    mktempdir() do directory
        expected = map(names) do name
            st, species = _coupled_model(_COUPLED_PROFILES[name], duration)
            step_empic!(st, species, duration)
            folder = mkpath(joinpath(directory, string(name)))
            save_checkpoint(joinpath(folder, "raw"), st, species)
            archive_run(joinpath(folder, "archive"), st, species; rng_seed = 1)
            step_empic!(st, species, duration)
            _record_continuation(joinpath(folder, "expected"), st, species)
        end
        script = """
            include($(repr(@__FILE__)))
            for name in $(repr(names))
                folder = joinpath($(repr(directory)), string(name))
                _continue_saved(name, folder, $(repr(duration)))
            end
            """
        project = Base.active_project()
        command = `$(Base.julia_cmd()) --startup-file=no --project=$project -e $script`
        run(command)
        rows = map(names, expected) do name, wanted
            failures = count(("raw", "archive")) do kind
                actual = joinpath(directory, string(name), kind * ".continued")
                !_continuation_matches(name, kind, actual, wanted)
            end
            _limit_row("$(name)_new_process", failures, 0, 0.0)
        end
        (; rows = collect(rows), sweeps = [], intervals = [])
    end
end

function case_50_coupled_error_control(
    artifact_dir::AbstractString;
    setting = _COUPLED_SETTING,
    names = keys(_COUPLED_CASES),
)
    id = "50_coupled_error_control"
    !isempty(names) && allunique(names) || throw(ArgumentError("invalid coupled case selection"))
    mkpath(artifact_dir)
    # The model with charges at the nearest node has no tool for the effectivity.
    continuous = filter(name -> !(_COUPLED_PROFILES[name].shape isa NGP), names)
    parts = [
        [() -> _sweep_rows(name, setting) for name in names]
        [() -> _interval_rows(name, setting) for name in continuous]
        [() -> _process_rows(names, setting)]
    ]
    results = Vector{Any}(undef, length(parts))
    Threads.@threads :greedy for k in eachindex(results)
        started = time()
        results[k] = parts[k]()
        println("part $k took $(round(time() - started; digits = 1)) s, peak bytes ", Sys.maxrss())
        flush(stdout)
    end
    collected(role) = reduce(vcat, [result[role] for result in results])
    rows = collected(:rows)
    artifact = joinpath(artifact_dir, "$id.csv")
    _write_metric_csv(artifact, rows)
    header = ("case", "varied", "value", "error")
    _write_csv(joinpath(artifact_dir, "$(id)_sweeps.csv"), header, collected(:sweeps))
    truths = ("true_euler", "true_heun", "tool_effectivity_euler", "tool_effectivity_heun")
    header = ("case", "interval", "dt", "crossings", "estimate", truths...)
    _write_csv(joinpath(artifact_dir, "$(id)_intervals.csv"), header, collected(:intervals))
    return _metric_rows_to_results(;
        id,
        category = "coupled_error_control",
        reference_kind = "independent_time_integration",
        reference = "Equations of motion with continuous time, solved with dense transforms",
        rows,
        artifact,
        notes = "Errors of single intervals are in units of the tolerance.",
    )
end

function _coupled_names(part)
    isempty(part) && return keys(_COUPLED_CASES)
    name = Symbol(part)
    haskey(_COUPLED_PROFILES, name) || throw(ArgumentError("unknown case 50 part $part"))
    return (name,)
end

function _coupled_case(part)
    names = _coupled_names(part)
    return ValidationCase(
        id = "50_coupled_error_control",
        default = false,
        description = "Order, tolerance and error estimate of the coupled electromagnetic steps.",
        runner = directory -> case_50_coupled_error_control(directory; names),
    )
end

VALIDATION_CASE = _coupled_case("")

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_case_main(
            _coupled_case(get(ENV, "HPIC_COUPLED_PART", "")),
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
