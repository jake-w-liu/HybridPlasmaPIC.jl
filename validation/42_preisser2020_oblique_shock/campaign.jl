# The runs, comparisons and limits that cases 42 and 46 share.
if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
include(joinpath(@__DIR__, "published.jl"))
include(joinpath(@__DIR__, "shock.jl"))

# Fixed before the first run. The densities are published at one time only, which leaves the noise
# and the motion of their oscillations in the reference.
const _OBLIQUE_LIMITS =
    (speed = 0.05, behind = 0.05, peak = 0.05, B = 0.05, protons = 0.10, helium = 0.10)

const _OBLIQUE_RUNS = (
    base = _OBLIQUE_BASE,
    steps = (; _OBLIQUE_BASE..., steps = 200),
    width = (; _OBLIQUE_BASE..., width = 32.0),
    ten_percent = (; _OBLIQUE_BASE..., fraction = 0.10),
    # Slightly more markers in the same area.
    mesh = (; _OBLIQUE_BASE..., cell = 0.25, protons = 20, helium = 5),
)

# The root mean square of the difference over the window. The field and the protons rise to a new
# mean value, and their difference is relative to that rise. The density of He++ mostly
# oscillates, and its difference is relative to its largest value.
function _oblique_difference(name, values, reference)
    mean(v) = _oblique_scalar_mean(v)
    length(values) == length(reference) == length(_OBLIQUE_WINDOW) ||
        throw(DimensionMismatch("the $name profiles must span the comparison window"))
    behind, ahead = reference[_OBLIQUE_WINDOW.<=-10], reference[_OBLIQUE_WINDOW.>=3]
    scale = name === :helium ? maximum(reference) : mean(behind) - mean(ahead)
    isfinite(scale) && scale > 0 || error("the $name reference scale must be finite and positive")
    return sqrt(mean(abs2.(values .- reference))) / scale
end

function _oblique_rows(label, run, reference)
    rows = Any[]
    for name in (:speed, :behind, :peak)
        a, b = run[name], reference[name]
        error = abs(a - b) / abs(b)
        push!(rows, ("$(label)_$name", a, b, "relative", error, _OBLIQUE_LIMITS[name]))
    end
    # Missing data must not silently remove one of the six checks.
    for name in (:B, :protons, :helium)
        haskey(reference.profiles, name) && haskey(run.profiles, name) ||
            throw(ArgumentError("missing $name profile for $label"))
        error = _oblique_difference(name, run.profiles[name], reference.profiles[name])
        limit = _OBLIQUE_LIMITS[name]
        push!(rows, ("$(label)_$(name)_profile", error, 0.0, "relative", error, limit))
    end
    return rows
end

# The means of the published field in the same time window, with the densities of the later time.
function _oblique_published_means((; history, late))
    means = _oblique_means(history)
    isfinite(late.time) && late.time > maximum(s.time for s in history) ||
        throw(ArgumentError("the published density sample must follow the field history"))
    front = _oblique_front(late)
    protons = _oblique_window(late.x, late.protons, front)
    helium = _oblique_window(late.x, late.helium, front)
    return (; means..., profiles = (; means.profiles..., protons, helium))
end
_oblique_reference(percent, directory) =
    _oblique_published_means(_preisser_shock(percent, _OBLIQUE_TIMES, directory))

"""
    _oblique_campaign(id, artifact_dir; runs, published, reference, progress, pressure_force)

Compare the runs named in `published`, each with its percentage of He++, with the published data,
and all runs that are not a base with `runs.base`.
"""
function _oblique_campaign(
    id,
    artifact_dir;
    runs,
    published,
    reference = percent -> _oblique_reference(percent, joinpath(@__DIR__, "reference_cache")),
    progress = stdout,
    pressure_force = :pressure_gradient,
)
    if pressure_force === :enthalpy_gradient
        id *= "_enthalpy"
    elseif pressure_force !== :pressure_gradient
        throw(ArgumentError("unknown oblique shock pressure force"))
    end
    println(progress, "electron pressure force = ", pressure_force)
    for (name, percent) in pairs(published)
        haskey(runs, name) || throw(ArgumentError("missing published run $name"))
        runs[name].fraction == percent / 100 ||
            throw(ArgumentError("$name must use the published He++ fraction of $percent%"))
    end
    refinements = filter(!in((:base, :ten_percent)), keys(runs))
    for name in refinements
        haskey(runs, :base) || throw(ArgumentError("$name needs a base run for self-convergence"))
        runs[name].fraction == runs.base.fraction ||
            throw(ArgumentError("$name and base must use the same He++ fraction"))
    end
    # A missing or changed file ends the case before the long runs.
    references = map(reference, published)
    results = Vector{Any}(undef, length(runs))
    Threads.@threads :greedy for k in eachindex(results)
        name = keys(runs)[k]
        history, cost = _oblique_shock_history(runs[k]; pressure_force) do time, seconds
            println(progress, "$name at the time $time after $(round(Int, seconds)) s")
            flush(progress)
        end
        results[k] = _oblique_means(history)
        (; speed, scatter, behind, peak) = results[k]
        println(progress, "$name ", (; speed, scatter, behind, peak, cost...))
        flush(progress)
    end
    means = NamedTuple{keys(runs)}(results)
    published_rows, refinement_rows = Any[], Any[]
    for name in keys(references)
        append!(published_rows, _oblique_rows("published_$name", means[name], references[name]))
    end
    for name in refinements
        append!(refinement_rows, _oblique_rows(String(name), means[name], means.base))
    end
    mkpath(artifact_dir)
    labels = map(name -> Symbol("published_", name), keys(references))
    profiles = merge(means, NamedTuple{labels}(values(references)))
    profile_rows = Any[]
    for (label, run) in pairs(profiles), (name, v) in pairs(run.profiles)
        append!(profile_rows, ((label, name, x, value) for (x, value) in zip(_OBLIQUE_WINDOW, v)))
    end
    header = ("run", "quantity", "x_from_front_di", "mean")
    _write_csv(joinpath(artifact_dir, "$(id)_profiles.csv"), header, profile_rows)
    artifact = joinpath(artifact_dir, "$(id).csv")
    _write_metric_csv(artifact, vcat(published_rows, refinement_rows))
    external = _metric_rows_to_results(;
        id,
        category = "nonlinear_shock",
        reference_kind = "published_simulation_data",
        reference = "Preisser et al. (2020), doi:10.5281/zenodo.3697360",
        rows = published_rows,
        artifact,
        notes = "Means over the times 20 to 40. The published densities belong to one later time.",
    )
    internal = _metric_rows_to_results(;
        id,
        category = "nonlinear_shock",
        reference_kind = "self_convergence",
        reference = "OpenHallHybrid base run",
        rows = refinement_rows,
        artifact,
        notes = "Both runs use the same output times from 20 to 40.",
    )
    return vcat(external, internal)
end

# Keep the comparison and the reference run in different artifact directories.
function _oblique_main(case, args, root)
    if !isempty(args) && first(args) == "--enthalpy"
        runner = dir -> case.runner(dir; pressure_force = :enthalpy_gradient)
        alternate = ValidationCase(
            id = case.id * "_enthalpy",
            default = false,
            description = case.description * " Use the specific enthalpy gradient.",
            runner = runner,
        )
        return _run_single_case_main(
            alternate,
            args[2:end];
            default_artifact_dir = joinpath(root, "enthalpy", "artifacts"),
        )
    end
    return _run_single_case_main(case, args; default_artifact_dir = joinpath(root, "artifacts"))
end
