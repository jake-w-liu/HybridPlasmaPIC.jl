#!/usr/bin/env julia
#
# Case 42: the shocks of Preisser et al. (2020) with protons and He++, whose inflow field has 65
# degrees to the normal. The open Hall model repeats them on the published cells, and once each
# with a finer mesh, a shorter step and a wider plane. The published profiles are the reference.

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
    # Slightly more markers in the same area.
    mesh = (; _OBLIQUE_BASE..., cell = 0.25, protons = 20, helium = 5),
    steps = (; _OBLIQUE_BASE..., steps = 200),
    width = (; _OBLIQUE_BASE..., width = 32.0),
    ten_percent = (; _OBLIQUE_BASE..., fraction = 0.10),
)

# The root mean square of the difference over the window. The field and the protons rise to a new
# mean value, and their difference is relative to that rise. The density of He++ mostly
# oscillates, and its difference is relative to its largest value.
function _oblique_difference(name, values, reference)
    mean(v) = sum(v) / length(v)
    behind, ahead = reference[_OBLIQUE_WINDOW .<= -10], reference[_OBLIQUE_WINDOW .>= 3]
    scale = name === :helium ? maximum(reference) : mean(behind) - mean(ahead)
    return sqrt(mean(abs2.(values .- reference))) / scale
end

function _oblique_rows(label, run, reference)
    rows = Any[]
    for name in (:speed, :behind, :peak)
        a, b = run[name], reference[name]
        error = abs(a - b) / abs(b)
        push!(rows, ("$(label)_$name", a, b, "relative", error, _OBLIQUE_LIMITS[name]))
    end
    for name in keys(reference.profiles)
        error = _oblique_difference(name, run.profiles[name], reference.profiles[name])
        limit = _OBLIQUE_LIMITS[name]
        push!(rows, ("$(label)_$(name)_profile", error, 0.0, "relative", error, limit))
    end
    return rows
end

# The means of the published field in the same time window, with the densities of the later time.
function _oblique_reference(percent, directory)
    (; history, late) = _preisser_shock(percent, _OBLIQUE_TIMES, directory)
    means, (; protons, helium) = _oblique_means(history), _oblique_means([late]).profiles
    return (; means..., profiles = (; means.profiles..., protons, helium))
end

function case_42_preisser2020_oblique_shock(
    artifact_dir::AbstractString;
    runs = _OBLIQUE_RUNS,
    reference = percent -> _oblique_reference(percent, joinpath(@__DIR__, "reference_cache")),
)
    id = "42_preisser2020_oblique_shock"
    # A missing or changed file ends the case before the long runs.
    published = (base = reference(1), ten_percent = reference(10))
    results = Vector{Any}(undef, length(runs))
    Threads.@threads :greedy for k in eachindex(results)
        history, cost = _oblique_shock_history(runs[k])
        results[k] = _oblique_means(history)
        (; speed, scatter, behind, peak) = results[k]
        println("$(keys(runs)[k]) ", (; speed, scatter, behind, peak, cost...))
        flush(stdout)
    end
    means = NamedTuple{keys(runs)}(results)
    rows = Any[]
    for name in keys(published)
        append!(rows, _oblique_rows("published_$name", means[name], published[name]))
    end
    for name in (:mesh, :steps, :width)
        append!(rows, _oblique_rows(String(name), means[name], means.base))
    end
    mkpath(artifact_dir)
    references = (published_base = published.base, published_ten_percent = published.ten_percent)
    profile_rows = Any[]
    for (label, run) in pairs(merge(means, references)), (name, v) in pairs(run.profiles)
        append!(profile_rows, ((label, name, x, value) for (x, value) in zip(_OBLIQUE_WINDOW, v)))
    end
    header = ("run", "quantity", "x_from_front_di", "mean")
    _write_csv(joinpath(artifact_dir, "$(id)_profiles.csv"), header, profile_rows)
    artifact = joinpath(artifact_dir, "$(id).csv")
    _write_metric_csv(artifact, rows)
    return _metric_rows_to_results(;
        id,
        category = "nonlinear_shock",
        reference_kind = "published_simulation_data",
        reference = "Preisser et al. (2020), doi:10.5281/zenodo.3697360",
        rows,
        artifact,
        notes = "Means over the times 20 to 40. The published densities belong to one later time.",
    )
end

VALIDATION_CASE = ValidationCase(
    id = "42_preisser2020_oblique_shock",
    default = false,
    description = "Oblique shock with protons and He++ against published simulation data.",
    runner = case_42_preisser2020_oblique_shock,
)

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_case_main(
            VALIDATION_CASE,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
