# Run each independent seed on its own host. Keep the complete profiles,
# flux errors and scalar estimates before applying any acceptance limits.
import TOML
if !isdefined(@__MODULE__, :case_45_open_hall_shock_plane)
    include("run.jl")
end

function _plane_key(job, revision)
    (; cells, markers, births, steps) = job.setting
    return Dict(
        "revision" => revision,
        "julia" => string(VERSION),
        "kind" => String(job.kind),
        "name" => String(job.name),
        "seed" => job.seed,
        "cells" => collect(cells),
        "markers" => markers,
        "births" => births,
        "steps" => steps,
    )
end

_plane_file(dir, job) = joinpath(dir, "plane-$(job.seed)-$(job.name).toml")

function _plane_write(dir, job, result, revision)
    data = Dict{String,Any}(
        "input" => _plane_key(job, revision),
        "profile" => vec(result.profile),
        "jumps" => collect(result.jumps),
        "created_energy" => result.created_energy,
    )
    for name in _SHOCK_SCALARS
        data[String(name)] = getproperty(result, name)
    end
    open(_plane_file(dir, job), "w") do io
        TOML.print(io, data)
    end
end

function _plane_read(dir, job, revision)
    data = TOML.parsefile(_plane_file(dir, job))
    isequal(data["input"], _plane_key(job, revision)) || error("plane shock input mismatch")
    size2 = (_SHOCK_PROFILE_LENGTH, length(_SHOCK_WINDOW))
    profile = reshape(data["profile"], size2)
    jumps, created_energy = data["jumps"], data["created_energy"]
    scalars = (; (k => data[String(k)] for k in _SHOCK_SCALARS)...)
    length(jumps) == length(_OPEN_SHOCK_LAWS) &&
        all(isfinite, jumps) &&
        all(isfinite, profile) &&
        all(isfinite, values(scalars)) &&
        isfinite(created_energy) || error("incomplete or nonfinite plane shock observations")
    return (; profile, scalars..., jumps, created_energy)
end

function _plane_batch(args)
    revision = ENV["GITHUB_SHA"]
    task = ENV["HPIC_PLANE_TASK"]
    if task == "assemble"
        measure(plan) = [_plane_read(ENV["HPIC_PLANE_INPUT"], job, revision) for job in plan]
        case = ValidationCase(
            id = VALIDATION_CASE.id,
            default = false,
            description = VALIDATION_CASE.description,
            runner = dir -> case_45_open_hall_shock_plane(dir; measure),
        )
        return _run_single_case_main(case, args; default_artifact_dir = DEFAULT_ARTIFACT_DIR)
    end
    seed = parse(Int, task)
    seed in 1:3 || error("unknown plane shock seed")
    options = _parse_single_artifact_args(args; default_artifact_dir = DEFAULT_ARTIFACT_DIR)
    dir = mkpath(options.artifact_dir)
    plan = _open_shock_plan((; _OPEN_SHOCK_SETTINGS.hall), (; hall = seed:seed))
    results = _open_shock_runs(plan)
    for (job, result) in zip(plan, results)
        _plane_write(dir, job, result, revision)
        saved = _plane_read(dir, job, revision)
        all(k -> isequal(getproperty(result, k), saved[k]), keys(saved)) ||
            error("plane shock archive changed $(job.name) seed $seed")
    end
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(_plane_batch(ARGS))
end
