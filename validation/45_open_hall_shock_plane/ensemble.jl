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
    input = data["input"]
    # Numeric equality alone accepts true for seed 1 or a float for a cell count.
    integer(x) = x isa Integer && !(x isa Bool)
    isequal(input, _plane_key(job, revision)) &&
        all(integer, input["cells"]) &&
        all(k -> integer(input[k]), ("seed", "markers", "births", "steps")) ||
        error("plane shock input mismatch")
    size2 = (_SHOCK_PROFILE_LENGTH, length(_SHOCK_WINDOW))
    samples = data["profile"]
    jumps, created_energy = data["jumps"], data["created_energy"]
    scalars = (; (k => data[String(k)] for k in _SHOCK_SCALARS)...)
    fields = ("input", "profile", "jumps", "created_energy", String.(_SHOCK_SCALARS)...)
    all(k -> k in fields, keys(data)) || error("unexpected plane shock field")
    # The producers write Float64 measurements, never flags or integer counts.
    valid(x) = x isa Float64 && isfinite(x)
    samples isa Vector &&
        length(samples) == prod(size2) &&
        all(valid, samples) &&
        jumps isa Vector &&
        length(jumps) == length(_OPEN_SHOCK_LAWS) &&
        all(valid, jumps) &&
        all(valid, values(scalars)) &&
        valid(created_energy) || error("incomplete or nonfinite plane shock observations")
    profile = reshape(samples, size2)
    # These signs hold for each sample in _shock_frame_values and hence
    # for the mean. The shear stresses and the balance errors remain signed.
    for (i, column) in pairs(_SHOCK_PROFILE_COLUMNS)
        row = view(profile, i, :)
        if column == "n_i"
            all(>(0), row) || error("nonpositive plane shock density")
        elseif column in ("Pxx", "Pyy", "Pzz", "pe")
            all(>=(0), row) || error("negative plane shock pressure $column")
        end
    end
    return (; profile, scalars..., jumps, created_energy)
end

function _plane_publish(dir, job, result, revision)
    # Each setting has its own file. Publish it as soon as it round-trips,
    # even if another setting later fails or runs out of time.
    mktempdir(dir) do staging
        _plane_write(staging, job, result, revision)
        saved = _plane_read(staging, job, revision)
        all(k -> isequal(getproperty(result, k), saved[k]), keys(saved)) ||
            error("plane shock archive changed $(job.name) seed $(job.seed)")
        Base.Filesystem.rename(_plane_file(staging, job), _plane_file(dir, job))
    end
    return nothing
end

function _plane_collect(dir, plan, revision)
    expected = sort!([basename(_plane_file(dir, job)) for job in plan])
    files = filter(readdir(dir)) do file
        startswith(file, "plane-") && endswith(file, ".toml")
    end
    files == expected || error("missing or unexpected plane shock observations")
    return [_plane_read(dir, job, revision) for job in plan]
end

function _plane_output(task)
    folder = task == "assemble" ? "ensemble" : "observations"
    return joinpath(@__DIR__, "artifacts", folder)
end

function _plane_batch(args)
    revision = ENV["GITHUB_SHA"]
    task = ENV["HPIC_PLANE_TASK"]
    default_artifact_dir = _plane_output(task)
    settings = (; _OPEN_SHOCK_SETTINGS.hall)
    if task == "assemble"
        # The single-case runner clears earlier reports. Check the whole input
        # first so a missing or malformed seed cannot remove the previous result.
        expected = _open_shock_plan(settings, (; hall = _PLANE_SHOCK_SEEDS))
        observations = _plane_collect(ENV["HPIC_PLANE_INPUT"], expected, revision)
        function measure(requested)
            isequal(requested, expected) || error("plane shock plan changed during assembly")
            return observations
        end
        case = ValidationCase(
            id = VALIDATION_CASE.id,
            default = false,
            description = VALIDATION_CASE.description,
            runner = dir -> case_45_open_hall_shock_plane(dir; measure),
        )
        return _run_single_case_main(case, args; default_artifact_dir)
    end
    seed = parse(Int, task)
    seed in _PLANE_SHOCK_SEEDS || error("unknown plane shock seed")
    options = _parse_single_artifact_args(args; default_artifact_dir)
    dir = mkpath(options.artifact_dir)
    plan = _open_shock_plan(settings, (; hall = seed:seed))
    record(job, result) = _plane_publish(dir, job, result, revision)
    _open_shock_runs(plan; record)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(_plane_batch(ARGS))
end
