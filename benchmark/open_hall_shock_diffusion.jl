# julia --threads=4 --project=. benchmark/open_hall_shock_diffusion.jl
#
# Case 41, job 160382990272. Replay PerpShock and vary its resistive second difference only.
# The archived open Hall model and the normalization of every difference stay fixed. The
# alternative operators are diagnostics and never enter the acceptance checks of case 41.
using SHA
if !isdefined(@__MODULE__, :_open_shock_reference)
    include(joinpath(@__DIR__, "..", "validation", "41_open_hall_shock", "campaign.jl"))
end

# Keep the narrow interior. Close its two half cells with zero resistive flux at each face.
function _narrow_ideal_faces!(sh, B)
    HybridPlasmaPIC._shock_diffusion!(sh, B)
    sh.d2[1] = 2 * (B[2] - B[1]) / sh.s.dx^2
    sh.d2[end] = 2 * (B[end-1] - B[end]) / sh.s.dx^2
    return sh.d2
end

# The axial open Hall operator D P D. P sets the resistive electric field to zero at both
# faces. The reference push still takes the full gradient of B in compute_E!.
function _wide_ideal_faces!(sh, B)
    sbp_deriv!(sh.DBz, B, sh.s)
    sh.DBz[1] = sh.DBz[end] = 0
    return sbp_deriv!(sh.d2, sh.DBz, sh.s)
end

function _diffusion_table(name, digest, header)
    directory = joinpath(@__DIR__, "..", "validation", "41_open_hall_shock", "run_51873906351")
    contents = replace(read(joinpath(directory, "$name.tsv"), String), "\r\n" => "\n")
    bytes2hex(sha256(contents)) == digest || error("Job 160382990272 $name checksum mismatch")
    table = IOBuffer(contents)
    readline(table) == header || error("Unexpected shock $name header")
    return table
end

function _diffusion_stat(table, key...)
    row = split(readline(table), '\t')
    Tuple(row[1:end-2]) == string.(key) || error("Expected archived shock row $key")
    return (mean = parse(Float64, row[end-1]), error = parse(Float64, row[end]))
end

# The two files contain exactly the two fine ensembles, in the order of _write_shock_ensembles.
# Read names and distances as well as values so a change to the case cannot silently reindex them.
function _diffusion_archive()
    setting = _open_shock_refinements(_OPEN_SHOCK_SETTINGS.resistive).mesh
    setting == (cells = (1536, 1), markers = 200, births = 200, steps = 400) &&
        _OPEN_SHOCK == (drift = 4.0, Te = 0.5, Ti = 0.5, η = 0.5, length = 64.0) &&
        _SHOCK_PROFILE_TIMES == 12:20 || error("Case 41 settings differ from job 160382990272")
    scalars = _diffusion_table(
        "scalars",
        "42e6eeb704081ece39acbff159a9968dfe68b736d4ae1709cdfb436bb4d20f74",
        "code\tcells\tquantity\tmean\tstandard_error",
    )
    profiles = _diffusion_table(
        "profiles",
        "1fd01513b5b07e0275524fa3cfdeeb83503d1913cab4d98daddd2705e0b2bd78",
        "code\tcells\tobservable\tx_from_front_di\tmean\tstandard_error",
    )
    function ensemble(code)
        cells = setting.cells[1]
        values = map(_SHOCK_SCALARS) do name
            name => _diffusion_stat(scalars, code, cells, name)
        end
        shape = (_SHOCK_PROFILE_LENGTH, length(_SHOCK_WINDOW))
        profile = (mean = zeros(shape), error = zeros(shape))
        for (k, name) in enumerate(_SHOCK_PROFILE_COLUMNS), (i, x) in enumerate(_SHOCK_WINDOW)
            stat = _diffusion_stat(profiles, code, cells, name, x)
            profile.mean[k, i], profile.error[k, i] = stat.mean, stat.error
        end
        return (; values..., profile)
    end
    hall, original = ensemble("resistive_mesh"), ensemble("separate_model")
    eof(scalars) && eof(profiles) || error("Unexpected extra records in the shock archive")
    return (; setting, hall, original)
end

# All gaps are fractions of the original PerpShock scale, even between successive controls.
function _diffusion_gaps(a, b, original)
    scalars = map(_SHOCK_SCALARS) do name
        name => abs(a[name].mean - b[name].mean) / abs(original[name].mean)
    end
    profiles = map(keys(_SHOCK_LIMITS)) do name
        name => _shock_difference(String(name), a, b; scale_from = original)
    end
    gaps = (; scalars..., profiles...)
    all(isfinite, gaps) || error("Nonfinite shock comparison")
    return gaps
end

function _diffusion_replay(setting, diffusion!)
    advance!(sh, ps, dt; NB, injector) =
        HybridPlasmaPIC._step_shock!(diffusion!, sh, ps, dt; NB, injector)
    # The original must run through the public entry point. Each operator gets the same four
    # loading and injection streams, reduced in seed order, independently of thread scheduling.
    advance = isnothing(diffusion!) ? step_shock! : advance!
    runs = Vector{Any}(undef, 4)
    Threads.@threads :greedy for seed in eachindex(runs)
        runs[seed] = _open_shock_reference(setting, seed; advance! = advance)
    end
    return _shock_ensemble(runs)
end

function _shock_diffusion_study(directory)
    (; setting, hall, original) = _diffusion_archive()
    cells = setting.cells[1]
    ensembles = Any[("resistive_mesh", cells) => hall]
    rows = Any[]
    previous = nothing
    for (name, stencil) in (
        ("separate_model", nothing),
        ("narrow_ideal_faces", _narrow_ideal_faces!),
        ("wide_ideal_faces", _wide_ideal_faces!),
    )
        seconds = @elapsed trial = _diffusion_replay(setting, stencil)
        if isnothing(stencil) && !isequal(trial, original)
            delta = maximum(abs, trial.profile.mean .- original.profile.mean)
            error("PerpShock replay differs from job 160382990272. Largest mean difference $delta")
        end
        push!(ensembles, (name, cells) => trial)
        gaps = _diffusion_gaps(hall, trial, original)
        changes = isnothing(previous) ? nothing : _diffusion_gaps(previous, trial, original)
        for key in keys(gaps)
            push!(rows, (name, key, gaps[key], isnothing(changes) ? "" : changes[key]))
        end
        println((; name, seconds, speed = trial.speed, gaps, changes))
        flush(stdout)
        previous = trial
    end
    id = "open_hall_shock_diffusion"
    _write_shock_ensembles(directory, id, ensembles)
    return _write_csv(
        joinpath(directory, "$(id)_gaps.csv"),
        ("operator", "quantity", "gap_to_open_hall", "change_from_previous"),
        rows,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) || error("Usage: open_hall_shock_diffusion.jl")
    _shock_diffusion_study("results")
end
