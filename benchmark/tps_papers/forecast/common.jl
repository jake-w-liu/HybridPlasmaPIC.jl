using HybridPlasmaPIC: TPSForecast, TPSOnset
using TOML
include(joinpath(@__DIR__, "..", "onset", "load_inputs.jl"))

const PRIMARY_SEEDS = (744, 746, 747)
const E_WIDTHS = (0.25, 0.35, 0.45)
const I_WIDTHS = (nothing, 0.25, 0.35, 0.45)
const OBS_TIMES = (160.1125, 160.125, 160.135, 160.15, 160.165, 160.175)

include("fresh_inputs.jl")

function forecast_driver(meta, nenergy, npitch)
    beam = onset_beam(meta, nenergy)
    return TPSForecast.FallDriver(beam; cutoff = meta["cutoff"], rise = meta["rise"], npitch)
end

function forecasts_input(dir, mode; fresh_seed = nothing)
    mode in ("initial", "observed") || error("unknown forecast input set")
    seeds = isnothing(fresh_seed) ? PRIMARY_SEEDS : (fresh_seed,)
    raw = if isnothing(fresh_seed)
        py = get(ENV, "PYTHON", "python3")
        bridge = joinpath(@__DIR__, "input_bridge.py")
        TOML.parse(read(`$py -B $bridge $mode $dir`, String))
    else
        decode_fresh(dir, mode, fresh_seed)
    end
    meta = raw["driver"]
    driver = forecast_driver(meta, 32, 16)
    snapshots = Dict{Tuple{Int,Float64},Any}()
    for (key, ob) in raw["observations"]
        parts = split(key, "_tau_")
        length(parts) == 2 && startswith(parts[1], "s") || error("wrong observer label: $key")
        seed = parse(Int, parts[1][2:end])
        time = parse(Float64, parts[2])
        time == ob["t"] || error("wrong observer time: $key")
        haskey(snapshots, (seed, time)) && error("duplicate observer $key")
        snapshots[(seed, time)] = ob
    end
    times = mode == "initial" ? (first(OBS_TIMES),) : OBS_TIMES
    Set(keys(snapshots)) == Set((s, t) for s in seeds for t in times) ||
        error("incomplete observer set")
    return (; driver, meta, snapshots, seeds, fresh_seed, hashes = raw["input_sha256"])
end
function make_forecast(inputs, seed, t, h, alpha; steps_per_tenth = 500)
    ob = inputs.snapshots[(seed, t)]
    sp(s) = (
        counts = ob[s*"_counts"],
        edges = ob[s*"_edges"],
        count = ob["N"*s],
        mean = ob[s*"_parallel_mean"],
        variance = ob[s*"_parallel_variance"],
    )
    state = TPSOnset.frozen_state(
        t,
        ob["ne"],
        ob["ni"],
        ob["nref"],
        inputs.meta["bath_proton_mass_ratio"],
        sp("e"),
        sp("i");
        bandwidth = h,
        ion_alpha = alpha,
    )
    cov = ob["e_cov"]
    length(cov) == 3 &&
        all(v -> length(v) == 3 && all(isfinite, v), cov) &&
        all(i -> cov[i][i] > 0, 1:3) || error("invalid observer covariance")
    theta = 2 * sum(cov[i][i] for i = 1:3) / 3
    return TPSForecast.Forecast(state, inputs.driver, theta; steps_per_tenth)
end
ionlabel(a) = isnothing(a) ? "Gaussian" : "KDE_$a"
val(c, k) = isnothing(c) ? "" : getproperty(c, k)
csvrow(io, values...) = println(io, join(values, ','))
function new_output(action, inputs, out; other_inputs = ())
    dest = abspath(out)
    parent = realpath(dirname(dest))
    dest = joinpath(parent, basename(dest))
    (ispath(dest) || islink(dest)) && error("a new output directory is required: $dest")
    for src in (inputs, other_inputs...)
        first(splitpath(relpath(dest, realpath(src)))) == ".." ||
            error("output must lie outside the input directory: $src")
    end
    mktempdir(parent) do tmp
        action(tmp)
        mv(tmp, dest)
    end
end

function forecast_source(kind)
    return Dict(
        k => digest(read(joinpath(@__DIR__, k))) for k in (
            kind == "predictions" ? "generate.jl" : "observed.jl",
            "common.jl",
            "fresh_inputs.jl",
            "../onset/load_inputs.jl",
            "../../../src/verification/tps_onset.jl",
            "../../../src/verification/tps_forecast.jl",
        )
    )
end

function record_inputs(dir, data, kind, source)
    meta = Dict{String,Any}("inputs" => data.hashes)
    if kind == "predictions" || !isnothing(data.fresh_seed)
        merge!(
            meta,
            Dict(
                "julia" => string(VERSION),
                "arch" => string(Sys.ARCH),
                "threads" => Threads.nthreads(),
            ),
        )
    end
    if !isnothing(data.fresh_seed)
        meta["schema"] = "tps_fresh_forecast_v1"
        meta["kind"] = kind
        meta["seed"] = data.fresh_seed
        meta["outputs_sha256"] = Dict(k => digest(read(joinpath(dir, k))) for k in readdir(dir))
        source == forecast_source(kind) || error("numerical source changed during $kind")
        meta["source_sha256"] = source
    end
    open(io -> TOML.print(io, meta; sorted = true), joinpath(dir, "inputs.toml"), "w")
end

function forecast_cli(action, script, args)
    if length(args) == 2
        action(args...)
    elseif length(args) == 4 && args[1] == "--fresh"
        action(args[3], args[4]; fresh_seed = parse(Int, args[2]))
    else
        error("usage: $script [--fresh SEED] INPUTS NEW_OUTPUT_DIR")
    end
end
