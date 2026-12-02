using HybridPlasmaPIC: TPSForecast, TPSOnset
using TOML
include(joinpath(@__DIR__, "..", "onset", "load_inputs.jl"))

const PRIMARY_SEEDS = (744, 746, 747)
const E_WIDTHS = (0.25, 0.35, 0.45)
const I_WIDTHS = (nothing, 0.25, 0.35, 0.45)
const OBS_TIMES = (160.1125, 160.125, 160.135, 160.15, 160.165, 160.175)

function forecasts_input(dir, mode; nenergy = 32, npitch = 16)
    mode in ("initial", "observed") || error("unknown forecast input set")
    py = get(ENV, "PYTHON", "python3")
    bridge = joinpath(@__DIR__, "input_bridge.py")
    raw = TOML.parse(read(`$py -B $bridge $mode $dir`, String))
    meta = raw["driver"]
    beam = onset_beam(meta, nenergy)
    driver = TPSForecast.FallDriver(beam; cutoff = meta["cutoff"], rise = meta["rise"], npitch)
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
    Set(keys(snapshots)) == Set((s, t) for s in PRIMARY_SEEDS for t in times) ||
        error("incomplete observer set")
    return (; driver, meta, snapshots, hashes = raw["input_sha256"])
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
function new_output(action, inputs, out)
    src = realpath(inputs)
    dest = abspath(out)
    parent = realpath(dirname(dest))
    dest = joinpath(parent, basename(dest))
    (ispath(dest) || islink(dest)) && error("a new output directory is required: $dest")
    first(splitpath(relpath(dest, src))) == ".." ||
        error("output must lie outside the input directory")
    mktempdir(parent) do tmp
        action(tmp)
        mv(tmp, dest)
    end
end
