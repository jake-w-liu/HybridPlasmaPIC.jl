#!/usr/bin/env julia
# Conditional end-of-fall marker resampling. Each species is resampled in 3V
# and restored to its measured full population covariance before projection.
# This is an estimator sensitivity, not a confidence statement for a plasma.
include("io.jl")
include("response.jl")
using LinearAlgebra: Symmetric, eigen
using Statistics: quantile

function symmetric_power(c, power)
    f = eigen(Symmetric(c))
    minimum(f.values) > 0 || error("singular resampled covariance")
    return (f.vectors .* transpose(f.values .^ power)) * f.vectors'
end
function conditioning(v)
    mu, C = P.mean_cov(v, size(v, 2))
    return (; v, mu, C, root = symmetric_power(C, 0.5))
end
function resample(target, rng)
    n = size(target.v, 2)
    a = target.v[:, rand(rng, 1:n, n)]
    m, C = P.mean_cov(a, n)
    y = (target.root * symmetric_power(C, -0.5)) * (a .- m) .+ target.mu
    ym, yc = P.mean_cov(y, n)
    err = max(maximum(abs, ym - target.mu), maximum(abs, yc - target.C))
    err < 1e-11 || error("bootstrap changed moment constraint: $err")
    return y, err
end
function conditional_interval(root, branchdir, out, reps, seed)
    reps >= 2 || throw(ArgumentError("at least two replicates required"))
    meta, done = bound_stage(branchdir; mode = basename(abspath(branchdir)))
    meta["mode"] in ("history", "reset") || error("expected completed branch")
    phys = meta["physical"]
    t = phys["cutoff"] + phys["fall"]
    dir = joinpath(branchdir, "states", splitext(histname(t))[1])
    d, from_driver = driver(root, string(phys["fall"]))
    phys == from_driver["physical"] && meta["npz_sha256"] == from_driver["npz_sha256"] ||
        error("different physical driver")
    t in done["capture_times"] || error("end-of-fall particles not retained")
    expected = done["checkpoint_sha256"][basename(dir)]
    s = read_checkpoint(dir, d; expected_sha256 = expected)
    s.t == t || error("wrong raw particle time")
    newdir(out, root)
    te, ti = conditioning(view(s.e, :, 1:s.n)), conditioning(s.i)
    rng = Xoshiro(seed)
    margins = Float64[]
    maxerr = 0.0
    positive = 0
    path = joinpath(out, "replicates.csv")
    open(path, "w") do io
        println(io, "replicate,n_minima,max_acoustic_P,max_moment_error")
        for r = 1:reps
            e, ee = resample(te, rng)
            i, ei = resample(ti, rng)
            h = Dict(
                "t" => t,
                "nref" => s.p.nref,
                "ne" => s.n / s.p.nref,
                "ni" => size(s.i, 2) / s.p.nref,
                "e" => hdict(P.marginal(e, s.n, false)),
                "i" => hdict(P.marginal(i, size(i, 2), true)),
            )
            model = make_response(h, phys)
            mins = acoustic_minima(model, true)
            err = max(ee, ei)
            maxerr = max(maxerr, err)
            if isempty(mins)
                println(io, "$r,0,,$err") # No minimum is not a zero-valued margin.
            else
                x = maximum(m -> m["penrose"], mins)
                push!(margins, x)
                positive += x > 1e-5
                println(io, "$r,$(length(mins)),$x,$err")
            end
            if r % 25 == 0
                flush(io)
                println("conditional bootstrap $r/$reps")
                flush(stdout)
            end
        end
    end
    summary = Dict(
        "schema" => "tps_prepare_conditional_v2",
        "t" => t,
        "seed" => seed,
        "preparation_seed" => s.seed,
        "nref" => s.p.nref,
        "branch" => meta["mode"],
        "replicates" => reps,
        "absent" => reps - length(margins),
        "positive_over_1e_minus5" => positive,
        "max_moment_error" => maxerr,
        "quantiles_present_025_500_975" =>
            isempty(margins) ? Float64[] : quantile(margins, [0.025, 0.5, 0.975]),
        "checkpoint_sha256" => expected,
        "run_sha256" => done["run_sha256"],
        "replicates_sha256" => filehash(path),
        "source_sha256" => filehash(@__FILE__),
        "julia" => string(VERSION),
        "scope" => "Conditional fixed-time positive acoustic minimum; excludes interacting-marker correlations, smoothing bias and model uncertainty.",
    )
    puttoml(joinpath(out, "summary.toml"), summary)
    println(
        "bootstrap τ=$t: $(summary["quantiles_present_025_500_975"]) (absent=$(reps-length(margins)))",
    )
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 5 ||
        error("usage: bootstrap.jl PRIORITY3_COMPLETE BRANCH NEW_DIRECTORY REPLICATES RNG_SEED")
    conditional_interval(ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5]))
end
