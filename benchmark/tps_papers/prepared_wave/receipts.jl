using SHA, TOML
wsum(bytes) = bytes2hex(sha256(bytes))
wfile(p) = bytes2hex(open(sha256, p))
function wdoc(path, digest)
    b = read(path)
    wsum(b) == digest || error("SHA-256 mismatch: $path")
    return TOML.parse(String(b))
end
function wsave(p, d)
    open(p, "w") do io
        TOML.print(io, d; sorted = true)
    end
    return wfile(p)
end
const WTIME = 160.1125
const WOBS = "tau_0160.112500.toml"
const WBRANCH = ("history", "reset")
function stage_seed(bound, branch, complete_sha)
    branch in WBRANCH || error("wrong prepared mode")
    dir = joinpath(bound, "seed744", branch)
    c = wdoc(joinpath(dir, "complete.toml"), complete_sha)
    c["schema"] == "tps_prepare_complete_v2" || error("v2 run-bound stage required")
    r = wdoc(joinpath(dir, "run.toml"), c["run_sha256"])
    (r["schema"], r["seed"], r["mode"], r["nref"], r["start"], r["dt_max"]) ==
    ("tps_prepare_run_v1", 744, branch, 200000, 160.0, 0.0025) ||
        error("wrong prepared branch identity")
    WTIME in c["observation_times"] &&
        r["physical"]["fall"] == 0.15 &&
        r["physical"]["cutoff"] == 160.0 || error("wrong seed observation schedule")
    r["prepared_from"]["checkpoint_sha256"] == c["checkpoint_sha256"]["tau_0160.000000"] ||
        error("wrong cutoff")
    sig = c["histogram_sha256"][WOBS]
    h = wdoc(joinpath(dir, "histograms", WOBS), sig)
    (h["schema"], h["t"], h["nref"]) == ("tps_prepare_observer_v1", WTIME, 200000) ||
        error("wrong observed time or count")
    hist = Dict{String,Any}(k => h[k] for k in ("t", "nref", "ne", "ni"))
    for s in ("e", "i")
        m = h[s]
        hist["N"*s] = m["count"]
        for (k, l) in (
            ("counts", "counts"),
            ("edges", "edges"),
            ("cov", "covariance"),
            ("parallel_mean", "mean"),
            ("parallel_variance", "variance"),
        )
            hist[s*"_"*k] = m[l]
        end
        m["count"] == sum(m["counts"]) &&
            m["count"] / h["nref"] == h["n"*s] &&
            m["mean3"][3] == m["mean"] &&
            m["covariance"][3][3] == m["variance"] || error("inconsistent measured marginal")
    end
    abs(h["ne"] * h["e"]["mean"] - h["ni"] * h["i"]["mean"] + h["beam_current"]) < 1e-11 ||
        error("wrong prepared current")
    lineage = Dict(
        "stage_complete_sha256" => complete_sha,
        "run_sha256" => c["run_sha256"],
        "histogram_sha256" => sig,
        "cutoff_sha256" => r["prepared_from"]["checkpoint_sha256"],
        "driver_sha256" => r["json_sha256"],
        "driver_npz_sha256" => r["npz_sha256"],
    )
    return (; hist, lineage, r, c)
end
function read_pair(dir, sha, branch)
    branch in WBRANCH || error("expected history or reset")
    p = wdoc(joinpath(dir, "pair.toml"), sha)
    (p["schema"], p["particle_seed"], p["t"]) == ("tps-prepared-wave-pair-v1", 744, WTIME) ||
        error("wrong prepared seed pair")
    raw = wdoc(joinpath(dir, branch, "inputs.toml"), p["inputs"][branch])
    raw["schema"] == "tps-prepared-wave-input-v1" &&
        raw["particle_seed"] == 744 &&
        raw["branch"] == branch &&
        raw["lineage"] == p["lineage"][branch] &&
        raw["pair_histograms"] == [p["lineage"][m]["histogram_sha256"] for m in WBRANCH] || error("wrong wave seed lineage")
    return p, raw
end
function woutside(path, roots...)
    out = joinpath(realpath(dirname(abspath(path))), basename(abspath(path)))
    for root in (joinpath(@__DIR__, "../../.."), roots...)
        first(splitpath(relpath(out, realpath(root)))) == ".." ||
            error("refusing output under input or repository: $out")
    end
    return out
end
