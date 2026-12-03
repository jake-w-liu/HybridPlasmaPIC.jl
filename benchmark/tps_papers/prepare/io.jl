using HybridPlasmaPIC: TPSPrepare as P, TPSOnset as O
using Random: Xoshiro
using SHA: sha256
using Serialization: serialize, deserialize
using TOML
using Printf: @sprintf

const PHYSICS_SRC = joinpath(@__DIR__, "../../../src/verification/tps_prepare")
filehash(path) = bytes2hex(open(sha256, path))
physics_source() =
    Dict(f => filehash(joinpath(PHYSICS_SRC, f)) for f in ("heat.jl", "state.jl", "evolve.jl"))
function driver(root, fall)
    python = get(ENV, "PYTHON", "python3")
    decoded = TOML.parse(read(`$python $(joinpath(@__DIR__,"driver.py")) $root $fall`, String))
    a = pop!(decoded, "knots")
    keys = ("t", "b", "n_e", "n_i", "bath_Az", "bath_Dparallel", "bath_Dperp", "bath_ion_Az")
    return P.Driver(permutedims(hcat((a[k] for k in keys)...))), decoded
end
function newdir(out, root)
    target = joinpath(realpath(dirname(abspath(out))), basename(abspath(out)))
    first(splitpath(relpath(target, realpath(root)))) == ".." ||
        error("output must be outside the paper archive")
    (ispath(target) || islink(target)) && error("new output directory required: $target")
    return mkdir(target)
end
function puttoml(path, d)
    open(path, "w") do io
        TOML.print(io, d; sorted = true)
    end
end
# Verify the exact bytes that will be parsed (not a separately reopened file).
function checked_toml(path, digest)
    bytes = read(path)
    bytes2hex(sha256(bytes)) == digest || error("SHA-256 mismatch: $path")
    return TOML.parse(String(bytes))
end

function bound_stage(dir; mode = nothing)
    done = TOML.parsefile(joinpath(dir, "complete.toml"))
    get(done, "schema", nothing) == "tps_prepare_complete_v2" ||
        error("v2 run-bound completion required")
    run = checked_toml(joinpath(dir, "run.toml"), done["run_sha256"])
    run["schema"] == "tps_prepare_run_v1" && run["mode"] in ("preparation", "history", "reset") ||
        error("invalid run metadata")
    isnothing(mode) || run["mode"] == mode || error("unexpected stage mode")
    return run, done
end

# A v1 completion cannot authenticate its run/markers. Only an independently
# pinned historical cutoff is admissible for migration; never upgrade v1 in situ.
function cutoff_provenance(path, historical_digest)
    stage = dirname(dirname(path))
    done = TOML.parsefile(joinpath(stage, "complete.toml"))
    key = basename(path)
    if isnothing(historical_digest)
        run, receipt = bound_stage(stage; mode = "preparation")
        digest = receipt["checkpoint_sha256"][key]
        origin = "bound_preparation_v2"
    else
        done["schema"] == "tps_prepare_complete_v1" ||
            error("explicit historical pin only applies to v1 preparation")
        run = TOML.parsefile(joinpath(stage, "run.toml"))
        run["schema"] == "tps_prepare_run_v1" && run["mode"] == "preparation" ||
            error("expected a historical preparation")
        digest = historical_digest
        origin = "historical_v1_independently_pinned_checkpoint"
    end
    c = checked_toml(joinpath(path, "checkpoint.toml"), digest)
    c["seed"] == run["seed"] &&
        c["nref"] == run["nref"] &&
        c["t"] == run["physical"]["cutoff"] == done["end"] ||
        error("inconsistent preparation checkpoint")
    return Dict("origin" => origin, "checkpoint_sha256" => digest)
end

function publish_complete(dir, complete, run_digest)
    filehash(joinpath(dir, "run.toml")) == run_digest ||
        error("run metadata changed during production")
    complete["schema"] = "tps_prepare_complete_v2"
    complete["run_sha256"] = run_digest
    # Publish the readiness marker atomically, without replacing an existing receipt.
    mktemp(dir) do pending, io
        TOML.print(io, complete; sorted = true)
        close(io)
        mv(pending, joinpath(dir, "complete.toml"))
    end
    return nothing
end

function hdict(m)
    return Dict(
        "count" => m.count,
        "edges" => m.edges,
        "counts" => m.counts,
        "mean" => m.mean,
        "variance" => m.variance,
        "mean3" => m.mean3,
        "covariance" => collect.(eachrow(m.covariance)),
        "skewness" => m.skewness,
        "extrema" => collect(m.extrema),
    )
end
histname(t) = @sprintf("tau_%011.6f.toml", t)
function save_observation(dir, s, d)
    h = P.observe(s, d)
    f = joinpath(dir, histname(h.t))
    ispath(f) && error("ambiguous duplicate observation")
    puttoml(
        f,
        Dict(
            "schema" => "tps_prepare_observer_v1",
            "e" => hdict(h.e),
            "i" => hdict(h.i),
            "t" => h.t,
            "nref" => h.nref,
            "ne" => h.ne,
            "ni" => h.ni,
            "beam_current" => h.beam_current,
        ),
    )
    return nothing
end

# A checkpoint is a local scientific artifact. Coordinates use explicit 3-by-N
# Float64 columns (xyz contiguous); Julia Serialization is used ONLY for the
# owned RNG object. Restart only a trusted, matching-version local generation.
function checkpoint(dir, s, d)
    mkdir(dir)
    Base.ENDIAN_BOM == 0x04030201 || error("checkpoint requires little-endian Float64")
    for (key, a) in (("e", view(s.e, :, 1:s.n)), ("i", s.i))
        open(joinpath(dir, key * ".f64le"), "w") do io
            write(io, Matrix(a))
        end
    end
    open(io -> serialize(io, s.rng), joinpath(dir, "rng.jls"), "w")
    l = s.ledger
    led = Dict{String,Any}(
        String(k) => collect(getfield(l, k)) for
        k in (:initial, :density, :bath_e, :bath_i, :residence, :field)
    )
    for k in (:added, :removed, :replaced)
        led[String(k)] = getfield(l, k)
    end
    p = s.p
    puttoml(
        joinpath(dir, "checkpoint.toml"),
        Dict(
            "schema" => "tps_prepare_checkpoint_v1",
            "julia" => string(VERSION),
            "seed" => s.seed,
            "t" => s.t,
            "n" => s.n,
            "ni" => size(s.i, 2),
            "theta_e" => s.theta,
            "nref" => p.nref,
            "mass" => p.mass,
            "theta_i" => p.theta_i,
            "escape" => p.escape,
            "bath" => p.bath,
            "ledger" => led,
            "source" => physics_source(),
            "prefix_sha256" => P.prefix_sha(d, s.t),
            "sha256" =>
                Dict(f => filehash(joinpath(dir, f)) for f in ("e.f64le", "i.f64le", "rng.jls")),
        ),
    )
    return nothing
end
function read_checkpoint(dir, d; expected_sha256 = nothing)
    manifest = joinpath(dir, "checkpoint.toml")
    c =
        isnothing(expected_sha256) ? TOML.parsefile(manifest) :
        checked_toml(manifest, expected_sha256)
    c["schema"] == "tps_prepare_checkpoint_v1" &&
        c["julia"] == string(VERSION) &&
        Base.ENDIAN_BOM == 0x04030201 || error("incompatible checkpoint")
    c["source"] == physics_source() || error("checkpoint numerical code changed")
    t = c["t"]
    c["prefix_sha256"] == P.prefix_sha(d, t) || error("driver changed already executed prefix")
    v = P.at(d, t)
    n = c["n"]
    ni = c["ni"]
    nref = c["nref"]
    n == round(Int, nref * v.ne) && ni == round(Int, nref * v.ni) && 4 <= n <= ni ||
        error("checkpoint count mismatch")
    for f in ("e.f64le", "i.f64le", "rng.jls")
        filehash(joinpath(dir, f)) == c["sha256"][f] || error("corrupt checkpoint: $f")
    end
    function coordinates(k, count)
        path = joinpath(dir, k * ".f64le")
        filesize(path) == 24count || error("wrong coordinate length")
        a = Matrix{Float64}(undef, 3, count)
        open(io -> read!(io, a), path)
        all(isfinite, a) || error("nonfinite checkpoint coordinates")
        return a
    end
    e = zeros(3, ni)
    e[:, 1:n] = coordinates("e", n)
    i = coordinates("i", ni)
    p = P.Parameters(
        nref;
        mass = c["mass"],
        theta_i = c["theta_i"],
        escape = c["escape"],
        bath = c["bath"],
    )
    l = c["ledger"]
    ledger = P.Ledger(
        (Tuple(l[k]) for k in ("initial", "density", "bath_e", "bath_i", "residence", "field"))...,
        l["added"],
        l["removed"],
        l["replaced"],
    )
    rng = open(deserialize, joinpath(dir, "rng.jls"))::Xoshiro
    me, mi = P.moments(e, n, 1.0), P.moments(i, ni, p.mass)
    isapprox(me.theta, c["theta_e"]; atol = 1e-13, rtol = 1e-13) &&
        abs((n * me.u[3] - ni * mi.u[3]) / nref + v.b) < 1e-11 ||
        error("checkpoint temperature/current mismatch")
    return P.Box(t, e, i, n, p, c["seed"], rng, ledger, c["theta_e"])
end
