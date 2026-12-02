#!/usr/bin/env julia
include("io.jl")
include("response.jl")

function provenance(dir, mode, s, dt, meta)
    puttoml(
        joinpath(dir, "run.toml"),
        merge(
            meta,
            Dict(
                "schema" => "tps_prepare_run_v1",
                "mode" => mode,
                "julia" => string(VERSION),
                "rng" => "Julia Xoshiro (not NumPy PCG64)",
                "seed" => s.seed,
                "nref" => s.p.nref,
                "mass" => s.p.mass,
                "escape" => s.p.escape,
                "bath" => s.p.bath,
                "theta_i" => s.p.theta_i,
                "dt_max" => dt,
                "source_sha256" => merge(
                    physics_source(),
                    Dict(
                        k => filehash(joinpath(@__DIR__, k)) for
                        k in ("generate.jl", "io.jl", "driver.py", "response.jl")
                    ),
                ),
                "backend" => "native Julia particles and spherical heat kernel",
                "heat_grid_ns_nq_ntheta" => [384, 2049, 2049],
                "start" => s.t,
            ),
        ),
    )
    return filehash(joinpath(dir, "run.toml"))
end
function execute(dir, s, d, hk, grid, observations, captures; reset_seed = nothing)
    # Incremental output: a crash leaves partial evidence but NO complete.toml.
    hist = mkdir(joinpath(dir, "histograms"))
    states = mkdir(joinpath(dir, "states"))
    obs = sort!(unique!(observations))
    cap = sort!(unique!(captures))
    next_obs = next_cap = 1
    reset_done = false
    times = Float64[]
    function capture()
        if next_obs <= length(obs) && abs(obs[next_obs] - s.t) < 1e-9
            save_observation(hist, s, d)
            push!(times, s.t)
            next_obs += 1
        end
        if next_cap <= length(cap) && abs(cap[next_cap] - s.t) < 1e-9
            checkpoint(joinpath(states, splitext(histname(s.t))[1]), s, d)
            next_cap += 1
        end
    end
    capture()
    perm = Int[]
    first_step = true
    tic = time()
    open(joinpath(dir, "trace.csv"), "w") do io
        for (j, t) in enumerate(grid)
            r = P.step!(s, d, t, hk, perm)
            if !isnothing(reset_seed) && !reset_done && any(x -> abs(t - x) < 1e-10, d.zero_times)
                reset = P.reset_electrons!(s, d, reset_seed)
                puttoml(
                    joinpath(dir, "reset.toml"),
                    Dict(
                        "t" => t,
                        "covariance_error" => reset.covariance_error,
                        "mean_error" => reset.mean_error,
                        "seed" => reset.seed,
                    ),
                )
                reset_done = true
            end
            if first_step
                println(io, join(keys(r), ','))
                first_step = false
            end
            println(io, join(values(r), ','))
            capture()
            if j % 200 == 0 || j == length(grid)
                println(
                    "step=$j/$(length(grid)) tau=$t Ne=$(s.n) Te=$(s.theta) Ti=$(r.theta_i) elapsed_s=$(round(time()-tic;digits=1))",
                )
                flush(io)
                flush(stdout)
            end
        end
    end
    isnothing(reset_seed) || reset_done || error("missing zero-current reset")
    next_obs > length(obs) && next_cap > length(cap) ||
        error("missed requested observation: $next_obs $next_cap")
    return Dict(
        "steps" => length(grid),
        "end" => s.t,
        "observation_times" => times,
        "capture_times" => cap,
        "checkpoint_sha256" => Dict(
            splitext(histname(t))[1] =>
                filehash(joinpath(states, splitext(histname(t))[1], "checkpoint.toml")) for
            t in cap
        ),
        "trace_sha256" => filehash(joinpath(dir, "trace.csv")),
        "histogram_sha256" =>
            Dict(histname(t) => filehash(joinpath(hist, histname(t))) for t in times),
        "elapsed_s" => time() - tic,
    )
end
function preparation(root, out, seed, nref, dt, hk)
    d, meta = driver(root, seed in (744, 745) ? "0.3" : "0.15")
    p = P.Parameters(nref)
    s = P.initialize(d, p, seed)
    dir = newdir(out, root)
    run_digest = provenance(dir, "preparation", s, dt, meta)
    cutoff = meta["physical"]["cutoff"]
    rise = meta["physical"]["rise"]
    early = [0.1, 0.25, 0.5, 0.75] .* rise
    grid = P.time_grid(
        d,
        s.t,
        cutoff,
        dt;
        boundaries = [early; 1.0; 2.0; 5.0; 10.0; 20.0; 40.0; 60.0; 80.0; 100.0; 120.0; 140.0],
    )
    observations = sort!([collect(s.t:1.0:cutoff); early])
    complete = execute(dir, s, d, hk, grid, observations, [cutoff])
    publish_complete(dir, complete, run_digest)
    return joinpath(dir, "states", splitext(histname(cutoff))[1])
end
function branch(root, prepared, out, mode, fall, dt, hk; historical_digest = nothing)
    mode in ("history", "reset") || error("expected history or reset branch")
    d, meta = driver(root, fall)
    meta["prepared_from"] = cutoff_provenance(prepared, historical_digest)
    s = read_checkpoint(prepared, d; expected_sha256 = meta["prepared_from"]["checkpoint_sha256"])
    phys = meta["physical"]
    cut = phys["cutoff"]
    f = phys["fall"]
    stop = cut + f + 0.25
    s.t == cut || error("branch must start at prepared cutoff")
    dir = newdir(out, root)
    run_digest = provenance(dir, mode, s, dt, meta)
    dense = [cut + j * 0.025 for j = 0:round(Int, (f + 0.25) / 0.025)]
    z = only(filter(t -> cut < t < stop, d.zero_times))
    caps =
        f == 0.3 ?
        [
            cut,
            z,
            cut + 0.225,
            cut + 0.25,
            cut + 0.275,
            cut + f,
            cut + 0.325,
            cut + 0.35,
            cut + 0.4,
            stop,
        ] : [cut, z, cut + f * 0.75, cut + f * 0.9, cut + f, cut + f * 1.1, stop]
    f == 0.15 && push!(caps, cut + 0.175)
    grid = P.time_grid(d, s.t, stop, dt; boundaries = unique!([dense; cut + f]))
    # Fractional observations MUST already be physical grid nodes; do not change
    # trajectories to make a diagnostic convenient. Coalesce near-equal targets.
    actual(target) = target == cut ? cut : grid[argmin(abs.(grid .- target))]
    all(abs(actual(t) - t) < 1e-9 for t in [dense; caps]) ||
        error("incompatible step for required observation")
    cap = unique(actual.(caps))
    obs = unique(actual.([dense; cap]))
    reset_seed = mode == "reset" ? 1_000_000 + 1000 * s.seed + 160 : nothing
    complete = execute(dir, s, d, hk, grid, obs, cap; reset_seed)
    complete["checkpoint_sha256"][splitext(histname(cut))[1]] ==
    meta["prepared_from"]["checkpoint_sha256"] ||
        error("branch cutoff is not byte-identical to prepared state")
    end_response(dir, meta)
    complete["response_sha256"] = filehash(joinpath(dir, "response.toml"))
    if mode == "reset"
        complete["reset_sha256"] = filehash(joinpath(dir, "reset.toml"))
    end
    publish_complete(dir, complete, run_digest)
end
function main(args)
    hk = P.HeatTable()
    cmd = first(args)
    if cmd == "all" || cmd == "prepare"
        length(args) in (5, 6) ||
            error("usage: generate.jl all|prepare PRIORITY3_COMPLETE NEW_DIR SEED NREF [PREP_DT]")
        _, root, out, s, n = args[1:5]
        seed = parse(Int, s)
        nref = parse(Int, n)
        dt = length(args) == 6 ? parse(Float64, args[6]) : seed in (745, 747) ? 0.02 : 0.04
        if cmd == "prepare"
            preparation(root, out, seed, nref, dt, hk)
            return
        end
        newdir(out, root)
        prep = preparation(root, joinpath(out, "preparation"), seed, nref, dt, hk)
        for mode in ("history", "reset")
            branch(root, prep, joinpath(out, mode), mode, "0.15", 0.0025, hk)
        end
    elseif cmd == "branch"
        length(args) in (7, 8) || error(
            "usage: generate.jl branch PRIORITY3_COMPLETE CHECKPOINT NEW_DIR history|reset FALL DT [INDEPENDENT_HISTORICAL_CUTOFF_SHA256]",
        )
        _, root, prep, out, mode, fall, dt = args
        branch(
            root,
            prep,
            out,
            mode,
            fall,
            parse(Float64, dt),
            hk;
            historical_digest = length(args) == 8 ? args[end] : nothing,
        )
    else
        error("unknown stage: $cmd")
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
