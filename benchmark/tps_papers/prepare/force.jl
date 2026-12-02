#!/usr/bin/env julia
include("io.jl")
include("force_kernel.jl")

"""Fresh conditional non-inertial field on the nonlinear run's full interval."""
function force_report(root, stage, out; reps = 96, seed = 9301)
    reps >= 2 && seed >= 0 || throw(ArgumentError("invalid ion quadrature"))
    mode = basename(abspath(stage))
    mode in ("history", "reset") || error("expected history or reset directory")
    run, done = bound_stage(stage; mode)
    run["start"] == 160 && run["physical"]["fall"] == 0.15 ||
        error("expected nominal fast-fall branch")
    d, meta = driver(root, "0.15")
    all(meta[k] == run[k] for k in ("physical", "npz_sha256", "json_sha256", "driver_path")) ||
        error("wrong prescribed driver")
    # These actual 3V states bracket the physical nonlinear window. A mere
    # longitudinal histogram cannot give the needed relative-speed expectation.
    times = [160.1125, 160.135, 160.15, 160.165]
    rows = map(enumerate(times)) do (j, t)
        t in done["capture_times"] || error("required 3V time not captured: $t")
        key = splitext(histname(t))[1]
        digest = done["checkpoint_sha256"][key]
        s = read_checkpoint(joinpath(stage, "states", key), d; expected_sha256 = digest)
        s.t == t && s.seed == run["seed"] && s.p.nref == run["nref"] ||
            error("unexpected conditioned state")
        v = P.at(d, t)
        ae, ai = s.p.bath ? (v.az, v.iaz) : (0.0, 0.0)
        state_seed = seed + (j - 1) * 1000003
        row = field_expectations(
            view(s.e, :, 1:s.n),
            s.i,
            s.p.nref,
            s.p.mass,
            s.p.escape,
            ae,
            ai,
            reps,
            state_seed,
        )
        merge(
            row,
            Dict(
                "t" => t,
                "key" => key,
                "checkpoint_sha256" => digest,
                "ion_seed" => state_seed,
                "b" => v.b,
                "bath_Az" => ae,
                "bath_ion_Az" => ai,
            ),
        )
    end
    integrals = conditional_work(rows, view(d.knots, 1, :), view(d.knots, 2, :), FORCE_INTERVAL)
    newdir(out, root)
    path = joinpath(out, "force.toml")
    puttoml(
        path,
        Dict(
            "schema" => "tps_prepare_force_v1",
            "mode" => mode,
            "seed" => run["seed"],
            "nref" => run["nref"],
            "julia" => string(VERSION),
            "run_sha256" => done["run_sha256"],
            "stage_complete_sha256" => filehash(joinpath(stage, "complete.toml")),
            "driver_npz_sha256" => meta["npz_sha256"],
            "driver_json_sha256" => meta["json_sha256"],
            "source_sha256" => Dict(
                f => filehash(joinpath(@__DIR__, f)) for
                f in ("force.jl", "force_kernel.jl", "driver.py", "io.jl")
            ),
            "interval" => collect(FORCE_INTERVAL),
            "h" => collect(FORCE_H),
            "ion_repetitions" => reps,
            "ion_seed" => seed,
            "ion_rule" => "SplitMix64, unbiased remainder, every electron paired with replacement on the fixed proton sample",
            "field_unit" => "m_e*v0*nu_ref/e",
            "work_unit" => "n_ref*m_e*v0^2",
            "current" => "piecewise-linear prescribed prep driver b(tau)",
            "scope" => "wave-free ep dipole (ee/pp net zero), residence loss with zero-mean reinjection and prescribed bath drifts; excludes current inertia, density source and wave forces",
            "knots" => rows,
            "integrals" => integrals,
        ),
    )
    puttoml(
        joinpath(out, "complete.toml"),
        Dict(
            "schema" => "tps_prepare_force_complete_v1",
            "run_sha256" => done["run_sha256"],
            "force_sha256" => filehash(path),
        ),
    )
    println(
        "$mode $(run["seed"]): h=$(integrals[2]["h"]) full-interval signed work=$(integrals[2]["total"]) endpoint field=$(integrals[2]["endpoint_field"])",
    )
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (3, 5) ||
        error("usage: force.jl PRIORITY3_COMPLETE history|reset NEW_DIR [ION_REPETITIONS ION_SEED]")
    force_report(
        ARGS[1:3]...;
        reps = length(ARGS) == 5 ? parse(Int, ARGS[4]) : 96,
        seed = length(ARGS) == 5 ? parse(Int, ARGS[5]) : 9301,
    )
end
