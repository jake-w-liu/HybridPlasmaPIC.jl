#!/usr/bin/env julia
# Read the fresh force ONLY after a complete and correctly matched wave run.
using Printf: @sprintf
include("receipts.jl")
include("../nonlinear/load.jl")
include("../nonlinear/panels.jl")
include("../nonlinear/conditional_integrals.jl")
include("../nonlinear/work_resolution.jl")
function wave_records(run, wave_sha, pair, pair_sha, raw, mode)
    c = wdoc(joinpath(run, "complete.toml"), wave_sha)
    (c["schema"], c["mode"], c["particle_seed"], c["pair_sha256"], c["input_sha256"]) ==
    ("tps-prepared-wave-complete-v1", mode, 744, pair_sha, pair["inputs"][mode]) &&
        c["lineage"] == raw["lineage"] || error("wrong prepared-wave completion")
    files = [
        "run.toml",
        "status.toml",
        "history.tsv",
        "field.bin",
        "beam.bin",
        ["species$(j)_$(k).bin" for j = 1:2 for k in ("g", "f", "ref")]...,
    ]
    Set(files) == Set(keys(c["files"])) &&
        all(wfile(joinpath(run, k)) == c["files"][k] for k in files) ||
        error("incomplete or corrupt wave arrays/history")
    cfg = wdoc(joinpath(run, "run.toml"), c["files"]["run.toml"])
    st = wdoc(joinpath(run, "status.toml"), c["files"]["status.toml"])
    (cfg["case"], cfg["start"], cfg["stop"], cfg["harmonics"], cfg["velocity_nodes"]) ==
    ("prepared_" * mode, WTIME, 160.155, 8, 16385) &&
        st["status"] == "completed" &&
        st["tau"] == st["endpoint"] == cfg["stop"] &&
        st["code_sha256"] == cfg["code_sha256"] == c["code_sha256"] &&
        st["input_sha256"] == cfg["input_sha256"] == c["input_sha256"] ||
        error("invalid full-window wave identity")
    return cfg, st
end
function fresh_forces(bound, mode, raw, force_sha)
    lineage = raw["lineage"]
    leg = stage_seed(bound, mode, lineage["stage_complete_sha256"])
    leg.lineage == lineage || error("seed-time branch changed")
    dir = joinpath(bound, "forces", "seed744", mode)
    rc = wdoc(joinpath(dir, "complete.toml"), force_sha)
    rc["schema"] == "tps_prepare_force_complete_v1" && rc["run_sha256"] == lineage["run_sha256"] ||
        error("wrong force receipt")
    f = wdoc(joinpath(dir, "force.toml"), rc["force_sha256"])
    (f["schema"], f["mode"], f["seed"], f["nref"], f["stage_complete_sha256"], f["run_sha256"]) ==
    (
            "tps_prepare_force_v1",
            mode,
            744,
            200000,
            lineage["stage_complete_sha256"],
            lineage["run_sha256"],
        ) &&
        f["driver_json_sha256"] == lineage["driver_sha256"] &&
        f["driver_npz_sha256"] == lineage["driver_npz_sha256"] ||
        error("force not measured on wave branch")
    hs = [0.005, 0.0025, 0.00125]
    times = [160.1125, 160.135, 160.15, 160.165]
    rows = f["knots"]
    f["h"] == hs &&
        f["interval"] == [WTIME, 160.155] &&
        [r["t"] for r in rows] == times &&
        f["ion_repetitions"] >= 2 &&
        f["field_unit"] == "m_e*v0*nu_ref/e" &&
        f["work_unit"] == "n_ref*m_e*v0^2" || error("wrong force times/units/reduction")
    for (j, r) in enumerate(rows)
        key = r["key"]
        key == @sprintf("tau_%011.6f", r["t"]) || error("wrong checkpoint time key")
        r["t"] in leg.c["capture_times"] &&
            r["checkpoint_sha256"] == leg.c["checkpoint_sha256"][key] ||
            error("unbound 3V force knot")
        m = wdoc(
            joinpath(bound, "seed744", mode, "states", key, "checkpoint.toml"),
            r["checkpoint_sha256"],
        )
        (m["t"], m["nref"], m["seed"], m["n"] / m["nref"], m["ni"] / m["nref"]) ==
        (r["t"], 200000, 744, r["ne"], r["ni"]) || error("force population mismatch")
        all(
                k -> length(r[k]) == 3 && all(isfinite, r[k]),
                ("E_collision", "E_escape", "E_total", "ion_pair_se", "electron_marker_se"),
            ) &&
            all(>=(0), r["ion_pair_se"]) &&
            all(>=(0), r["electron_marker_se"]) &&
            r["ion_seed"] == f["ion_seed"] + (j - 1) * 1000003 &&
            r["E_total"] ≈ r["E_collision"] .+ r["E_escape"] .+ r["E_bath"] ||
            error("invalid force components/errors")
    end
    return Dict(
        "time" => times,
        "h" => hs,
        "E_collision" => [r["E_collision"] for r in rows],
        "E_escape" => [r["E_escape"] for r in rows],
        "E_bath" => [r["E_bath"] for r in rows],
    ),
    f,
    rc
end
function finish_run(bound, pairdir, pair_sha, mode, run, wave_sha, force_sha, out)
    out = woutside(out, bound, pairdir, run)
    (ispath(out) || islink(out)) && error("new report directory required")
    pair, raw = read_pair(pairdir, pair_sha, mode)
    cfg, st = wave_records(run, wave_sha, pair, pair_sha, raw, mode)
    a, f, rc = fresh_forces(bound, mode, raw, force_sha)
    src = joinpath(pairdir, mode)
    c = load_case(src, cfg["case"]; expected_input_sha = st["input_sha256"])
    integrals = conditional_integrals(c, a)
    sel = only(r for r in integrals if r["h"] == 0.0025)
    lines = readlines(joinpath(run, "history.tsv"))
    cols = split(lines[1], '\t')
    row = Dict(zip(cols, parse.(Float64, split(lines[end], '\t'))))
    row["tau"] == c.stop && row["extra"] == st["additional_work"] || error("incomplete history")
    err_col = only(findall(==("energy_error"), cols))
    sampled_peak = maximum(l -> abs(parse(Float64, split(l, '\t')[err_col])), @view lines[2:end])
    (; floor, resolved) =
        work_resolution(st, row["work"], row["refwork"], row["extra"], sampled_peak)
    report = Dict{String,Any}(
        "schema" => "tps-prepared-wave-work-v1",
        "mode" => mode,
        "particle_seed" => 744,
        "lineage" => raw["lineage"],
        "pair_sha256" => pair_sha,
        "wave_complete_sha256" => wave_sha,
        "force_complete_sha256" => force_sha,
        "force_sha256" => rc["force_sha256"],
        "force_source_sha256" => f["source_sha256"],
        "force_knots" => f["knots"],
        "ion_repetitions" => f["ion_repetitions"],
        "force_arrays" => a,
        "interval" => [c.seed_time, c.stop],
        "integrals" => integrals,
        "work" => row["work"],
        "reference_work" => row["refwork"],
        "additional_work" => row["extra"],
        "resolution_floor" => floor,
        "work_resolved" => resolved,
        "last_additional_Ehat" => row["additional_Ehat"],
        "work_unit_J_m3" => c.work_unit,
        "field_unit_V_m" => c.field_unit,
        "work_J_m3" => row["extra"] * c.work_unit,
        "endpoint_field_energy" => row["wave_energy"],
        "initial_wave_energy" => cfg["initial_wave_energy"],
        "field_time_convention" => "additional_Ehat is the last accepted step's stage-weighted field; the interpolated mechanical field is evaluated at the endpoint",
        "current" => "same causal nonlinear source clock as the fresh wave run; full-window product integral of interpolants",
    )
    if resolved
        abs(sel["total"]) > floor && abs(sel["total"] + row["refwork"]) > floor ||
            error("unresolved denominator")
        report["work_over_noninertial"] = row["extra"] / sel["total"]
        report["work_over_total"] = row["extra"] / (sel["total"] + row["refwork"])
        !iszero(sel["endpoint_field"]) || error("zero field denominator")
        report["field_over_baseline"] = row["additional_Ehat"] / sel["endpoint_field"]
    end
    mkdir(out)
    make_panels(src, run, joinpath(out, "panels"))
    wsave(joinpath(out, "conditional.toml"), report)
    files = [
        "conditional.toml",
        [
            "panels/" * k for
            k in ("finite_work.tsv", "phase_space.tsv", "slopes.tsv", "slope_rates.tsv")
        ]...,
    ]
    sig = wsave(
        joinpath(out, "complete.toml"),
        Dict(
            "schema" => "tps-prepared-wave-products-v1",
            "mode" => mode,
            "pair_sha256" => pair_sha,
            "wave_complete_sha256" => wave_sha,
            "force_complete_sha256" => force_sha,
            "files" => Dict(k => wfile(joinpath(out, k)) for k in files),
        ),
    )
    println("$mode products_sha256=$sig ΔW=$(row["extra"]) resolved=$resolved")
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 8 || error(
        "finish.jl BOUND_ROOT PAIR_DIR PAIR_SHA MODE RUN_DIR WAVE_COMPLETE_SHA FORCE_COMPLETE_SHA NEW_REPORTS",
    )
    finish_run(ARGS...)
end
