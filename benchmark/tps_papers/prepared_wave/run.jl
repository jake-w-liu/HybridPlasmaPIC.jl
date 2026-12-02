#!/usr/bin/env julia
include("receipts.jl")
include("../nonlinear/generate.jl")
function prepared_run(pairdir, pair_sha, branch, out; max_steps = 0, resume = false)
    # Canonicalize the basename before acquiring the solver's sidecar lock.
    # An existing final symlink (including `alias/`) must not bypass that lock
    # or turn a resume into a write through a supposedly external path.
    out = joinpath(splitpath(abspath(out))...)
    islink(out) && error("refusing wave output symlink")
    out = woutside(out, pairdir)
    pair, raw = read_pair(pairdir, pair_sha, branch)
    input = joinpath(pairdir, branch)
    case = "prepared_" * branch
    run_case(input, out, case; max_steps, resume, expected_input_sha = pair["inputs"][branch])
    st = TOML.parsefile(joinpath(out, "status.toml"))
    st["status"] == "completed" || return nothing
    cfg = TOML.parsefile(joinpath(out, "run.toml"))
    st["input_sha256"] == cfg["input_sha256"] == pair["inputs"][branch] &&
        cfg["case"] == case &&
        st["tau"] == cfg["stop"] == 160.155 || error("invalid prepared-wave completion")
    files = [
        "status.toml",
        "run.toml",
        "history.tsv",
        "field.bin",
        "beam.bin",
        ["species$(j)_$(k).bin" for j = 1:2 for k in ("f", "ref", "g")]...,
    ]
    wsave(
        joinpath(out, "complete.toml"),
        Dict(
            "schema" => "tps-prepared-wave-complete-v1",
            "mode" => branch,
            "particle_seed" => 744,
            "input_sha256" => st["input_sha256"],
            "pair_sha256" => pair_sha,
            "lineage" => raw["lineage"],
            "code_sha256" => st["code_sha256"],
            "wrapper_sha256" => wfile(@__FILE__),
            "files" => Dict(k => wfile(joinpath(out, k)) for k in files),
        ),
    )
end
if abspath(PROGRAM_FILE) == @__FILE__
    4 <= length(ARGS) <= 6 || error(
        "run.jl PAIR_DIR TRUSTED_PAIR_SHA history|reset NEW_OUT [TOTAL_STEPS=0] [RESUME=false]",
    )
    prepared_run(
        ARGS[1:4]...;
        max_steps = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 0,
        resume = length(ARGS) >= 6 && parse(Bool, ARGS[6]),
    )
end
