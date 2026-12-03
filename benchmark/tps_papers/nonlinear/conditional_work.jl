# Conditional comparison, NOT generation: force expectations come from the
# pinned 3V snapshots' paired-force quadrature. They are not newly measured in
# this nonlinear solver. Re-integrate with Julia's newly computed imposed current.
include("load.jl")
include("conditional_integrals.jl")
include("work_resolution.jl")
function conditional_work(root, input, run, out)
    !ispath(out) || error("choose a new comparison report")
    cfg = TOML.parsefile(joinpath(run, "run.toml"))
    st = TOML.parsefile(joinpath(run, "status.toml"))
    cfg["case"] == "reference" &&
        st["status"] == "completed" &&
        cfg["code_sha256"] == st["code_sha256"] &&
        st["tau"] == st["endpoint"] == cfg["stop"] == 160.155 ||
        error("requires completed reference")
    c = load_case(input, "reference")
    c.input_sha == st["input_sha256"] == cfg["input_sha256"] || error("wrong primary input")
    python = get(ENV, "PYTHON", "python3")
    bridge = joinpath(@__DIR__, "conditional_inputs.py")
    a = TOML.parse(read(`$python -B $bridge $root`, String))
    data = readlines(joinpath(run, "history.tsv"))
    header = split(data[1], '\t')
    row = parse.(Float64, split(data[end], '\t'))
    lastval(k) = row[only(findall(==(k), header))]
    lastval("tau") == c.stop && lastval("step") == st["step"] && all(isfinite, row) ||
        error("incomplete history")
    err_col = only(findall(==("energy_error"), header))
    sampled_peak = maximum(l -> abs(parse(Float64, split(l, '\t')[err_col])), @view data[2:end])
    (; floor, resolved) =
        work_resolution(st, lastval("work"), lastval("refwork"), lastval("extra"), sampled_peak)
    resolved || error("reference below work resolution")
    integrals = conditional_integrals(c, a)
    sel = only(filter(r -> r["h"] == 0.0025, integrals))
    total = sel["total"]
    abs(total) > floor &&
        abs(total + lastval("refwork")) > floor &&
        !iszero(sel["endpoint_field"]) || error("unresolved conditional denominator")
    open(out, "w") do io
        TOML.print(
            io,
            Dict(
                "scope" => "conditional comparison to pinned 3V force expectations; no new collision baseline",
                "force_sha256" => a["input_sha256"],
                "integrals" => integrals,
                "interval" => [c.seed_time, c.stop],
                "duration_ms" =>
                    1e3 * (c.stop - c.seed_time) /
                    TOML.parsefile(joinpath(input, "inputs.toml"))["driver"]["nu_s_inv"],
                "wave_work" => lastval("extra"),
                "additional_work_J_m3" => lastval("extra") * c.work_unit,
                "additional_field_V_m" => lastval("additional_Ehat") * c.field_unit,
                "field_over_baseline" => lastval("additional_Ehat") / sel["endpoint_field"],
                "work_over_noninertial" => lastval("extra") / total,
                "work_over_total" => lastval("extra") / (total + lastval("refwork")),
            ),
        )
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 4 || error("conditional_work.jl ARCHIVE_ROOT INPUT_DIR REFERENCE_RUN NEW_TOML")
    conditional_work(ARGS...)
end
