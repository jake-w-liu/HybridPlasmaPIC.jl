# Conditional comparison, NOT generation: force expectations come from the
# pinned 3V snapshots' paired-force quadrature. They are not newly measured in
# this nonlinear solver. Re-integrate with Julia's newly computed imposed current.
include("load.jl")
function conditional_work(root, input, run, out)
    !ispath(out) || error("choose a new comparison report")
    cfg = TOML.parsefile(joinpath(run, "run.toml"))
    st = TOML.parsefile(joinpath(run, "status.toml"))
    cfg["case"] == "reference" && st["status"] == "completed" && st["tau"] == cfg["stop"] ||
        error("requires completed reference")
    c = load_case(input, "reference")
    c.input_sha == st["input_sha256"] || error("wrong primary input")
    python = get(ENV, "PYTHON", "python3")
    bridge = joinpath(@__DIR__, "conditional_inputs.py")
    a = TOML.parse(read(`$python -B $bridge $root`, String))
    times = a["time"]
    all(>(0), diff(times)) && first(times) <= c.seed_time < c.stop <= last(times) ||
        error("force snapshots do not bracket the full interval")
    knots = sort!(unique!(vcat(c.ts, filter(t -> c.seed_time <= t <= c.stop, times))))
    J = [interpolate(c.ts, c.current, t) for t in knots]
    # Exact integral of the product of two piecewise-linear functions on the
    # common knot partition, rather than quadrature across a derivative jump.
    function integral(field)
        F = [interpolate(times, field, t) for t in knots]
        return sum(
            (knots[i+1] - knots[i]) / 6 * (J[i] * (2F[i] + F[i+1]) + J[i+1] * (F[i] + 2F[i+1])) for
            i = 1:length(F)-1
        )
    end
    data = readlines(joinpath(run, "history.tsv"))
    header = split(data[1], '\t')
    row = parse.(Float64, split(data[end], '\t'))
    lastval(k) = row[only(findall(==(k), header))]
    lastval("tau") == c.stop || error("incomplete history")
    integrals = Dict[]
    for j in eachindex(a["h"])
        collision = getindex.(a["E_collision"], j)
        sb = getindex.(a["E_escape"], j) .+ a["E_bath"]
        wc = integral(collision)
        ws = integral(sb)
        push!(
            integrals,
            Dict(
                "h" => a["h"][j],
                "collision" => wc,
                "escape_bath" => ws,
                "total" => wc + ws,
                "endpoint_field" => interpolate(times, collision .+ sb, c.stop),
            ),
        )
    end
    sel = only(filter(r -> r["h"] == 0.0025, integrals))
    total = sel["total"]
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
