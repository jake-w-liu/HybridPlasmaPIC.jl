# Assemble full fixed-window matrix from the new solver's independent runs.
# Never promote a partial checkpoint or an unresolved reset to a ratio.
include("load.jl")
include("work_resolution.jl")
function work_table(runs, out)
    ispath(out) && error("choose a new table file")
    data = Dict{Symbol,NamedTuple}()
    for p in runs
        cfg = TOML.parsefile(joinpath(p, "run.toml"))
        st = TOML.parsefile(joinpath(p, "status.toml"))
        case = Symbol(cfg["case"])
        haskey(data, case) && error("duplicate case $case")
        plan = getproperty(CASES, case)
        st["status"] == "completed" &&
            cfg["stop"] == st["endpoint"] == st["tau"] == 160.155 &&
            cfg["corner"] == 160.15 &&
            cfg["code_sha256"] == st["code_sha256"] &&
            cfg["input_sha256"] == st["input_sha256"] &&
            cfg["start"] == 160.1125 &&
            cfg["velocity_nodes"] == plan[3] &&
            cfg["harmonics"] == plan[4] &&
            cfg["dtmax"] == plan[5] &&
            cfg["cfl"] == plan[6] || error("missing or wrong endpoint: $case")
        hist = readlines(joinpath(p, "history.tsv"))
        cols = split(hist[1], '\t')
        rows = split.(hist[2:end], '\t')
        endrow = parse.(Float64, last(rows))
        val(k) = endrow[only(findall(==(k), cols))]
        val("tau") == st["tau"] &&
            val("step") == st["step"] &&
            val("extra") == st["additional_work"] &&
            all(isfinite, endrow) || error("inconsistent endpoint: $case")
        # Keep the manuscript's conservative energy-balance scale, even where a
        # particular implementation has a smaller cancellation/ledger error.
        err_col = only(findall(==("energy_error"), cols))
        sampled_peak = maximum(row -> abs(parse(Float64, row[err_col])), rows)
        (; floor, resolved) =
            work_resolution(st, val("work"), val("refwork"), val("extra"), sampled_peak)
        time_col = only(findall(==("tau"), cols))
        work_col = only(findall(==("extra"), cols))
        corner = only(filter(row -> parse(Float64, row[time_col]) == cfg["corner"], rows))
        corner_work = parse(Float64, corner[work_col])
        isfinite(corner_work) || error("nonfinite work at source corner: $case")
        data[case] = (;
            corner_work,
            D = cfg["D"],
            input_sha = cfg["input_sha256"],
            seed_energy = cfg["initial_wave_energy"],
            work = val("extra"),
            field = val("additional_Ehat"),
            energy = val("wave_energy"),
            exposure = val("wave_exposure"),
            floor,
            resolved,
        )
    end
    order = (
        :reference,
        :time,
        :grid,
        :harmonics,
        :diffusion2,
        :positive_history,
        :positive_reset,
        :half_amplitude,
    )
    Set(keys(data)) == Set(order) ||
        error("all eight supplied-state fixed-endpoint runs are required")
    ref = data[:reference]
    ref.resolved || error("reference below work resolution")
    # The same primary manifest serves several refinements, but the positive
    # seed, reset and fine-grid recipes cannot be aliases of those inputs.
    inputs = Dict{Tuple{String,String},String}()
    for k in order
        plan = getproperty(CASES, k)
        x = data[k]
        isfinite(x.seed_energy) &&
            x.seed_energy > 0 &&
            isapprox(x.seed_energy, plan[8]^2 * ref.seed_energy; rtol = 1e-13) ||
            error("seed-energy control mismatch: $k")
        length(x.D) == 2 && all(d -> isfinite(d) && d > 0, x.D) ||
            error("invalid projected diffusion: $k")
        if k != :positive_reset
            all(isapprox.(x.D, plan[7] .* ref.D; rtol = 1e-13, atol = 0.0)) ||
                error("diffusion control mismatch: $k")
        end
        get!(inputs, plan[1:2], x.input_sha) == x.input_sha ||
            error("changed shared primary inputs: $k")
    end
    allunique(values(inputs)) || error("distinct physical recipes used identical primary inputs")
    open(out, "w") do io
        println(
            io,
            "case\twork\tchange_percent\tfield_Ehat\tfield_energy\tintegrated_field_energy_right_endpoint\tcorner_work\tpost_corner_work_fraction\tresolution_floor\tresolved",
        )
        for k in order
            x = data[k]
            change = x.resolved ? 100 * (x.work / ref.work - 1) : "unresolved"
            println(
                io,
                join(
                    (
                        k,
                        x.work,
                        change,
                        x.field,
                        x.energy,
                        x.exposure,
                        x.corner_work,
                        x.resolved ? 1 - x.corner_work / x.work : "unresolved",
                        x.floor,
                        x.resolved,
                    ),
                    '\t',
                ),
            )
        end
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 9 || error("work_table.jl NEW_TSV RUN_DIR... (all eight cases)")
    work_table(ARGS[2:end], ARGS[1])
end
