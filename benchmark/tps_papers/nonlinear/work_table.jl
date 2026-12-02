# Assemble full fixed-window matrix from the new solver's independent runs.
# Never promote a partial checkpoint or an unresolved reset to a ratio.
include("load.jl")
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
            st["tau"] == 160.155 &&
            cfg["start"] == 160.1125 &&
            cfg["velocity_nodes"] == plan[3] &&
            cfg["harmonics"] == plan[4] &&
            cfg["dtmax"] == plan[5] &&
            cfg["cfl"] == plan[6] || error("missing or wrong endpoint: $case")
        hist = readlines(joinpath(p, "history.tsv"))
        cols = split(hist[1], '\t')
        endrow = parse.(Float64, split(hist[end], '\t'))
        val(k) = endrow[only(findall(==(k), cols))]
        val("tau") == st["tau"] && val("extra") == st["additional_work"] && all(isfinite, endrow) ||
            error("inconsistent endpoint: $case")
        # Keep the manuscript's conservative energy-balance scale, even where a
        # particular implementation has a smaller cancellation/ledger error.
        floor = max(1e-12, st["max_energy_error"], abs(st["work_difference"]))
        data[case] = (;
            work = val("extra"),
            field = val("additional_Ehat"),
            energy = val("wave_energy"),
            exposure = val("wave_exposure"),
            floor,
            resolved = abs(val("extra")) > 100floor,
        )
    end
    Set(keys(data)) == Set(keys(CASES)) || error("all eight fixed-endpoint runs are required")
    ref = data[:reference]
    ref.resolved || error("reference below work resolution")
    open(out, "w") do io
        println(
            io,
            "case\twork\tchange_percent\tfield_Ehat\tfield_energy\tintegrated_field_energy_right_endpoint\tresolution_floor\tresolved",
        )
        for k in (
            :reference,
            :time,
            :grid,
            :harmonics,
            :diffusion2,
            :positive_history,
            :positive_reset,
            :half_amplitude,
        )
            x = data[k]
            change = x.resolved ? 100 * (x.work / ref.work - 1) : "unresolved"
            println(
                io,
                join((k, x.work, change, x.field, x.energy, x.exposure, x.floor, x.resolved), '\t'),
            )
        end
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 9 || error("work_table.jl NEW_TSV RUN_DIR... (all eight cases)")
    work_table(ARGS[2:end], ARGS[1])
end
