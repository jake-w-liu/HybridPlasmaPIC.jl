# Use the benchmark's replay entry point to warm and check both restart formats.
# Both builds read the same 18 checkpoints from the prior build.
@assert length(ARGS) >= 3 && first(ARGS) == "replay"
include("../../ionizing_electrostatic.jl")

function repeated_costs(name, directory, tmp)
    file = joinpath(directory, name)
    expected = deserialize(file * ".next")
    diagnostics = deserialize(file * ".diagnostics")
    source = build(Symbol(name))
    load_checkpoint!(source..., file)
    for sample = 0:7
        setup = @timed build(Symbol(name))
        fresh = setup.value
        save = @timed save_checkpoint(tmp, source...)
        load = @timed load_checkpoint!(fresh..., tmp)
        report = @timed diagnose(fresh...)
        step = @timed advance!(fresh...)
        @assert same(report.value, diagnostics) (name, sample)
        @assert same(HybridPlasmaPIC._checkpoint_state(fresh...), expected) (name, sample)
        sample == 0 && continue
        row = Any[name, sample]
        for op in (setup, report, save, load, step)
            push!(row, 1e3 * op.time, op.bytes)
        end
        push!(row, filesize(tmp), Sys.maxrss())
        println(join(row, '\t'))
        flush(stdout)
    end
end

mktempdir() do directory
    columns = ["name", "sample"]
    for op in ("setup", "diagnostics", "save", "load", "step_after_load")
        push!(columns, op * "_ms", op * "_bytes")
    end
    println(join([columns; "file_bytes"; "peak_bytes"], '\t'))
    for name in ARGS[3:end]
        repeated_costs(name, ARGS[2], joinpath(directory, "checkpoint"))
    end
end
