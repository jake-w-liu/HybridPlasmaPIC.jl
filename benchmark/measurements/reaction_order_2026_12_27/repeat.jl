# Use the earlier files for both builds. The benchmark's replay command
# checks the complete original state, diagnostics and next step first.
@assert length(ARGS) > 2 && first(ARGS) == "replay"
if ARGS[3] == "equal_pairs"
    include("../../ionizing_electrostatic.jl")
else
    include("../../empic_restart.jl")
end

function record_costs(name, input, directory)
    path = joinpath(input, name)
    saved, after = deserialize(path), deserialize(path * ".next")
    report = deserialize(path * ".diagnostics")
    source = build(Symbol(name))
    load_checkpoint!(source..., path)
    file = joinpath(directory, "checkpoint")
    archive = joinpath(directory, "archive")
    for sample = 0:7
        setup = @timed build(Symbol(name))
        fresh = setup.value
        raw_write = @timed save_checkpoint(file, source...)
        raw_read = @timed load_checkpoint!(fresh..., file)
        @assert same(saved, HybridPlasmaPIC._checkpoint_state(fresh...))
        output = @timed diagnose(fresh...)
        advance = @timed advance!(fresh...)
        @assert same(report, output.value)
        @assert same(after, HybridPlasmaPIC._checkpoint_state(fresh...))
        seed = name == "equal_pairs" ? 2 : 7
        write_archive = @timed archive_run(archive, source...; rng_seed = seed)
        read_archive = @timed load_archive!(fresh..., archive)
        @assert same(saved, HybridPlasmaPIC._checkpoint_state(fresh...))
        @assert same(report, diagnose(fresh...))
        advance!(fresh...)
        @assert same(after, HybridPlasmaPIC._checkpoint_state(fresh...))
        sample == 0 && continue
        row = Any[name, sample]
        for op in (setup, output, advance, raw_write, raw_read, write_archive, read_archive)
            push!(row, 1000op.time, 1000op.gctime, op.bytes)
        end
        push!(row, filesize(file), filesize(archive), Sys.maxrss())
        println(join(row, '\t'))
        flush(stdout)
    end
end

mktempdir() do directory
    header = ["model", "sample"]
    for op in ("init", "diagnostics", "step", "save", "load", "archive", "restore")
        push!(header, op * "_ms", op * "_gc_ms", op * "_bytes")
    end
    println(join([header; "raw_bytes"; "archive_file_bytes"; "peak_bytes"], '\t'))
    for name in ARGS[3:end]
        record_costs(name, ARGS[2], directory)
    end
end
