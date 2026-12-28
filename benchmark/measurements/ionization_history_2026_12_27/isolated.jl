# Use the same input files for every revision. The replay driver verifies
# both raw and archived continuation for all cases before collecting times.
@assert length(ARGS) == 20 && first(ARGS) == "replay"
include("../../ionizing_electrostatic.jl")

function isolated(name, directory, tmp)
    path = joinpath(directory, name)
    model = build(Symbol(name))
    load_checkpoint!(model..., path)
    output = joinpath(tmp, "state")
    for sample = 0:31
        fresh = build(Symbol(name))
        save = @timed save_checkpoint(output, model...)
        load = @timed load_checkpoint!(fresh..., path)
        sample == 0 && continue
        @assert filesize(path) == filesize(output)
        println(
            join(
                (
                    name,
                    sample,
                    1000 * save.time,
                    1000 * save.gctime,
                    save.bytes,
                    1000 * load.time,
                    1000 * load.gctime,
                    load.bytes,
                    filesize(output),
                    Sys.maxrss(),
                ),
                '\t',
            ),
        )
        if sample == 31
            load_checkpoint!(fresh..., output)
            @assert same(diagnose(fresh...), deserialize(path * ".diagnostics"))
            advance!(fresh...)
            @assert same(HybridPlasmaPIC._checkpoint_state(fresh...), deserialize(path * ".next"))
        end
    end
    flush(stdout)
end
println(
    "name\tsample\tsave_ms\tsave_gc_ms\tsave_bytes\tload_ms\tload_gc_ms\tload_bytes\tfile_bytes\tpeak_bytes",
)
mktempdir() do dir
    for name in ARGS[3:end]
        isolated(name, ARGS[2], dir)
    end
end
