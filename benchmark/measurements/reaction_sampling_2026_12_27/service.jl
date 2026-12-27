# Use the same reference states as the full replay and isolate the two
# operations that exceeded the timing screen in the seven-sample repeat.
@assert ARGS[1] == "replay" && ARGS[3:end] == ["warm_cells", "finite_mass"]
include("../../ionizing_electrostatic.jl")

function service(name, directory, file)
    original = joinpath(directory, name)
    source = build(Symbol(name))
    load_checkpoint!(source..., original)
    saving = name == "warm_cells"
    op = saving ? "save" : "load"
    for k = 0:31
        if saving
            t = @timed save_checkpoint(file, source...)
        else
            fresh = build(Symbol(name))
            t = @timed load_checkpoint!(fresh..., original)
        end
        k == 0 && continue
        row = (name, op, k, 1e3 * t.time, 1e3 * t.gctime, t.bytes, Sys.maxrss())
        println(join(row, '\t'))
        if k == 31
            if saving
                fresh = build(Symbol(name))
                load_checkpoint!(fresh..., file)
            end
            state() = HybridPlasmaPIC._checkpoint_state(fresh...)
            @assert same(state(), deserialize(original))
            @assert same(diagnose(fresh...), deserialize(original * ".diagnostics"))
            advance!(fresh...)
            @assert same(state(), deserialize(original * ".next"))
        end
    end
end

println("name\top\tsample\tms\tgc_ms\tbytes\tpeak_bytes")
mktempdir() do dir
    for name in ARGS[3:end]
        service(name, ARGS[2], joinpath(dir, "checkpoint"))
    end
end
