# Isolate the two restore flags from the costs of saves and diagnostics.
# Run with the earlier raw files: loads.jl replay <directory> gas atoms_in_cells
@assert length(ARGS) == 4 && first(ARGS) == "replay"
include("../../ionizing_electrostatic.jl")

function restores(name, directory)
    path = joinpath(directory, name)
    for k = 0:31
        fresh = build(Symbol(name))
        load = @timed load_checkpoint!(fresh..., path)
        k == 0 && continue
        println(join((name, k, 1e3 * load.time, 1e3 * load.gctime, load.bytes, Sys.maxrss()), '\t'))
        if k == 31
            @assert same(diagnose(fresh...), deserialize(path * ".diagnostics"))
            advance!(fresh...)
            @assert same(HybridPlasmaPIC._checkpoint_state(fresh...), deserialize(path * ".next"))
        end
    end
end

println("name\tsample\tload_ms\tgc_ms\tload_bytes\tpeak_bytes")
for name in ARGS[3:end]
    restores(name, ARGS[2])
end
