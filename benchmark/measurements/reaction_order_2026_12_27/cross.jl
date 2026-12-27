# Compare all public state values produced separately by the two builds.
using HybridPlasmaPIC, Serialization
include("../../source_restart.jl")

@assert Threads.nthreads() == 1 && length(ARGS) == 2
for model in ("equal_pairs", "pair_line", "pair_plane", "pair_box")
    for suffix in ("", ".diagnostics", ".next")
        file = model * suffix
        @assert same((deserialize(joinpath(dir, file)) for dir in ARGS)...)
        println(file, " identical")
    end
end
