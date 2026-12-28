for filename in ("rate.jl", "scatter.jl", "kinetic.jl", "recombine.jl", "edge.jl", "case.jl")
    println("Running ", filename)
    @time include(filename)
    GC.gc()
end
