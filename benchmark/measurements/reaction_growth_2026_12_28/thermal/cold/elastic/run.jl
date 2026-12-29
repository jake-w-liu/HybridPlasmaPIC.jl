for task in ("probe", "neighbors", "range", "files", "cost")
    println("Running ", task)
    lib = Module(gensym(:Elastic), true, true)
    Core.eval(lib, :(include(path) = Base.include(@__MODULE__, path)))
    Base.include(lib, joinpath(@__DIR__, task * ".jl"))
    GC.gc()
    println("Passed ", task, " peak=", Sys.maxrss())
    flush(stdout)
end
