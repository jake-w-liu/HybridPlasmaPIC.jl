for task in (
    "axis",
    "residence",
    "residence_files",
    "overlap",
    "late",
    "compressed",
    "activity",
    "stress",
    "oracle",
    "population",
    "compressed_files",
    "budget-cost",
)
    println("Running ", task)
    lib = Module(gensym(:Residence), true, true)
    Core.eval(lib, :(include(path) = Base.include(@__MODULE__, path)))
    Base.include(lib, joinpath(@__DIR__, task * ".jl"))
    GC.gc()
    println("Passed ", task, " peak=", Sys.maxrss())
    flush(stdout)
end
