for file in ("interface.jl", "archive.jl", "controls.jl", "cpu_drift.jl", "defect.jl", "strata.jl")
    println("Verified file ", file)
    m = Module(Symbol("Audit_", first(split(file, "."))))
    Core.eval(m, :(include(s) = Base.include(@__MODULE__, s)))
    Base.include(m, joinpath(@__DIR__, file))
    GC.gc(true)
    flush(stdout)
end
