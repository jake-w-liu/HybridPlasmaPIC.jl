using HybridPlasmaPIC, Test, LinearAlgebra
BLAS.set_num_threads(1)
for script in ("clocks", "schedule")
    sandbox = @eval Main module $(gensym(:Probe)) end
    Base.include(sandbox, joinpath(@__DIR__, script * ".jl"))
    GC.gc()
    flush(stdout)
end
include(joinpath(pwd(), "test/support/TestSupport.jl"))
@testset "Prescribed thermal releases" begin
    sandbox = @eval Main module $(gensym(:Prescribed)) end
    Base.include(sandbox, joinpath(pwd(), "test/models/toroidal_annulus_ion_rf.jl"))
end
@show Sys.maxrss() Sys.free_memory()
