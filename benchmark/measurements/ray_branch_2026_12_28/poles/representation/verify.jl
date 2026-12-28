using LinearAlgebra, Test, HybridPlasmaPIC
BLAS.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(HybridPlasmaPIC)
flush(stdout)
include(joinpath(pwd(), "test/support/TestSupport.jl"))
for test in ARGS
    sandbox = @eval Main module $(gensym(:SerialTest)) end
    @testset "$test" begin
        Base.include(sandbox, joinpath(pwd(), "test", test * ".jl"))
    end
    GC.gc()
    @show Sys.free_memory() Base.gc_live_bytes()
    flush(stdout)
end
