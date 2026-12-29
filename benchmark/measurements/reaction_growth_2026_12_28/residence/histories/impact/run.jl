using HybridPlasmaPIC, LinearAlgebra, FFTW, Test
@assert VERSION >= v"1.13"
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
@assert first(ARGS) in ("before", "after")
const ORIGINAL = first(ARGS) == "before"
@testset "Impact energy, recoil and target work" begin
    for f in (ORIGINAL ? ("proof", "support") : ("proof", "support", "stress", "paired"))
        @testset "$f" begin
            name = gensym(:History)
            sandbox = @eval Main module $name end
            Core.eval(sandbox, :(const ORIGINAL = $ORIGINAL))
            Base.include(sandbox, joinpath(@__DIR__, f * ".jl"))
            flush(stdout)
        end
    end
end
