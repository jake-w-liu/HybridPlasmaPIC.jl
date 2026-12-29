using HybridPlasmaPIC, Test
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println((VERSION, Base.pkgversion(CUDA), CUDA.name(CUDA.device()), Threads.nthreads()))
flush(stdout)
const root = normpath(joinpath(@__DIR__, "../../.."))
const suites = joinpath(root, "test", "device")
@testset verbose = true "Focused tests" begin
    @testset "Spline dispersion" begin
        Base.include(Module(:Wave), joinpath(root, "benchmark", "cuda_hybrid_wave.jl"))
    end
    flush(stdout)
    @testset "Derivative controls" begin
        include(joinpath(suites, "cuda_hybrid_null.jl"))
    end
    flush(stdout)
    @testset "Owner refusals" begin
        include(joinpath(suites, "cuda_explicit_owners.jl"))
    end
    flush(stdout)
    @testset "Scale and parity" begin
        Base.include(Module(:Extent), joinpath(suites, "cuda_cartesian_extent.jl"))
    end
    if "--cgl" in ARGS
        include(joinpath(root, "test", "support", "TestSupport.jl"))
        @testset "CGL" begin
            Base.include(Module(:CG), joinpath(suites, "cuda_cartesian_cgl.jl"))
        end
    end
    @testset "Transfers" begin
        Base.include(Module(:Meters), joinpath(@__DIR__, "cost.jl"))
    end
end
