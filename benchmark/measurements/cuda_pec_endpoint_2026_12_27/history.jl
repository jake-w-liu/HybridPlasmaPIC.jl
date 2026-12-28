using HybridPlasmaPIC, LinearAlgebra, Test
import CUDA, MPI
CUDA.allowscalar(false)
@assert CUDA.functional() &&
        !MPI.Initialized() &&
        Threads.nthreads() == 1 &&
        BLAS.get_num_threads() == 1
println((VERSION, pathof(HybridPlasmaPIC), Base.pkgversion(CUDA), CUDA.name(CUDA.device())))
include(joinpath(pwd(), "benchmark", "cuda_pec_midpoint.jl"))
@testset "PEC histories" begin
    for s in (1, 4), implicit in (nothing, SOLVE)
        path = joinpath(ARGS[2], "histories", "$(s)-$(implicit===nothing)")
        first(ARGS) == "write" && mkpath(path)
        histories(first(ARGS), path; subcycles = s, implicit)
    end
end
function timed(rel, n, markers)
    st = capacitor(n, markers, 1 / 128, rel; implicit = SOLVE)
    for i = 1:3
        step!(st)
    end
    GC.gc()
    CUDA.synchronize()
    samples = [CUDA.@timed(step!(st)) for i = 1:27]
    println((
        rel,
        n,
        markers,
        ms = median(getproperty.(samples, :time)) * 1e3,
        host = median(getproperty.(samples, :cpu_bytes)),
        device = median(getproperty.(samples, :gpu_bytes)),
        peak = Sys.maxrss(),
    ))
    @test check(st, reference(2048; rel, duration = 30 / 128); n, markers, rel) < 2e-5
end
@testset "PEC endpoint cost" for rel in (false, true), (n, m) in ((8, 8), (256, 8), (256, 256))
    timed(rel, n, m)
end
if first(ARGS) == "read"
    @testset "PEC science" refinements()
end
