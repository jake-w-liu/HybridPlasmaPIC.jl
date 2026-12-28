include("setup.jl")
import MPI
@assert !MPI.Initialized() && Threads.nthreads() == BLAS.get_num_threads() == 1
for script in ("chart.jl", "ties.jl", "sweep.jl", "refined.jl", "cost.jl")
    println("Running ", script)
    flush(stdout)
    include(script)
    GC.gc(true)
    CUDA.reclaim()
end
