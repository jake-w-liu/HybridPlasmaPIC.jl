using LinearAlgebra, Test, FFTW
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert !haskey(ENV, "PMI_RANK")
FFTW.set_num_threads(1)
module CheckLineage
include("lineage.jl")
end
module CheckNoEvents
include("noevents.jl")
end
module CheckDensity
include("density-verify.jl")
end
module CheckProjection
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/common/surface.jl",
    ),
)
end
flush(stdout)
println("Peak RSS bytes ", Int(Sys.maxrss()))
module DirectionBounds
include("bounds.jl")
end
