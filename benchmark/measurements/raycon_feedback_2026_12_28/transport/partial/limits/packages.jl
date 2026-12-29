using LinearAlgebra, Test, FFTW
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert !haskey(ENV, "PMI_RANK")
FFTW.set_num_threads(1)
module Extinct
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/extinction/check.jl",
    ),
)
end
module Edge
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/extinction/edge.jl",
    ),
)
end
module NoEvents
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/extinction/missing_tree.jl",
    ),
)
end
module Partial
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/partial.jl",
    ),
)
end
append!(
    ARGS,
    [
        "raycon/annulus_heating",
        "raycon/raycon",
        "electrons/annulus_rf_heating",
        "models/toroidal_annulus_ion_rf",
        "raycon/annulus_feedback",
    ],
)
include(joinpath(pwd(), "test", "runtests.jl"))
println("Peak RSS bytes ", Int(Sys.maxrss()))
