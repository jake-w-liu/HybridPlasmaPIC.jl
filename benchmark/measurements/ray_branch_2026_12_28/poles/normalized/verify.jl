using LinearAlgebra, Test
BLAS.set_num_threads(1)
module Probe
include("probe.jl")
end
flush(stdout)
module Science
include("science.jl")
end
flush(stdout)
module Validate
include(joinpath(pwd(), "validation/33_raycon_paper_validation/run.jl"))
@assert _run_single_case_main(
    VALIDATION_CASE,
    String[];
    default_artifact_dir = joinpath(@__DIR__, "case33"),
) == 0
end
flush(stdout)
empty!(ARGS)
push!(ARGS, "raycon/raycon")
include(joinpath(pwd(), "test/runtests.jl"))
