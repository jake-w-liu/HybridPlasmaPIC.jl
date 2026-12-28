using Test, LinearAlgebra, HybridPlasmaPIC
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
@testset "Polarization, conversion and absorption" begin
    for f in (
        "independent.jl",
        "tangent.jl",
        "fixed.jl",
        "recovered.jl",
        "compatclose.jl",
        "compat3.jl",
        "roots.jl",
    )
        @testset "$f" begin
            name = gensym()
            m = @eval(Main, module $name end)
            @time Base.include(m, joinpath(@__DIR__, f))
            flush(stdout)
        end
    end
end
module Paper
include(joinpath(pwd(), "validation", "33_raycon_paper_validation", "run.jl"))
const dest = joinpath(@__DIR__, "logs", "paper-final")
@assert _run_single_case_main(
    VALIDATION_CASE,
    ["--artifact-dir", dest];
    default_artifact_dir = dest,
) == 0
end
