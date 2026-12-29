using HybridPlasmaPIC, Test, LinearAlgebra
BLAS.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
@assert length(ARGS) == 2
stage, out = ARGS
if stage == "before"
    # Avoid replacing records from an earlier campaign.
    mkdir(out)
end
cd(out)
println((;
    VERSION,
    source = pathof(HybridPlasmaPIC),
    stage,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
if stage == "before" || stage == "after"
    @assert HybridPlasmaPIC._TG_SCHEMA == (stage == "before" ? 3 : 4)
    @testset "Genuine schema 3" begin
        include("history.jl")
    end
    include("probe.jl")
    include("measure.jl")
    if stage == "after"
        include("boundary.jl")
        include("geometry.jl")
        include("crosscheck.jl")
    end
elseif stage == "fresh"
    include("fresh.jl")
else
    error("unknown stage")
end
