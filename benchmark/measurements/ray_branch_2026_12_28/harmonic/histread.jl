include(joinpath(pwd(), "benchmark", "raycon_history.jl"))
@testset "Read and continue in a fresh process" begin
    for ions in (false, true)
        path = joinpath(@__DIR__, "logs", ions ? "history-i" : "history-e")
        @show ions path VERSION Threads.nthreads() BLAS.get_num_threads()
        @time read_history(path, (), ions)
    end
end
module Compatible
using HybridPlasmaPIC, Test, LinearAlgebra
include_string(
    @__MODULE__,
    first(
        split(
            read(
                joinpath(
                    pwd(),
                    "benchmark",
                    "measurements",
                    "raycon_power_2026_12_28",
                    "historical.jl",
                ),
                String,
            ),
            "run(ARGS...)",
        ),
    ),
)
run("read", joinpath(@__DIR__, "logs", "older"))
@assert !H.Raycon._legacy_branch_replay[]
end
