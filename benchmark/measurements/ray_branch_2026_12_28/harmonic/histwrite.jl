include(joinpath(pwd(), "benchmark", "raycon_history.jl"))
mkpath(joinpath(@__DIR__, "logs"))
include(joinpath(@__DIR__, "reject.jl"))
@testset "Single-threaded history resources" begin
    for ions in (false, true)
        path = joinpath(@__DIR__, "logs", ions ? "history-i" : "history-e")
        @show ions path VERSION Threads.nthreads() BLAS.get_num_threads()
        @time write_history(path, ions)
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
Base.ScopedValues.with(H.Raycon._legacy_branch_replay => true) do
    run("write", joinpath(@__DIR__, "logs", "older"))
end
@assert !H.Raycon._legacy_branch_replay[]
end
