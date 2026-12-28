module Replay3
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
function validate(mode)
    case = setup(DEUTERIUM)
    full = H._tah_rf_ray_problem((; H._tah_rf_ray_record(case.prob)..., model = :cld3x3))
    base = [(case.base.n[1], case.base.T[1])]
    variations = 0
    for span = 0.0025:0.000125:0.00625
        heat = electrons(
            (; case..., prob = full);
            deposition = mode,
            sigma_span = span,
            rtol = 1e-7,
            atol = 1.e-8,
        )
        run() = H._tah_rf_trace_feedback(case.mesh, heat, base)
        current = run()
        historical = try
            Base.ScopedValues.with(run, H.Raycon._legacy_branch_replay => true)
        catch err
            if err isa ErrorException && occursin("lost symmetry", err.msg)
                println((; mode, span, prior_could_not_save = err))
                break
            end
            rethrow()
        end
        @test !H.Raycon._legacy_branch_replay[]
        @test H._tah_rf_replay_map(run, historical, "incomplete", mode) == first(historical)
        if current != historical
            @test H._tah_rf_replay_map(run, current, "incomplete", mode) == first(current)
            @test !H.Raycon._legacy_branch_replay[]
            println((; mode, span, distinct3x3 = true))
            variations += 1
            break
        end
    end
    @show mode variations
end
@testset "Earlier complete three-component maps" begin
    for mode in (:midpoint, :resolved)
        validate(mode)
    end
end
flush(stdout)
end
include(joinpath(@__DIR__, "tracefields.jl"))
