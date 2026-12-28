module ReplayClose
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
    for theta = 1.50:0.0025:1.63
        position = H.Raycon.map_flux(full.eq, 0.4, theta)
        wc = last(H.Raycon.stix_elements(full, position.r, position.z).omc)
        gap = abs(wc - full.omega) / full.omega
        0.001 < gap < 1 / 128 || continue
        heat = electrons(
            (; case..., prob = full);
            theta,
            deposition = mode,
            sigma_span = 1e-5,
            rtol = 1e-7,
            atol = 1.e-8,
        )
        run() = H._tah_rf_trace_feedback(case.mesh, heat, base)
        current = run()
        historical = try
            Base.ScopedValues.with(run, H.Raycon._legacy_branch_replay => true)
        catch err
            if err isa ErrorException && occursin("lost symmetry", err.msg)
                println((; mode, theta, prior_could_not_save = err))
                continue
            end
            rethrow()
        end
        @test !H.Raycon._legacy_branch_replay[]
        @test H._tah_rf_replay_map(run, historical, "incomplete", mode) == first(historical)
        if current != historical
            @test H._tah_rf_replay_map(run, current, "incomplete", mode) == first(current)
            @test !H.Raycon._legacy_branch_replay[]
            println((;
                mode,
                theta,
                gap,
                distinct3x3 = true,
                old = Float64.(last(historical)),
                new = Float64.(last(current)),
            ))
            variations += 1
            break
        end
    end
    @show mode variations
end
@testset "Earlier complete maps near a pole" begin
    for mode in (:midpoint, :resolved)
        validate(mode)
    end
end
flush(stdout)
end
