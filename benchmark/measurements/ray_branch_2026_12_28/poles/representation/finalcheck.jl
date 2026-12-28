using Test
include("verify.jl")
module Inquiry
using Test
@testset "Independent audit" begin
    include("controls.jl")
    include("joint.jl")
    @testset "Admit conversion resets without a Maslov switch" begin
        units = u()
        di = inertial_length(units)
        mesh = ToroidalAnnulusGrid(
            (3, 5, 3);
            R0 = 0.67 / di,
            r_inner = 0.04 / di,
            r_outer = 0.14 / di,
            elongation = 1.6,
        )
        for model in (:cld2x2, :cld3x3), theta in (0.001, 0.1, 0.3), span in (0.015, 0.020)
            p = constructor(units; model)
            answer = trace_rays(
                units,
                p;
                s = 0.4,
                theta,
                kr = -31.5di,
                kz = 0.0,
                sigma_span = span,
                max_conversions = 1,
                amplitude = true,
            )
            good = all(
                x -> x.status in (:end_of_span, :left_domain, :absorbed, :parent_absorbed),
                answer.amplitude,
            )
            if good
                for dep in (:midpoint, :resolved)
                    el = raycon_annulus_heating(
                        mesh,
                        p,
                        answer;
                        electron_species = 1,
                        electron_power = 0.25,
                        deposition = dep,
                    )
                    @test 0 <= el.annulus_power <= 0.25
                    ion = raycon_annulus_ion_heating(
                        mesh,
                        units,
                        p,
                        answer;
                        ion_species = 3,
                        population = 1,
                        ion_power = 0.25,
                        deposition_scale = 0.5,
                        deposition = dep,
                    )
                    @test 0 <= ion.annulus_power <= 0.25
                end
                wrong = deepcopy(answer)
                wrong.amplitude[1].inkspace[1] = true
                @test_throws ArgumentError raycon_annulus_heating(
                    mesh,
                    p,
                    wrong;
                    electron_species = 1,
                    electron_power = 0.25,
                )
            end
            println((;
                model,
                theta,
                span,
                good,
                splits = length(answer.conversions),
                switches = map(w -> w.nmaslov, answer.amplitude),
            ))
        end
        flush(stdout)
    end
end
end
module Validate33
include(joinpath(pwd(), "validation/33_raycon_paper_validation/run.jl"))
@assert _run_single_case_main(
    VALIDATION_CASE,
    String[];
    default_artifact_dir = joinpath(@__DIR__, "case33"),
) == 0
end
