using HybridPlasmaPIC.Raycon, Test
const R = Raycon
@testset "Every changed small-residual launch in the archived comparison" begin
    for model in (:cld2x2, :cld3x3)
        p = cmod_parameters(; model)
        changed = identical = 0
        for s in (0.4, 0.15, 0.1, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99),
            theta in (0.001, 0.1, 0.5, 1.0, 2.0, 3.0, -0.7, -1.5),
            kr in (-31.5, -50.0, -20.0, -40.0, -1.0, -100.0, -10.0, -25.0, -5.0)

            function attempt()
                try
                    launch_ray(p; s, theta, kr, kz = 0.0)
                catch e
                    e isa Union{DomainError,ArgumentError} || rethrow()
                    return nothing
                end
            end
            old = Base.ScopedValues.with(attempt, R._legacy_launch_replay => true)
            old === nothing && continue
            abs(dispersion_U(p, old)) < 1e-6 || continue
            new = attempt()
            if new == old
                identical += 1
                continue
            end
            changed += 1
            radial(v) = v[3] * cos(theta) - v[4] * sin(theta)
            u = dispersion_U(p, old)
            println((; model, s, theta, kr, u, old, radial = radial(old), new))
            @test radial(old) > 0
            if new !== nothing
                @test radial(new) <= 0
                @test abs(dispersion_U(p, new)) < 1e-6
            end
        end
        @show model identical changed
        @test identical + changed == (model === :cld2x2 ? 342 : 348)
    end
end
