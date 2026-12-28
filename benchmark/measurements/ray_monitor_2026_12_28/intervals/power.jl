using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test
@show VERSION pathof(HybridPlasmaPIC)
@testset "Undamped conversion at the end of a short ray" begin
    base = cmod_parameters()
    args = (:cnst, :eq, :amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb)
    for model in (:cld2x2, :cld3x3)
        p = RayconProblem(;
            (name => getfield(base, name) for name in args)...,
            model,
            freq = 62e6,
            kphi = 0.0,
        )
        launch = (; s = 0.55, theta = 0.0, kr = -31.5, kz = 0.0)
        options = (; rtol = 1e-10, atol = 1e-11)
        initial = launch_ray(p; launch...)
        ref = integrate_ray(p, initial, 0, 0.00085; options...)
        @test ref.status === :conversion_event
        for tail in (2e-12, 2e-11, 2e-10, 2e-9)
            stop = last(ref.sigma) + tail
            tree = trace_rays(
                p;
                launch...,
                options...,
                sigma_span = stop,
                max_conversions = 1,
                amplitude = true,
                W0 = zeros(2, 2),
                damping = false,
            )
            @test length(tree.conversions) == 1
            split = length(tree.conversions) == 1 ? only(tree.conversions).sigma : nothing
            powers = map(a -> exp(last(a.lnP)), tree.amplitude)
            status = map(r -> r.status, tree.rays)
            println((; model, tail, stop, split, status, powers, total = sum(powers)))
            @test all(a -> last(a.sigma) == stop && a.status === :end_of_span, tree.rays)
            @test all(a -> last(a.sigma) == stop && a.status === :end_of_span, tree.amplitude)
            @test sum(powers) ≈ 1 atol = 2eps()
        end
    end
end
