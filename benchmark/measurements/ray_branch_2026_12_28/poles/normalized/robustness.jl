using Test, LinearAlgebra, HybridPlasmaPIC, HybridPlasmaPIC.Raycon
BLAS.set_num_threads(1)
println((VERSION, Threads.nthreads(), BLAS.get_num_threads(), pathof(HybridPlasmaPIC)))
@testset "Physical thresholds across reference scales and rejection paths" begin
    base = cmod_units()
    for model in (:cld2x2, :cld3x3)
        p = cmod_parameters(; model)
        si = launch_ray(p; s = 0.4, theta = 0.001, kr = -31.5, kz = 0.0)
        for n0 in (1e16, 1e20, 1e23), field in (1.0, 7.9)
            u = PlasmaUnits(; n0, B0 = field, mi = 2base.mi)
            di = inertial_length(u)
            y = si .* [1 / di, 1 / di, di, di]
            w = [4000.0 0.0; 0.0 8.0] .* di^2
            ycopy, wcopy = copy(y), copy(w)
            function solve(; kwargs...)
                integrate_ray_amplitude(
                    u,
                    p,
                    y,
                    w,
                    0,
                    6e-10;
                    initial_step = 1e-10,
                    damping = true,
                    kwargs...,
                )
            end
            @test solve(; wmax_x = 1e4di^2, max_maslov = 0).status === :end_of_span
            @test solve(; wmax_x = 3000di^2, max_maslov = 0).status === :caustic_failure
            @test solve(; wmax_k = 0.2 / di^2).inkspace == [false, true, true]
            @test solve(; wmax_k = 0.01 / di^2).inkspace == [false, true, false]
            @test solve(; wmax_x = 3000di^2, wmax_k = 0.01 / di^2).inkspace == solve().inkspace
            @test_throws ArgumentError solve(; wmax_x = NaN)
            @test_throws ArgumentError solve(; wmax_k = 0)
            @test_throws ArgumentError solve(; wmax_k = -1.0)
            @test_throws ArgumentError solve(; wmax_x = Inf)
            @test y == ycopy && w == wcopy
        end
    end
end
flush(stdout)
