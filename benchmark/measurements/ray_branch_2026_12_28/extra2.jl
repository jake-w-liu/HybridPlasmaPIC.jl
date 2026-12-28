using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test, LinearAlgebra
const R = HybridPlasmaPIC.Raycon
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
for model in (:cld2x2, :cld3x3)
    p = cmod_parameters(; model)
    for s in (0.4, 0.15, 0.1, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99),
        theta in (0.001, 0.1, 0.5, 1.0, 2.0, 3.0, -0.7, -1.5),
        kr in (-31.5, -50.0, -20.0, -40.0, -1.0, -100.0, -10.0, -25.0, -5.0)

        y = try
            launch_ray(p; s, theta, kr, kz = 0.0)
        catch
            continue
        end
        k = y[3] * cos(theta) - y[4] * sin(theta)
        if k > 1.e-9
            dy = trajectory_rhs(p, y)
            vr = dy[1] * cos(theta) - dy[2] * sin(theta)
            dt = -dUdomega(p, y)
            @show model s theta kr k y dispersion_U(p, y) vr dt
        end
    end
end
include("extra.jl")
