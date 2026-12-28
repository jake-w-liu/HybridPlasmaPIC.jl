using LinearAlgebra
BLAS.set_num_threads(1)
using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test
const R = Raycon
const p = cmod_parameters()
const launch = (s = 0.4, theta = 0.001, kr = -31.5, kz = 0.0)
const start = launch_ray(p; launch...)
const units = cmod_units()
const di = inertial_length(units)
const normalized = start .* [1 / di, 1 / di, di, di]
const si = normalized .* [di, di, 1 / di, 1 / di]
println((VERSION, Threads.nthreads(), BLAS.get_num_threads(), pathof(HybridPlasmaPIC), di))
for (wx, wk, cap) in (
    (10000.0, 0.01, 0),
    (3000.0, 0.01, 8),
    (3000.0, 0.01, 0),
    (3000.0, 0.25, 8),
    (3000.0, 0.001, 8),
    (1e4, 0.25, 8),
)
    W0 = [4000.0 0.0; 0.0 8.0]
    kw = (initial_step = 1e-10, damping = false, max_maslov = cap)
    a = integrate_ray_amplitude(p, si, W0, 0, 6e-10; kw..., wmax_x = wx, wmax_k = wk)
    b = integrate_ray_amplitude(
        units,
        p,
        normalized,
        W0 .* di^2,
        0,
        6e-10;
        kw...,
        wmax_x = wx * di^2,
        wmax_k = wk / di^2,
    )
    println(
        "wx=$wx wk=$wk cap=$cap SI $(a.status), switches=$(a.nmaslov), final=$(last(a.sigma)), phase=$(last(a.phase)), lnE²=$(last(a.lnE2)); normalized $(b.status), switches=$(b.nmaslov), final=$(last(b.sigma)), phase=$(last(b.phase)), lnE²=$(last(b.lnE2))",
    )
end
for model in (:cld2x2, :cld3x3)
    q = cmod_parameters(; model)
    for tol in (1e-6, 1e-7, 1e-8, 1e-9)
        run() = trace_rays(
            q;
            launch...,
            sigma_span = 0.02,
            max_conversions = 1,
            rtol = tol,
            atol = tol / 10,
            amplitude = true,
        )
        run()
        t = @timed run()
        y = t.value
        conv = map(c -> (c.sigma, c.conversion.tau^2), y.conversions)
        print("model=$model tol=$tol time=$(t.time) bytes=$(t.bytes) conv=$conv ")
        println([
            (a.status, length(a.sigma), sum(a.dep[:, end]), exp(a.lnP[end])) for
            a in y.amplitude if !isempty(a.lnP)
        ])
    end
end
