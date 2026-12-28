using HybridPlasmaPIC, Test, LinearAlgebra
using HybridPlasmaPIC.Raycon
const R = HybridPlasmaPIC.Raycon
const CMOD = cmod_parameters()
const LAUNCH = (s = 0.4, theta = 0.001, kr = -31.5, kz = 0.0)
const START = launch_ray(CMOD; LAUNCH...)
@show VERSION pathof(HybridPlasmaPIC) BLAS.get_num_threads()
rate = -R._amp_rhs(CMOD, [START; zeros(9)], false, true)[end]
@show rate
for span in [1e-18, 1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4],
    exponent in (0.0, -32.0, 16.0, -650.0)

    wave = integrate_ray_amplitude(CMOD, START, zeros(2, 2), 0, span; lnE20 = exponent)
    lost = sum(wave.dep[:, end]) / exp(exponent)
    println((;
        span,
        exponent,
        wave.status,
        lost,
        recovered = lost / (span * rate),
        lnP = wave.lnP[end],
    ))
end
