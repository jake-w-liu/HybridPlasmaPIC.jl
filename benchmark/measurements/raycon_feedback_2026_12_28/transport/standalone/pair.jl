using HybridPlasmaPIC, Test, LinearAlgebra
BLAS.set_num_threads(1)
println((VERSION, Threads.nthreads(), BLAS.get_num_threads(), pathof(HybridPlasmaPIC)))
const H = HybridPlasmaPIC
const R = H.Raycon
const prob = R.cmod_parameters(; model = :cld3x3)
prob.t0 .= (1.1, 0.0, 0.0)
const units = PlasmaUnits(1e20, 1.0, prob.cnst.mp, prob.cnst.e, 4e-7 * pi, prob.cnst.c)
const di = inertial_length(units)
const mesh = ToroidalAnnulusGrid(
    (3, 5, 3);
    R0 = 0.67 / di,
    r_inner = 0.04 / di,
    r_outer = 0.14 / di,
    T = Float64,
)
const init = R.launch_ray(units, prob; s = 0.4, theta = 0.001, kr = -31.5di, kz = 0.0)
const W = R.antenna_focusing(units, prob, init)
const ray = R.integrate_ray(units, prob, init, 0.0, 0.02; detect_conversion = false)
const complete = R.integrate_ray_amplitude(units, prob, init, W, 0.0, 0.02)
const short = R.integrate_ray_amplitude(units, prob, init, W, 0.0, 0.006)
for a in (complete, short)
    t = (rays = [ray], amplitude = [a])
    println((
        ray.status,
        map(last, (ray.sigma, a.sigma)),
        a.status,
        a.dep[:, end],
        sum(a.dep[:, end]) + exp(a.lnP[end]),
    ))
    for f in (
        x -> raycon_annulus_heating(mesh, prob, x; electron_species = 1, electron_power = 1),
        x -> raycon_annulus_ion_heating(
            mesh,
            units,
            prob,
            x;
            ion_species = 2,
            population = 1,
            ion_power = 1,
            deposition_scale = 1,
        ),
    )
        try
            heat = f(t)
            println("Accepted: ", Float64(heat.annulus_power))
        catch err
            println("Rejected: ", err)
        end
    end
end
include("test-standalone.jl")
