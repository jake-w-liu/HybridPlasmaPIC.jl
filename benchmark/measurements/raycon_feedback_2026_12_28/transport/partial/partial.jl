using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
const R = H.Raycon
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == 1 &&
        BLAS.get_num_threads() == 1 &&
        startswith(pathof(H), pwd())
function partial()
    problem = R.cmod_parameters(; model = :cld3x3)
    problem.t0 .= (1.1, 0, 0)
    c = problem.cnst
    units = PlasmaUnits(1e20, 1.0, c.mp, c.e, 4e-7pi, c.c)
    di = inertial_length(units)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        T = Float64,
    )
    data = R.trace_rays(
        units,
        problem;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        amplitude = true,
        sigma_span = 0.02,
        max_conversions = 1,
    )
    parent, child = data.amplitude
    omit(w) = (; w.sigma, w.y, w.dep, w.status)
    partial = (; data..., amplitude = Any[parent, omit(child)])
    minimal = (; data..., amplitude = Any[omit(parent), omit(child)])
    event = only(data.conversions)
    k = searchsortedlast(parent.sigma, event.sigma)
    @test parent.sigma[k-1] == parent.sigma[k] == event.sigma
    @test parent.lnP[k] == parent.lnP[k-1] + log(abs2(event.conversion.beta))
    # A one-element scale error at restart adds 200% of the incident tube
    # without changing ordering within either leg. Keep the parent record.
    increased = deepcopy(partial)
    increased.amplitude[1].lnP[k] = parent.lnP[k-1] + log(3.0)
    invalid = deepcopy(data)
    invalid.amplitude[1].lnP[k] = increased.amplitude[1].lnP[k]
    println((;
        k,
        event = event.sigma,
        incoming = exp(parent.lnP[k-1]),
        correct = exp(parent.lnP[k]),
        altered = exp(increased.amplitude[1].lnP[k]),
    ))
    e(t) = raycon_annulus_heating(mesh, problem, t; electron_species = 1, electron_power = 1)
    i(t) = raycon_annulus_ion_heating(
        mesh,
        units,
        problem,
        t;
        ion_species = 2,
        population = 1,
        ion_power = 1,
        deposition_scale = 1,
    )
    joint = (
        receivers = ((ray_species = 2,), (ray_species = 3,)),
        launch_power = Rational{BigInt}(1 // 4),
        calibration = 1,
    )
    j(t) = H._tah_joint_ion_ray_maps(mesh, problem, t, joint)
    for prepare in (e, i, j)
        @test prepare(data) !== nothing
        @test prepare(partial) !== nothing
        @test prepare(minimal) !== nothing
        @test_throws "split power" prepare(invalid)
        @test_throws "split power" prepare(increased)
    end
end
@testset "Partially supplied power histories" partial()
