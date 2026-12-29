using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const R = H.Raycon
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == 1 &&
        BLAS.get_num_threads() == 1 &&
        startswith(pathof(H), pwd())
function parent_without_tree()
    prob = R.cmod_parameters()
    c = prob.cnst
    units = PlasmaUnits(1e20, 1.0, c.mp, c.e, 4e-7pi, c.c)
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = Float64)
    e(t) = raycon_annulus_heating(mesh, prob, t; electron_species = 1, electron_power = 1)
    i(t) = raycon_annulus_ion_heating(
        mesh,
        units,
        prob,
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
    j(t) = H._tah_joint_ion_ray_maps(mesh, prob, t, joint)
    geometry(parent, times, r) = (
        parent = parent,
        sigma = times,
        y = repeat([r, 0.0, 0.0, 0.0], 1, length(times)),
        status = :end_of_span,
    )
    root = geometry(0, [0.0, 1.0, 2.0, 3.0], 2.3)
    stopped = (;
        root...,
        lnP = [0.0, -Inf, -Inf, -Inf],
        dep = [0.0 0.1 0.1 0.1; 0.0 0.2 0.2 0.2; 0.0 0.0 0.0 0.0],
    )
    child = geometry(1, [2.0, 3.0], 2.8)
    powered = (; child..., dep = [0.0 0.2; 0.0 0.3; 0.0 0.0])
    dark = (; powered..., dep = zeros(3, 2))
    pair(wave) = (rays = [root, child], amplitude = Any[stopped, wave])
    grand = geometry(2, [2.5, 3.0], 2.8)
    nested(wave) = (
        rays = [root, child, grand],
        amplitude = Any[stopped, dark, (; wave..., sigma = grand.sigma)],
    )
    early = geometry(1, [0.5, 3.0], 2.8)
    ok = (rays = [root, early], amplitude = Any[stopped, (; powered..., sigma = early.sigma)])
    # A zero converted continuation is distinct from a zero incident wave.
    splitroot = geometry(0, [0.0, 1.0, 2.0, 2.0, 3.0], 2.3)
    splitwave =
        (; splitroot..., lnP = [0.0, -0.1, -0.4, -Inf, -Inf], dep = stopped.dep[:, [1, 2, 3, 3, 4]])
    launched = (rays = [splitroot, child], amplitude = Any[splitwave, powered])
    println((;
        unpowered = Float64(e(pair(dark)).annulus_power),
        early = Float64(e(ok).annulus_power),
    ))
    try
        println((; revived = Float64(e(pair(powered)).annulus_power)))
    catch err
        println(sprint(showerror, err))
    end
    for prepare in (e, i, j)
        @test prepare(pair(dark)) !== nothing
        @test prepare(nested(dark)) !== nothing
        @test prepare(ok) !== nothing
        @test prepare(launched) !== nothing
        @test_throws ArgumentError prepare(pair(powered))
        @test_throws ArgumentError prepare(pair((; dark..., lnP = [-3.0, -4.0])))
        @test_throws ArgumentError prepare(nested(powered))
        @test_throws ArgumentError prepare(nested((; dark..., lnP = [-3.0, -4.0])))
    end
end
@testset "Recorded lineage without conversion records" parent_without_tree()
