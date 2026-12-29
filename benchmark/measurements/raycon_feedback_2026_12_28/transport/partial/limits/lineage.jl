using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const R = H.Raycon
@assert VERSION == v"1.13.5" &&
        startswith(pathof(H), pwd()) &&
        Threads.nthreads() == BLAS.get_num_threads() == 1
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads()
const Q = Rational{BigInt}
const p = R.cmod_parameters(; model = :cld3x3)
p.t0 .= (1.1, 0.0, 0.0)
const units = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7pi, p.cnst.c)
const di = inertial_length(units)
const mesh = ToroidalAnnulusGrid(
    (3, 5, 3);
    R0 = 0.67 / di,
    r_inner = 0.04 / di,
    r_outer = 0.14 / di,
    T = Float64,
)
const jsource = (
    receivers = ((ray_species = 2,), (ray_species = 3,)),
    launch_power = Q(1 // 4),
    calibration = 1,
)
function testers(deposition)
    e(t) = raycon_annulus_heating(mesh, p, t; electron_species = 1, electron_power = 1, deposition)
    i(t) = raycon_annulus_ion_heating(
        mesh,
        units,
        p,
        t;
        ion_species = 2,
        population = 1,
        ion_power = 1,
        deposition_scale = 1,
        deposition,
    )
    j(t) = H._tah_joint_ion_ray_maps(mesh, p, t, jsource, deposition)
    return (e, i, j)
end
function experiment()
    data = R.trace_rays(
        units,
        p;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        amplitude = true,
        sigma_span = 0.02,
        max_conversions = 1,
    )
    event = only(data.conversions)
    root, leaf = data.amplitude
    a, b = data.rays
    k = searchsortedfirst(root.sigma, event.sigma)
    @test k > 2 && root.sigma[k] == root.sigma[k+1] && leaf.dep[1, end] > 0
    @test isapprox(sum(w -> exp(last(w.lnP)) + sum(w.dep[:, end]), data.amplitude), 1; atol = 1e-12)
    # Missing optional geometric child arrays cannot change the known birth time.
    post = (;
        sigma = root.sigma[1:k-1],
        y = root.y[:, 1:k-1],
        dep = root.dep[:, 1:k-1],
        status = :absorbed,
        lnP = root.lnP[1:k-1],
    )
    post.lnP[end] = -42.0
    born(birth, geometric) =
        (rays = Any[a, geometric ? b : (; b.parent, b.status)], amplitude = Any[post, birth])
    late = born(leaf, false)
    complete = born(leaf, true)
    early = born(
        (;
            leaf...,
            sigma = collect(range(post.sigma[2], last(leaf.sigma), length = length(leaf.sigma))),
        ),
        false,
    )
    onlyroot = (rays = [a], amplitude = [post])
    # Branch starts after a finite attenuation. Omission of the intermediate log can
    # conceal losses, but cannot justify a gain above the no-loss cascade.
    cv = event.conversion
    t = (event.sigma + last(leaf.sigma)) / 2
    t2 = [event.sigma, t, t, last(leaf.sigma)]
    upper = first(leaf.lnP) - 2pi * cv.eta2
    y = hcat(collect(cv.transmitted), collect(cv.incoming), collect(cv.converted), leaf.y[:, end])
    mid = (; sigma = t2, y, dep = zeros(3, 4), status = :end_of_span)
    midr = (; b..., sigma = t2, y)
    adjust(x) = t .+ (x .- event.sigma) ./ 2
    grandr = (; b..., parent = 2, sigma = adjust(b.sigma))
    function cascade(logpower)
        lastwave = (; leaf..., sigma = adjust(leaf.sigma), lnP = fill(logpower, length(leaf.sigma)))
        return (
            rays = [a, midr, grandr],
            conversions = [event, (; event..., ray = 2, sigma = t)],
            amplitude = Any[root, mid, lastwave],
        )
    end
    # Retain the constant-power cascade with positive absorption as a
    # negative control. A damped grandchild inherits the split fraction
    # of each dose and the corresponding log-power offset.
    undamped = cascade(upper)
    @test sum(last(undamped.amplitude).dep[:, end]) > 0
    normal = deepcopy(undamped)
    descendant = last(normal.amplitude)
    descendant.lnP .= leaf.lnP .- 2pi * cv.eta2
    descendant.dep .*= exp(-2pi * cv.eta2)
    lossless = deepcopy(undamped)
    fill!(last(lossless.amplitude).dep, 0)
    inflated = cascade(upper + log(3))
    @show event.sigma post.sigma[end] leaf.dep[1, end] upper exp(
        first(last(inflated.amplitude).lnP),
    ) exp(root.lnP[k])
    for deposition in (:midpoint, :resolved)
        preps = testers(deposition)
        e = first(preps)
        @show deposition Float64(e(onlyroot).annulus_power)
        try
            @show Float64(e(late).annulus_power)
        catch err
            @show err
        end
        for f in preps
            @test f(data) !== nothing
            @test f(early) !== nothing
            @test f(normal) !== nothing
            @test f(lossless) !== nothing
            @test_throws "segment tube power loss" f(undamped)
            @test_throws "after parent absorption" f(complete)
            @test_throws "after parent absorption" f(late)
            @test_throws "split power" f(inflated)
        end
    end
    for d in (normal, data)
        H._tah_ray_conversion_tree(d.rays, d.conversions, d.amplitude)
        test = @timed for _ = 1:1024
            H._tah_ray_conversion_tree(d.rays, d.conversions, d.amplitude)
        end
        @show length(d.rays) test.time test.bytes Sys.maxrss()
    end
end
@testset "Chronology and finite descendants" experiment()
