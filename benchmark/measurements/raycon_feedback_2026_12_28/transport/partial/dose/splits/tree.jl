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

short(w) = (; w.sigma, w.y, w.dep, w.status)
function trial(fixed)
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
    c = event.conversion
    k = searchsortedfirst(root.sigma, event.sigma)
    transmitted = exp(first(leaf.lnP))
    @test transmitted > 0
    @test isapprox(
        BigFloat(transmitted),
        exp(BigFloat(root.lnP[k])) * exp(-2big(pi) * BigFloat(c.eta2));
        rtol = 1e-14,
    )
    @test isapprox(sum(w -> exp(last(w.lnP)) + sum(w.dep[:, end]), data.amplitude), 1; atol = 1e-12)
    partial = (; data..., amplitude = Any[root, short(leaf)])
    function direct(r)
        d = deepcopy(partial)
        w = last(d.amplitude)
        fill!(w.dep, 0)
        w.dep[1, end] = r * transmitted / 2
        w.dep[2, end] = r * transmitted / 2
        d
    end
    less = direct(0.75)
    full = direct(1.0)
    over = direct(1.25)
    control = (; over.rays, over.amplitude)
    unknown = (; over..., amplitude = Any[short(root), last(over.amplitude)])
    t = (event.sigma + last(leaf.sigma)) / 2
    sigma = [event.sigma, t, t, last(leaf.sigma)]
    y = hcat(collect(c.transmitted), collect(c.incoming), collect(c.converted), leaf.y[:, end])
    mid = (; b..., sigma, y)
    later(x) = t .+ (x .- event.sigma) ./ 2
    grand = (; b..., parent = 2, sigma = later(b.sigma))
    function cascade(post, child; unlogged = false)
        # Half was absorbed before the second split. Each later fraction
        # refers to a continuation of the *undamped* transmitted power.
        dep = zeros(3, 4)
        dep[1, 2:4] .= transmitted / 2
        dep[1, 4] += post * transmitted * abs2(c.beta)
        wave = (; sigma, y, dep, status = :end_of_span)
        final = (; sigma = later(leaf.sigma), leaf.y, dep = zero(leaf.dep), leaf.status)
        if unlogged
            final.dep[1, end] = child * transmitted * c.tau^2
        else
            final = (;
                final...,
                lnP = fill(first(leaf.lnP) - 2π * c.eta2 + log(child), length(leaf.sigma)),
            )
        end
        return (
            rays = [a, mid, grand],
            conversions = [event, (; event..., ray = 2, sigma = t)],
            amplitude = Any[root, wave, final],
        )
    end
    good = cascade(0.5, 0.5)
    both = cascade(0.5, 0.5; unlogged = true)
    child = cascade(0.4, 0.9)
    parent = cascade(0.9, 0.4)
    hidden = cascade(0.3, 0.95; unlogged = true)
    println((;
        event.sigma,
        transmitted,
        prior = sum(leaf.dep[:, end]),
        claimed = sum(last(over.amplitude).dep[:, end]),
        converted = abs2(c.beta),
        fraction = c.tau^2,
    ))
    for deposition in (:midpoint, :resolved)
        e, i, j = testers(deposition)
        println((;
            deposition,
            ordinary = Float64(e(partial).annulus_power),
            overdrawn_standalone = Float64(e(control).annulus_power),
            ion = Float64(i(control).annulus_power),
        ))
        for f in (e, i, j)
            for d in (data, partial, less, full, good, both, control, unknown)
                @test f(d) !== nothing
            end
            for (key, d) in (
                (:direct, over),
                (:logged_child, child),
                (:converted, parent),
                (:unlogged_child, hidden),
            )
                status = try
                    f(d)
                    "accepted"
                catch err
                    err isa ArgumentError || rethrow()
                    sprint(showerror, err)
                end
                println((; f, deposition, key, status))
                @test fixed ? occursin("power", status) : status == "accepted"
            end
        end
    end
    for (name, d) in ((:native, data), (:partial, partial), (:split, both))
        H._tah_ray_conversion_tree(d.rays, d.conversions, d.amplitude)
        for sample = 1:5
            cost = @timed for _ = 1:1024
                H._tah_ray_conversion_tree(d.rays, d.conversions, d.amplitude)
            end
            println((; name, sample, cost.time, cost.bytes, cost.gctime, rss = Int(Sys.maxrss())))
        end
    end
    flush(stdout)
end
@testset "Missing log powers after an absolute split" trial(
    isdefined(H, :_tah_ray_unlogged_remainder),
)
