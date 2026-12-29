using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
const R = H.Raycon
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == 1 &&
        BLAS.get_num_threads() == 1 &&
        startswith(pathof(H), pwd())
@show VERSION pathof(H) BLAS.get_num_threads() Threads.nthreads()
function zero_power_split()
    prob = R.cmod_parameters(; model = :cld3x3)
    prob.t0 .= (1.1, 0, 0)
    cn = prob.cnst
    units = PlasmaUnits(1e20, 1.0, cn.mp, cn.e, 4e-7pi, cn.c)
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
        prob;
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
    event = only(data.conversions)
    k = searchsortedfirst(parent.sigma, event.sigma)
    @test parent.sigma[k] == parent.sigma[k+1] == event.sigma
    @test child.dep[1, end] > 0
    @test data.rays[1].status == data.rays[2].status == :end_of_span
    extinct = deepcopy(parent)
    extinct.lnP[k:end] .= -Inf
    extinct.dep[:, k:end] .= extinct.dep[:, k]
    zero_child = deepcopy(child)
    fill!(zero_child.lnP, -Inf)
    fill!(zero_child.dep, 0)
    trace(a, b) = (; data..., amplitude = Any[a, b])
    legitimate = trace(extinct, zero_child)
    no_power = trace(extinct, omit(zero_child))
    impossible = trace(extinct, omit(child))
    powered = trace(parent, omit(child))
    empty_child = (; omit(zero_child)..., status = :end_of_span)
    reboiled = trace(extinct, omit(child))
    event2 = (; event..., ray = 2, sigma = (event.sigma + last(child.sigma)) / 2)
    # Build a second generation using a copy of the validated conversion. Reset
    # the dose at each launch. The middle branch has no dose and no power log.
    childtimes = [event.sigma, event2.sigma, event2.sigma, last(child.sigma)]
    c = event.conversion
    branch =
        hcat(collect(c.transmitted), collect(c.incoming), collect(c.converted), child.y[:, end])
    midray = (; data.rays[2]..., sigma = childtimes, y = branch)
    midwave = (; sigma = childtimes, y = branch, dep = zeros(3, 4), status = :end_of_span)
    adjusted(t) = event2.sigma .+ (t .- event.sigma) ./ 2
    lastray = (; data.rays[2]..., sigma = adjusted(data.rays[2].sigma), parent = 2)
    nested(a, b) = (
        rays = [data.rays[1], midray, lastray],
        conversions = [event, event2],
        amplitude = Any[a, midwave, (; b..., sigma = adjusted(b.sigma))],
    )
    println((;
        event = event.sigma,
        incident = exp(extinct.lnP[k]),
        converted = exp(extinct.lnP[k+1]),
        child_absorption = child.dep[1, end],
    ))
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
    println((;
        zero_child_work = Float64(e(legitimate).annulus_power),
        omitted_log_valid = Float64(e(no_power).annulus_power),
    ))
    try
        println((; impossible_work = Float64(e(impossible).annulus_power)))
    catch err
        println(sprint(showerror, err))
    end
    function forged(eta2, tau, beta)
        cv = R.RayconConversion(
            c.saddle,
            c.incoming,
            c.converted,
            c.transmitted,
            eta2,
            tau,
            beta,
            c.eta2_estimate,
            true,
            true,
            true,
            c.gdalf,
            c.gdlam,
        )
        malformed = deepcopy(data)
        malformed.conversions[1] = (; event..., conversion = cv)
        malformed.amplitude[1].lnP[k+1] = parent.lnP[k] + log(abs2(cv.beta))
        malformed.amplitude[2].lnP[1] = parent.lnP[k] - 2π * cv.eta2
        return malformed
    end
    forged_beta = forged(c.eta2, c.tau, 2c.beta)
    forged_eta = forged(-c.eta2, c.tau, c.beta)
    forged_tau = forged(c.eta2, NaN, c.beta)
    for wrong in (forged_beta, forged_eta, forged_tau)
        cv = only(wrong.conversions).conversion
        ratio =
            (exp(wrong.amplitude[1].lnP[k+1]) + exp(first(wrong.amplitude[2].lnP))) /
            exp(parent.lnP[k])
        println((;
            eta2 = cv.eta2,
            tau = cv.tau,
            beta2 = abs2(cv.beta),
            outgoing_over_incoming = ratio,
        ))
    end
    for trace in (data, powered, no_power)
        H._tah_ray_conversion_tree(trace.rays, trace.conversions, trace.amplitude)
        shape = hasproperty(trace.amplitude[2], :lnP) ? :complete : :partial
        sample = @timed for _ = 1:1024
            H._tah_ray_conversion_tree(trace.rays, trace.conversions, trace.amplitude)
        end
        println((;
            check = :conversion_storage,
            shape,
            sample.time,
            sample.bytes,
            high_water = Sys.maxrss(),
        ))
    end
    for prepare in (e, i, j)
        @test prepare(data) !== nothing
        @test_throws ArgumentError prepare(forged_beta)
        @test_throws ArgumentError prepare(forged_eta)
        @test_throws ArgumentError prepare(forged_tau)
        @test prepare(powered) !== nothing
        @test prepare(legitimate) !== nothing
        @test prepare(no_power) !== nothing
        @test prepare(nested(extinct, omit(zero_child))) !== nothing
        @test prepare(nested(parent, omit(child))) !== nothing
        @test_throws "split power" prepare(trace(extinct, child))
        @test_throws "split power" prepare(impossible)
        @test_throws "split power" prepare(nested(extinct, omit(child)))
        @test_throws "split power" prepare(nested(extinct, child))
    end
end
@testset "A transmitted branch cannot acquire power from an extinguished parent" zero_power_split()
