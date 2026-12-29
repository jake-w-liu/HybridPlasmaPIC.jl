using Test, HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
include(joinpath(pwd(), "test/models/support/heated_annulus.jl"))
@show VERSION pathof(H) Threads.nthreads()
function truncated()
    prob = H.Raycon.cmod_parameters(; model = :cld3x3)
    prob.t0 .= (1.1, 0.0, 0.0)
    units = PlasmaUnits(1e20, 1.0, prob.cnst.mp, prob.cnst.e, 4e-7 * pi, prob.cnst.c)
    di = inertial_length(units)
    shape = (R0 = 0.67 / di, r_inner = 0.04 / di, r_outer = 0.14 / di)
    mesh = ToroidalAnnulusGrid((3, 5, 3); shape..., T = Float64)
    data = H.Raycon.trace_rays(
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
    @assert length(data.rays) == 2
    main, child = data.amplitude
    @show main.dep[:, end] child.dep[:, end] child.status size(child.y)
    function compact(n; state = :absorbed, log = false, events = true)
        ix = 1:n
        h = (; sigma = child.sigma[ix], y = child.y[:, ix], dep = child.dep[:, ix], status = state)
        log && (h = merge(h, (; lnP = child.lnP[ix])))
        linked = (; data.rays, amplitude = Any[main, h])
        return events ? merge(linked, (; data.conversions)) : linked
    end
    for deposition in (:midpoint, :resolved)
        heat(t) = raycon_annulus_heating(
            mesh,
            prob,
            t;
            electron_species = 1,
            electron_power = 1,
            deposition,
        )
        original = heat(data)
        @show deposition Float64(original.annulus_power)
        for events in (false, true),
            (n, log, state) in (
                (1, true, :absorbed),
                (1, false, :end_of_span),
                (1, false, :absorbed),
                (length(child.sigma), false, child.status),
            )

            t = compact(n; log, events, state)
            try
                h = heat(t)
                @show events n log state :accepted Float64(h.annulus_power) Float64(
                    sum(abs, h.density - original.density),
                )
            catch e
                @show events n log state e
            end
        end
    end
end
function material(T)
    m = ring(T)
    prob = H.Raycon.cmod_parameters()
    t = nextfloat(zero(T))
    a = (;
        status = :end_of_span,
        sigma = [0.0, 1.0],
        y = [2.3 2.4; 0.0 0.0; 0.0 0.0; 0.0 0.0],
        dep = [0.0 0.1; 0.0 0.0; 0.0 0.0],
    )
    traced = (; rays = [(; a.status)], amplitude = [a])
    for multiple in (1, 3, 4)
        rf_heating = raycon_annulus_heating(
            m,
            prob,
            traced;
            electron_species = 1,
            electron_power = 1,
            power_envelope = (times = (zero(T), multiple * t), gains = (1, 1)),
        )
        run = annulus(T; rf_heating, particle_boundary = :specular)
        h = raycon_annulus_timestep(first(run), T(1 / 1024))
        @show T multiple h / t
        for use in unique((h, 2t))
            try
                step!(run..., use)
                @show :success use / t Q(
                    toroidal_annulus_diagnostics(run...).rf_heating.cumulative_work,
                ) / Q(t)
                break
            catch e
                @show use / t e
            end
        end
    end
    rf_heating = raycon_annulus_heating(m, prob, traced; electron_species = 1, electron_power = 1)
    mk() = annulus(T; rf_heating, particle_boundary = :specular)
    run = mk()
    for j = 1:3
        step!(run..., T(1 / 1024))
    end
    saved = H._checkpoint_state(run...)
    @show keys(saved)
    for k = 1:2
        dest = mk()
        try
            H._restore_checkpoint_state!(
                dest...,
                merge(deepcopy(saved), (; rf_elapsed = saved.rf_elapsed + k * Q(t))),
            )
            @show k :accepted (
                toroidal_annulus_diagnostics(dest...).rf_heating.cumulative_work - saved.rf_elapsed
            ) / Q(t)
        catch e
            @show k e
        end
    end
end
truncated()
material(Float32)
material(Float64)
module Ion
include("ionprobe.jl")
end
