using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test
BLAS.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(HybridPlasmaPIC)
flush(stdout)
const R = HybridPlasmaPIC.Raycon
const H = HybridPlasmaPIC
const p = cmod_parameters()
const u = cmod_units()
const k = (; s = 0.4, theta = 0.001, kr = -31.5, kz = 0.0)
const y = launch_ray(p; k...)
function check()
    event = integrate_ray(p, y, 0, 2e-2)
    for T in (Float64, Float32, BigFloat)
        try
            r = analyze_conversion(p, T.(event.y[:, end]), T.(event.zdot), T.(event.zddot))
            @show T is_valid(r) r.eta2
        catch e
            @show T typeof(e)
            showerror(stdout, e)
            println()
        end
    end
    flat = R.RayconProblem(;
        p.eq,
        p.amass,
        p.acharge,
        p.n0,
        p.nb,
        p.t0,
        p.tb,
        p.freq,
        p.kphi,
        na = zeros(3),
        ta = zeros(3),
    )
    label(y) = solovev_flux(p.eq, hypot(y[1] - p.eq.r0, y[2]), atan(-y[2], y[1] - p.eq.r0)).sflx
    for s in (0.4, 0.8, 0.97, 0.999), theta in (0.2, 1.8, 2.2, 3.0, 4.5)
        try
            f = launch_ray(flat; k..., s, theta)
            r = integrate_ray(flat, f, 0, 1e-2; detect_conversion = false)
            if maximum(label, eachcol(r.y)) > 1
                @show s theta r.status maximum(label, eachcol(r.y))
            end
        catch e
            @show s theta typeof(e)
        end
    end
    for mi in (1.67262192369e-27, 1.67262192595e-27)
        c = p.cnst
        units = PlasmaUnits(1e20, 7.9, mi, c.e, 4e-7 * pi, c.c)
        di = inertial_length(units)
        prob = R.RayconProblem(
            units;
            r0 = p.eq.r0 / di,
            p.eq.iaspr,
            p.eq.elong,
            p.eq.q0,
            p.amass,
            p.acharge,
            n0 = p.n0 ./ units.n0,
            p.na,
            p.nb,
            p.ta,
            p.tb,
            p.t0,
            omega = p.omega / gyrofrequency(units),
            kphi = p.kphi * di,
            cnst = c,
        )
        @show mi prob.amass H._tah_raycon_ion_species(Float64, units, prob, 3)
        mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 2.0, r_inner = 0.25, r_outer = 0.5)
        pos = [2.3 2.3; 0.0 0.0; 0.0 0.0; 0.0 0.0]
        record = (
            rays = [(; status = :end_of_span)],
            amplitude = [(;
                status = :end_of_span,
                dep = [0.0 0.0; 0.0 0.0; 0.0 0.5],
                sigma = [0.0, 1.0],
                y = pos,
            )],
        )
        heat = raycon_annulus_ion_heating(
            mesh,
            units,
            prob,
            record;
            ion_species = 3,
            population = 1,
            ion_power = 1.0,
            deposition_scale = 1.0,
        )
        ions = ParticleSet{3,Float64}(30; q = 2, m = 3)
        load_toroidal_annulus_cold!(ions, mesh; number_density = 1.0, velocity = (0.0, 0.0, 0.0))
        beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 0.5)
        try
            st = ToroidalAnnulusHybridPIC(
                mesh,
                [ions];
                beta0,
                pe0 = fill(0.125, mesh.n...),
                ion_rf_heating = heat,
            )
            @show st.ion_rf_heating.mass
        catch e
            showerror(stdout, e)
            println()
        end
    end
end
check()
