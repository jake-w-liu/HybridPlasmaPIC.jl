using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const R = H.Raycon
@assert VERSION == v"1.13.5" &&
        startswith(pathof(H), pwd()) &&
        Threads.nthreads() == BLAS.get_num_threads() == 1
const p = R.cmod_parameters(; model = :cld3x3)
p.t0 .= (1.1, 0.0, 0.0)
const units = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7pi, p.cnst.c)
const di = inertial_length(units)
const m = ToroidalAnnulusGrid(
    (3, 5, 3);
    R0 = 0.67 / di,
    r_inner = 0.04 / di,
    r_outer = 0.14 / di,
    T = Float64,
)
const joint = (
    receivers = ((ray_species = 2,), (ray_species = 3,)),
    launch_power = Rational{BigInt}(1 // 4),
    calibration = 1,
)
e(d) = raycon_annulus_heating(m, p, d; electron_species = 1, electron_power = 1)
i(d) = raycon_annulus_ion_heating(
    m,
    units,
    p,
    d;
    ion_species = 2,
    population = 1,
    ion_power = 1,
    deposition_scale = 1,
)
j(d) = H._tah_joint_ion_ray_maps(m, p, d, joint)
function probe()
    tr = R.trace_rays(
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
    root, child = tr.amplitude
    a, b = tr.rays
    t = only(tr.conversions).sigma
    incident = root.lnP[searchsortedfirst(root.sigma, t)]
    noevents = (rays = tr.rays, amplitude = tr.amplitude)
    altered = deepcopy(noevents)
    altered.amplitude[2].lnP[1] = incident + log(3.0)
    earlier = deepcopy(noevents)
    earlier.amplitude[2].sigma[1] = earlier.rays[2].sigma[1] = -1e-5
    # Omit only the intervening history, keep its child parent index.
    times = [t, t + 1e-4, last(b.sigma)]
    mid = (; b..., sigma = times, y = b.y[:, 1:3])
    wave = (; mid..., dep = zeros(3, 3))
    function nested(logpower)
        r = (; b..., sigma = copy(b.sigma), parent = 2)
        w = (;
            child...,
            sigma = copy(child.sigma),
            lnP = fill(logpower, length(child.sigma)),
            dep = zero(child.dep),
        )
        r.sigma[1] = w.sigma[1] = times[2]
        r.sigma[2:end] .= range(times[2] + 1e-7, last(b.sigma), length = length(r.sigma) - 1)
        w.sigma[2:end] .= range(times[2] + 1e-7, last(b.sigma), length = length(w.sigma) - 1)
        return (rays = [a, mid, r], amplitude = Any[root, wave, w])
    end
    @show incident exp(incident) exp(first(altered.amplitude[2].lnP)) first(
        earlier.amplitude[2].sigma,
    )
    for (name, record, expect) in (
        (:valid, noevents, true),
        (:earlier, earlier, false),
        (:altered, altered, false),
        (:ok_nested, nested(incident - 2), true),
        (:inflated_nested, nested(incident + log(3)), false),
    )
        if isdefined(Main, :AuditLineage)
            old = Main.AuditLineage.Pinned._tah_ray_absorption_paths(record, 3)
            @test length(collect(old)) == length(record.amplitude)
        end
        for f in (e, i, j)
            result = try
                f(record)
                "accepted"
            catch err
                err isa ArgumentError || rethrow()
                sprint(showerror, err)
            end
            @show name f result expect
            @test (result == "accepted") == expect
        end
    end
    flush(stdout)
end
@testset "Parent only" probe()
