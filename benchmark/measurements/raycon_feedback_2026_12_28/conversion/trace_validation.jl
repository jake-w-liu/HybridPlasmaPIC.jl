using HybridPlasmaPIC
using Test
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
const p = R.cmod_parameters(model = :cld3x3)
const units = PlasmaUnits(1e20, 7.9, p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
const di = inertial_length(units)
const launch = (
    s = 0.4,
    theta = 0.001,
    kr = -31.5di,
    kz = 0.0,
    amplitude = true,
    max_conversions = 1,
    sigma_span = 0.02,
)
const mesh = ToroidalAnnulusGrid(
    (3, 5, 3);
    R0 = 0.67 / di,
    r_inner = 0.04 / di,
    r_outer = 0.14 / di,
    T = Float64,
)
const receivers = ((ray_species = 2,), (ray_species = 3,))
const joint = (; receivers, launch_power = Q(1), calibration = Q(1 // 2))
function prepare(t, mode; deposition = :midpoint)
    if mode == :electron
        heat = raycon_annulus_heating(
            mesh,
            p,
            t;
            electron_species = 1,
            electron_power = 1.0,
            deposition,
        )
        return Float64(heat.annulus_power)
    elseif mode == :ion
        heat = raycon_annulus_ion_heating(
            mesh,
            units,
            p,
            t;
            ion_species = 2,
            population = 1,
            ion_power = 1.0,
            deposition_scale = 0.5,
            deposition,
        )
        return Float64(heat.annulus_power + heat.outside_power)
    else
        _, ledger = H._tah_joint_ion_ray_maps(mesh, p, t, joint, deposition)
        return Float64(ledger.other)
    end
end
function showrun(trace)
    for (k, (a, r)) in enumerate(zip(trace.amplitude, trace.rays))
        println(
            "ray $k parent ",
            r.parent,
            " geom ",
            r.status,
            " amp ",
            a.status,
            " span ",
            extrema(r.sigma),
            " amp ",
            isempty(a.sigma) ? "empty" : string(extrema(a.sigma)),
            " dep ",
            isempty(a.dep) ? "--" : string(a.dep[:, end]),
        )
    end
end
function cases()
    println("Julia ", VERSION, " ", pathof(H), " di=", di)
    for temperature in ((1.1, 0.0, 0.0), (1.1, 0.001, 0.001), (1.1, 0.1, 0.1), (3.0, 3.0, 3.0))
        p.t0 .= temperature
        trace = R.trace_rays(units, p; launch...)
        println("T=", temperature)
        showrun(trace)
        filtered = (; trace..., rays = trace.rays[1:1], amplitude = trace.amplitude[1:1])
        duplicate = (;
            trace...,
            rays = [trace.rays; trace.rays[end]],
            amplitude = [trace.amplitude; trace.amplitude[end]],
        )
        orphan = deepcopy(trace)
        orphan.rays[2] = (; orphan.rays[2]..., parent = 2)
        swapped = (; trace..., amplitude = reverse(trace.amplitude))
        invalid_time = deepcopy(trace)
        invalid_time.conversions[1] = (; invalid_time.conversions[1]..., sigma = NaN)
        for mode in (:electron, :ion, :joint)
            print(mode, " ")
            for (label, data) in (
                (:full, trace),
                (:missing, filtered),
                (:duplicate, duplicate),
                (:orphan, orphan),
                (:swapped, swapped),
                (:badtime, invalid_time),
            )
                try
                    x = prepare(data, mode)
                    print(label, " accepted ", x, " ")
                catch err
                    err isa ArgumentError || rethrow()
                    print(label, " refused ", err, " ")
                end
            end
            println()
        end
    end
end
cases()
function zerosource()
    y = [0.75/di 0.76/di; 0.0 0.0; 0.0 0.0; 0.0 0.0]
    dep = [0.0 0.25; 0.0 0.125; 0.0 0.0625]
    sham = (;
        y,
        sigma = [0.0, 1.0],
        dep,
        lnP = [-Inf, -Inf],
        lnE2 = [-Inf, -Inf],
        status = :end_of_span,
    )
    for mode in (:electron, :ion, :joint)
        try
            result = prepare((; rays = [(; status = :end_of_span)], amplitude = [sham]), mode)
            println("zero wave ", mode, " accepted ", result)
        catch e
            println("zero wave ", mode, " refused ", e)
        end
    end
end
zerosource()
