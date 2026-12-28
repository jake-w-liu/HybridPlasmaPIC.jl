using HybridPlasmaPIC
const H = HybridPlasmaPIC
const R = H.Raycon
println((VERSION, Threads.nthreads(), H, Base.active_project(), pathof(H)))
function prepare(full = true)
    p = R.cmod_parameters(model = :cld3x3)
    p.t0 .= (1.1, 0, 0)
    u = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
    di = inertial_length(u)
    m = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        T = Float64,
    )
    data = R.trace_rays(
        u,
        p;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        amplitude = true,
        sigma_span = 0.02,
        max_conversions = full ? 1 : 0,
    )
    return p, u, m, data
end
function flip(data, row, n)
    d = deepcopy(data)
    a = d.amplitude[row]
    d.amplitude[row] = (;
        a...,
        sigma = a.sigma[1:n],
        y = a.y[:, 1:n],
        W = a.W[:, 1:n],
        lnE2 = a.lnE2[1:n],
        lnP = a.lnP[1:n],
        phase = a.phase[1:n],
        dep = a.dep[:, 1:n],
        inkspace = a.inkspace[1:n],
        nmaslov = count(!iszero, diff(a.inkspace[1:n])),
    )
    return d
end
function run(full)
    p, u, m, data = prepare(full)
    for (r, a) in zip(data.rays, data.amplitude)
        println((
            r.parent,
            r.status,
            length(r.sigma),
            extrema(r.sigma),
            a.status,
            length(a.sigma),
            extrema(a.sigma),
            a.lnP[1],
            a.lnP[end],
            a.dep[:, end],
        ))
    end
    source(tr) = raycon_annulus_heating(m, p, tr; electron_species = 1, electron_power = 1)
    ion(tr) = raycon_annulus_ion_heating(
        m,
        u,
        p,
        tr;
        ion_species = 2,
        population = 1,
        ion_power = 1,
        deposition_scale = 1,
    )
    function trial(name, tr)
        try
            println((name, Float64(source(tr).annulus_power), Float64(ion(tr).annulus_power)))
        catch err
            println((name, err))
        end
    end
    trial("clean", data)
    trial("truncated", flip(data, length(data.rays), full ? 1 : 3))
    if full
        k = searchsortedfirst(data.amplitude[1].sigma, only(data.conversions).sigma)
        println((
            :incoming,
            extrema(data.amplitude[1].sigma[(k-1):(k+1)]),
            data.amplitude[1].lnP[(k-1):(k+1)],
            only(data.conversions).conversion.eta2,
        ))
        lost = deepcopy(data)
        resize!(lost.rays, 1)
        resize!(lost.amplitude, 1)
        empty!(lost.conversions)
        trial("lost split and event", lost)
        bad = deepcopy(data)
        a = bad.amplitude[2]
        a.lnP[1] += 1.0
        trial("child starts stronger", bad)
        bad = deepcopy(data)
        a = bad.amplitude[1]
        a.lnP[k:end] .= -Inf
        a.dep[:, k:end] .= a.dep[:, k]
        trial("child after extinction", bad)
        bad = deepcopy(data)
        a = bad.amplitude[2]
        bad.amplitude[2] = (;
            a...,
            sigma = Float64[],
            y = zeros(4, 0),
            W = zeros(3, 0),
            lnE2 = Float64[],
            lnP = Float64[],
            phase = Float64[],
            dep = zeros(3, 0),
            inkspace = Bool[],
            nmaslov = 0,
            status = :parent_absorbed,
        )
        bad.amplitude[1] = (; bad.amplitude[1]..., status = :absorbed)
        trial("child dropped before parent absorption", bad)
    end
end
run(true);
run(false);
