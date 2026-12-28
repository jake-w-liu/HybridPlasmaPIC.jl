using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const R = H.Raycon
function scan(model, m)
    p = R.cmod_parameters(; model, kphi = 0.0)
    field = (:cnst, :eq, :amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb, :model, :kphi)
    p = R.RayconProblem(; (i => getproperty(p, i) for i in field)..., freq = 62e6)
    p.t0[1] = 10.0
    u = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
    di = inertial_length(u)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        T = Float64,
    )
    function slope(s)
        start = R.launch_ray(p; s, theta = 0.0, kr = -31.5, kz = 0.0, m)
        monitor = Ref((0.0, 0.0))
        R._monitored_rhs(p, start, monitor)
        return last(monitor[])
    end
    a = 0.489
    b = 0.515
    if !(slope(a) > 0 > slope(b))
        @show model m slope(a) slope(b)
        return false
    end
    for _ = 1:40
        t = (a + b) / 2
        if slope(t) < 0
            b = t
        else
            a = t
        end
    end
    @show model m b
    hit = Set{Int}()
    for i = 1:96
        s = b + 1e-7i
        kw = (;
            s,
            m,
            theta = 0.0,
            kr = -31.5di,
            kz = 0.0,
            amplitude = true,
            W0 = di^2 .* [5000.0 0.0; 0.0 5000.0],
            sigma_span = 0.016,
            max_conversions = 1,
        )
        result = R.trace_rays(u, p; kw...)
        if length(result.conversions) != 1 ||
           any(a -> a.status != :end_of_span, vcat(result.rays, result.amplitude))
            if i == 1
                @show length(result.conversions) map(q -> q.status, result.amplitude)
            end
            i >= 5 && isempty(hit) && return false
            continue
        end
        w = result.amplitude[1]
        ev = only(result.conversions)
        j = findfirst(
            j -> w.sigma[j] == ev.sigma && w.inkspace[j] == false && j > 1,
            eachindex(w.sigma),
        )
        dt = Int((ev.sigma - w.sigma[j-1]) / eps(ev.sigma))
        loss = sum(a -> a.dep[:, end], result.amplitude)
        if i == 1
            @show ev.sigma loss ev.conversion.tau
        end
        if !(dt in hit) && dt != 0
            try
                heat = raycon_annulus_heating(
                    mesh,
                    p,
                    result;
                    electron_species = 1,
                    electron_power = 1.0,
                )
                @show heat.annulus_power
            catch e
                @show model m s i ev.sigma j dt loss e w.sigma[j-1:j] w.inkspace[j-1:j] w.nmaslov sum(
                    a -> exp(last(a.lnP)) + sum(a.dep[:, end]),
                    result.amplitude,
                )
            end
            push!(hit, dt)
            flush(stdout)
            !iszero(loss) && length(hit) == 2 && return true
        end
    end
    return false
end
for model in (:cld2x2, :cld3x3), m in (0.5, 0.4, 0.6)
    try
        scan(model, m) && break
    catch err
        @show model m err
    end
end
