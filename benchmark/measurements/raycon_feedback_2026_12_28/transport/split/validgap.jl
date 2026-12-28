using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const R = H.Raycon
function scan(model)
    p = R.cmod_parameters(; model, kphi = 0.0)
    k = (:cnst, :eq, :amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb, :model, :kphi)
    p = R.RayconProblem(; (i => getproperty(p, i) for i in k)..., freq = 62e6)
    u = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
    di = inertial_length(u)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        T = Float64,
    )
    surface =
        ((model === :cld2x2 ? 0.77025483089078 : 0.77057669416311)^2 - 0.67^2) / (2 * 0.67 * 0.22)
    hi = lo = exact = unc = 0
    for i = 1:128
        s = surface + 1e-7 * i
        t = R.trace_rays(
            u,
            p;
            s,
            theta = 0.0,
            kr = -31.5di,
            kz = 0.0,
            amplitude = true,
            W0 = di^2 .* [5000.0 0.0; 0.0 5000.0],
            sigma_span = 1e-4,
            max_conversions = 1,
        )
        if length(t.conversions) != 1 ||
           any(a -> a.status != :end_of_span, vcat(t.rays, t.amplitude))
            unc += 1
            continue
        end
        cv = only(t.conversions)
        w = t.amplitude[1]
        k = findfirst(
            j ->
                ntuple(d -> w.y[d, j], 4) == cv.conversion.converted &&
                    w.sigma[j] == cv.sigma &&
                    w.lnP[j] == log(abs2(cv.conversion.beta)),
            eachindex(w.sigma),
        )
        k === nothing && error("missing split")
        dt = (cv.sigma - w.sigma[k-1]) / eps(cv.sigma)
        if dt == 0
            exact += 1
        elseif dt > 0
            lo += 1
        else
            hi += 1
        end
        try
            h = raycon_annulus_ion_heating(
                mesh,
                u,
                p,
                t;
                ion_species = 2,
                population = 1,
                ion_power = 1.0,
                deposition_scale = 1.0,
            )
            @test iszero(h.annulus_power)
        catch e
            "fixed" in ARGS && rethrow()
            if dt != 0 || unc < 2
                @show model i s cv.sigma k w.sigma[(k-2):(k+1)] w.inkspace[(k-2):(k+1)] w.nmaslov dt e sum(
                    a -> exp(last(a.lnP)) + sum(a.dep[:, end]),
                    t.amplitude,
                )
                flush(stdout)
            end
        end
        hi > 0 && lo > 0 && break
    end
    @show model hi lo exact unc Sys.maxrss()
    if "fixed" in ARGS
        @test hi == lo == unc == 0
        @test exact == 128
    end
end
scan(:cld2x2)
scan(:cld3x3)
