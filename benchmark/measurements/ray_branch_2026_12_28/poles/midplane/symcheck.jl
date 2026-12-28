using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test, LinearAlgebra
BLAS.set_num_threads(1)
const R = HybridPlasmaPIC.Raycon
const CMOD = cmod_parameters()
const FULL = cmod_parameters(; model = :cld3x3)
const LAUNCH = (s = 0.4, theta = 0.001, kr = -31.5, kz = 0.0)
const START = launch_ray(CMOD; LAUNCH...)
# The fields with one entry for each species, and the arguments of the constructor.
const SPECIES = (:amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb)
const ARGUMENTS = (:cnst, :eq, SPECIES..., :freq, :kphi, :model)
changed(; changes...) =
    RayconProblem(; (name => getfield(CMOD, name) for name in ARGUMENTS)..., changes...)

for model in (:cld2x2, :cld3x3), freq in (62e6, 63e6, 64e6)
    p = changed(; model, freq, kphi = 0.0)
    for t in (0.0, 1e-8, -1e-8, 1e-7, -1e-7, 1e-9, -1e-9, 1e-12, -1e-12)
        launch = (; LAUNCH..., theta = t, s = 0.55)
        w = trace_rays(p; launch..., sigma_span = 0.012, max_conversions = 1)
        if isempty(w.conversions)
            println((; model, freq, t, empty = true))
            continue
        end
        c = only(w.conversions).conversion
        tr = integrate_ray(p, launch_ray(p; launch...), 0, 0.012)
        v, a = tr.zdot, tr.zddot
        A = v[1] * a[3] + v[2] * a[4] - v[3] * a[1] - v[4] * a[2]
        eqv, epv = v ./ sqrt(abs(A)), a ./ sqrt(abs(A))
        z = collect(c.saddle)
        dev = Float64[]
        taus = [c.tau]
        for j = 1:4
            cc = R._detU_core(p, Tuple(z); need2nd = true)
            dz = R._osculating(cc, eqv, epv).zinzst
            push!(dev, maximum(abs, dz))
            z .+= dz
            u = R._conversion_coefficients(p, Tuple(z), Tuple(tr.y[:, end]))
            push!(taus, u.tau)
        end
        println((; model, freq, t, c.saddle, c.transmitted, taus, dev))
        flush(stdout)
    end
end
