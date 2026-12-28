using HybridPlasmaPIC, LinearAlgebra, Test, Serialization
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
println((VERSION, Threads.nthreads(), BLAS.get_num_threads(), pathof(H)));
flush(stdout);
let s = read("test/raycon/annulus_feedback.jl", String)
    for key in ("function setup(", "function plasma(")
        include_string(@__MODULE__, key * first(split(last(split(s, key)), "@testset")))
    end
end
function polecase(model = :cld2x2, te = 3.0)
    p0 = R.cmod_parameters()
    f = 0.0156
    p = R.RayconProblem(;
        p0.cnst,
        p0.eq,
        p0.amass,
        p0.acharge,
        p0.na,
        p0.nb,
        p0.ta,
        p0.tb,
        t0 = [te, 3.0, 3.0],
        model,
        kphi = -3.41,
        freq = 78.2e6,
        n0 = 1e20 .* [1, 1 - f, f / 2],
    )
    return (; setup(DEUTERIUM)..., prob = p)
end
function polelaunch(case, sigma_span = 0.025, W0 = nothing)
    return (;
        s = 0.225,
        theta = 4.32,
        kr = -16.6 * inertial_length(case.units),
        kz = 0.0,
        sigma_span,
        max_conversions = 1,
        W0,
    )
end
function records(case, launch, dep = :midpoint)
    p = case.prob
    heat = electrons(case; launch..., deposition = dep, scale = 0.5)
    target = R.plasma_profiles(p, 0.4)
    samples = [(target.n[1], target.T[1])]
    prob = R._with_electron_profile(p, H._tah_rf_profile_correction(heat.ray, p, 1, samples))
    return (; heat, samples, prob, target)
end
