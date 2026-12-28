using HybridPlasmaPIC, Test, LinearAlgebra
BLAS.set_num_threads(1)
println((;
    VERSION,
    root = pathof(HybridPlasmaPIC),
    threads = Threads.nthreads(),
    BLAS_threads = BLAS.get_num_threads(),
))
const H = HybridPlasmaPIC
const R = H.Raycon
const u = R.cmod_units()
const problem = R.cmod_parameters(; model = :cld3x3)
problem.t0 .= (1.1, 0.0, 0.0)
const d = inertial_length(u)
const mesh = ToroidalAnnulusGrid(
    (3, 5, 3);
    R0 = 0.67 / d,
    r_inner = 0.04 / d,
    r_outer = 0.14 / d,
    T = Float64,
)
trace = R.trace_rays(
    u,
    problem;
    s = 0.4,
    theta = 0.001,
    kr = -31.5d,
    kz = 0.0,
    amplitude = true,
    sigma_span = 0.006,
    max_conversions = 0,
)
println(
    "trajectory ",
    [(w.status, length(w.sigma), w.lnP[end], w.dep[:, end]) for w in trace.amplitude],
)
function exercise(t, kind)
    for (what, f) in [
        (
            :e,
            x -> raycon_annulus_heating(
                mesh,
                problem,
                x;
                electron_species = 1,
                electron_power = 0.05,
            ),
        ),
        (
            :ion,
            x -> raycon_annulus_ion_heating(
                mesh,
                u,
                problem,
                x;
                ion_species = 2,
                population = 1,
                ion_power = 0.10,
                deposition_scale = 1,
            ),
        ),
    ]
        try
            r = f(t)
            println("accepted ", what, " ", kind, " mapped ", Float64(r.annulus_power))
        catch err
            println("rejected ", what, " ", kind, " by ", err)
        end
    end
end
for kind in (:original, :rising, :falseabs, :differentstart, :short)
    t = deepcopy(trace)
    if kind == :rising
        t.amplitude[1].lnP[end] = 1.0
    elseif kind == :falseabs
        t.amplitude[1] = (; t.amplitude[1]..., status = :absorbed)
    elseif kind == :differentstart
        t.amplitude[1].y[1, 1] += 1.0
    elseif kind == :short
        t.amplitude[1].sigma[end] = prevfloat(t.amplitude[1].sigma[end], 300)
    end
    exercise(t, kind)
    exercise((; t.rays, t.amplitude), "no events " * string(kind))
    exercise(
        (; rays = [(; i.sigma, i.y, i.status) for i in t.rays], t.amplitude),
        "no parents " * string(kind),
    )
end
