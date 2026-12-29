using Test, LinearAlgebra, FFTW, HybridPlasmaPIC
@assert ARGS[1] in ("before", "fixed")
@assert startswith(pathof(HybridPlasmaPIC), pwd())
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const R = H.Raycon
const P = R.cmod_parameters()
const U = PlasmaUnits(1e20, 1.0, P.cnst.mp, P.cnst.e, 4e-7pi, P.cnst.c)
const M = ToroidalAnnulusGrid((3, 5, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = Float64)
function huge(x, y, a)
    sigma = [0.0, 1.0]
    dep = [0.0 a; 0.0 a; 0.0 0.0]
    status = :end_of_span
    z = [2.31 2.35; 0.0 0.0; 0.0 0.0; 0.0 0.0]
    rays = [(; sigma, y = z, status, parent = 0)]
    amplitude = [(; sigma, y = z, status, dep, lnP = [x, y])]
    return (; rays, amplitude, conversions = [])
end
function mixed(a)
    p = R.cmod_parameters(; model = :cld3x3)
    p.t0 .= (1.1, 0.0, 0.0)
    di = inertial_length(U)
    data = R.trace_rays(
        U,
        p;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        amplitude = true,
        sigma_span = 0.02,
        max_conversions = 1,
    )
    e = only(data.conversions)
    c = e.conversion
    eta = 1.e-20
    cv = R.RayconConversion(
        c.saddle,
        c.incoming,
        c.converted,
        c.transmitted,
        eta,
        exp(-pi * eta),
        complex(sqrt(-expm1(-2pi * eta))),
        c.eta2_estimate,
        c.converged,
        c.hyperbola_ok,
        c.transmitted_ok,
        c.gdalf,
        c.gdlam,
    )
    left, right = data.amplitude
    i = searchsortedfirst(left.sigma, e.sigma)
    stop = -log(2.0)
    x = stop + log(abs2(cv.beta))
    @show i x exp(x) a
    left.lnP .= 0
    left.lnP[i] = stop
    left.lnP[i+1:end] .= x
    left.lnP[end] = x - log(2.0)
    right.lnP .= stop - 2pi * eta
    right.dep .= 0
    left.dep .= 0
    left.dep[1, i:end] .= 0.5
    left.dep[2, end] = a
    reduced(w) = (; w.sigma, w.y, w.status, w.dep, w.lnP)
    return (;
        data.rays,
        amplitude = map(reduced, data.amplitude),
        conversions = [(; e..., conversion = cv)],
    ),
    p
end
function check(data, p, calibrate, bad)
    count = 0
    for deposition in (:midpoint, :resolved)
        cfg = (
            receivers = ((ray_species = 2,), (ray_species = 3,)),
            launch_power = Q(1),
            calibration = Q(calibrate),
        )
        for prepare in (
            t -> raycon_annulus_heating(
                M,
                p,
                t;
                electron_species = 1,
                electron_power = 3,
                deposition,
            ),
            t -> raycon_annulus_ion_heating(
                M,
                U,
                p,
                t;
                ion_species = 2,
                population = 1,
                ion_power = 1,
                deposition_scale = calibrate,
                deposition,
            ),
            t -> H._tah_joint_ion_ray_maps(M, p, t, cfg, deposition),
        )
            try
                prepare(data)
                count += 1
            catch err
                if !bad || !occursin("segment tube power loss", sprint(showerror, err))
                    rethrow()
                end
            end
        end
    end
    println((; bad, count))
    expected = bad ? 0 : 6
    @test count == expected
end
data_power(d) = d.amplitude[1].lnP[end-1]
@testset "Recorded loss" begin
    for (x, y, a) in (
        (710.0, 0.0, 1.e308),
        (710.0, 0.0, 1.2e308),
        (710.0, 708.0, 8.e307),
        (710.0, 708.0, 1.e308),
        (710.0, 709.5, 5.e307),
        (710.0, 709.5, 9.e307),
    )
        truth = exp(big(x)) - exp(big(y))
        @show x y a Float64(big(2) * a / truth)
        check(huge(x, y, a), P, 2.0^-1025, big(2) * a > truth)
    end
    for a in (1.e-20, 1.e-16)
        d, p = mixed(a)
        check(d, p, 1, big(a) > exp(big(data_power(d))) - exp(big(last(d.amplitude[1].lnP))))
    end
end
