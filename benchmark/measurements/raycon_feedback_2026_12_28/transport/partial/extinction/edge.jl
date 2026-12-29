using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const R = H.Raycon
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == 1 &&
        BLAS.get_num_threads() == 1 &&
        startswith(pathof(HybridPlasmaPIC), pwd())
function coefficient_sweep()
    y = ntuple(_ -> 0.0, 4)
    maxerr = 0.0
    function check(eta)
        eta2 = real(eta * conj(eta))
        tau = exp(-π * eta2)
        beta = R._conversion_beta(eta, eta2, tau)
        cv = R.RayconConversion(
            y,
            y,
            y,
            y,
            eta2,
            tau,
            beta,
            eta2,
            true,
            true,
            true,
            zeros(4),
            zeros(4),
        )
        goal = -expm1(-2π * eta2)
        maxerr = max(maxerr, abs(abs2(beta) - goal) / eps(goal))
        @test H._tah_ray_split_power(cv) === nothing
    end
    for exponent = -542:20, i = 1:32
        check(exp2(Float64(exponent)) * cis(2π * i / 32))
    end
    for eta in (0.0im, 10.0 + 12.0im, 50.0 - 3.0im)
        check(eta)
    end
    println((; maxerr))
end
@testset "Conversion coefficients from weak to complete transfer" coefficient_sweep()
function zero_converted()
    prob = R.cmod_parameters(; model = :cld3x3)
    prob.t0 .= (1.1, 0, 0)
    cn = prob.cnst
    units = PlasmaUnits(1e20, 1.0, cn.mp, cn.e, 4e-7pi, cn.c)
    di = inertial_length(units)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        T = Float64,
    )
    data = R.trace_rays(
        units,
        prob;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        amplitude = true,
        sigma_span = 0.02,
        max_conversions = 1,
    )
    event = only(data.conversions)
    c = event.conversion
    cv = R.RayconConversion(
        c.saddle,
        c.incoming,
        c.converted,
        c.transmitted,
        0.0,
        1.0,
        0.0im,
        c.eta2_estimate,
        true,
        true,
        true,
        c.gdalf,
        c.gdlam,
    )
    parent, child = data.amplitude
    restart = searchsortedlast(parent.sigma, event.sigma)
    omit(w) = (; w.sigma, w.y, w.dep, w.status)
    invalid = (;
        data...,
        amplitude = Any[omit(parent), omit(child)],
        conversions = [(; event..., conversion = cv)],
    )
    valid = deepcopy(invalid)
    valid.amplitude[1].dep[:, restart:end] .= valid.amplitude[1].dep[:, restart]
    for dep in (:resolved, :midpoint)
        e(t) = raycon_annulus_heating(
            mesh,
            prob,
            t;
            electron_species = 1,
            electron_power = 1,
            deposition = dep,
        )
        i(t) = raycon_annulus_ion_heating(
            mesh,
            units,
            prob,
            t;
            ion_species = 2,
            population = 1,
            ion_power = 1,
            deposition_scale = 1,
            deposition = dep,
        )
        for prepare in (e, i)
            @test prepare(valid) !== nothing
            @test_throws "split power" prepare(invalid)
        end
    end
end
@testset "No deposition after zero conversion with omitted logs" zero_converted()
flush(stdout)
