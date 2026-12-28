using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test, Random
BLAS.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function unscaled(u, model, fr)
    cnst = RayconConstants()
    di = inertial_length(u)
    kev = 1000u.e * u.n0 * u.mu0 / u.B0^2
    masses = [1 / 1836, 2.0, 3.0]
    p = RayconProblem(
        u;
        r0 = 0.67 / di,
        b0 = 7.9 / u.B0,
        q0 = 2,
        iaspr = 0.22 / 0.67,
        elong = 1.6,
        amass = masses,
        acharge = [-1, 1, 2],
        n0 = 1e20 / u.n0 .* [1.0, 1 - fr, fr / 2],
        na = [1.0, 0.7, 0.7],
        nb = fill(3, 3),
        t0 = fill(3kev, 3),
        ta = ones(3),
        tb = ones(3),
        omega = 2pi * 80e6 / gyrofrequency(u),
        kphi = -10di,
        cnst,
        model,
    )
    for k = 1:3
        @test p.amass[k] == Float64(Q(masses[k]) * Q(u.mi) / Q(cnst.mp))
    end
    for k = 2:3
        @test H._tah_raycon_ion_species(Float64, u, p, k) ==
              (p.acharge[k], Float64(Q(p.amass[k]) * Q(cnst.mp) / Q(u.mi)))
    end
    p
end
function basis_residual(p, state)
    R, Z, kr, kz = BigFloat.(state)
    cn = p.cnst
    B0, R0, kappa, a, q = BigFloat.((p.eq.b0, p.eq.r0, p.eq.elong, p.eq.iaspr, p.eq.q0))
    f = B0 * kappa / (2q * R0^2)
    B = BigFloat[2f*R*Z/kappa^2, B0*R0/R, -f*(2(Z/kappa)^2+R^2-R0^2)]
    N = BigFloat[kr, p.kphi, kz] .* (big(cn.c) / p.omega)
    b = norm(B)
    npar = dot(N, B) / b
    nt = norm(cross(B, N)) / b
    s2 = ((R * Z / kappa)^2 + ((R - R0) * (R + R0) / 2)^2) / (a^2 * R0^4)
    # Circular susceptibilities computed directly avoid Stix pole cancellation.
    om = big(p.omega)
    L = M = P = one(om)
    for k in eachindex(p.amass)
        m = big(cn.mp) * p.amass[k]
        e = big(cn.e) * p.acharge[k]
        n = big(p.n0[k]) * (1 - p.na[k] * s2)^p.nb[k]
        c = e * b / m
        w2 = n * e^2 / (m * cn.eps0)
        L -= w2 / (om * (om - c))
        M -= w2 / (om * (om + c))
        P -= w2 / om^2
    end
    S, D = (L + M) / 2, (L - M) / 2
    # An explicit unit trial vector bounds |U| via the Rayleigh residual.
    # The second transverse and the parallel rows vanish by construction.
    Eb = -im * D / (nt^2 + npar^2 - S)
    Ep = p.model === :cld2x2 ? zero(om) : nt * npar / (nt^2 - P)
    a1 = (npar^2 - S) - im * D * Eb - nt * npar * Ep
    Float64(abs(a1) / sqrt(1 + abs2(Eb) + Ep^2))
end
function validate()
    splits = 0
    peakerr = peakpower = peakroot = 0.0
    cases = (0.001, 0.08, 0.24, 0.4)
    for model in (:cld2x2, :cld3x3), n in (3e18, 1e20, 7e21)
        c = RayconConstants()
        u = PlasmaUnits(n, 7.25, 1.67262192369e-27, c.e, 4pi * 1e-7, c.c)
        di = inertial_length(u)
        p = unscaled(u, model, 0.48)
        for (i, theta) in enumerate(cases)
            launch = (;
                s = 0.4,
                theta,
                kr = -31.5di,
                kz = 0.0,
                lnE20 = (0.0, -1.25, -6.5, 4.25)[i],
                sigma_span = 0.018,
                max_conversions = 1,
                amplitude = true,
            )
            tr = trace_rays(u, p; launch...)
            @test all(
                a -> a.status in (:end_of_span, :absorbed, :parent_absorbed, :left_domain),
                tr.amplitude,
            )
            for (j, evt) in enumerate(tr.conversions)
                splits += 1
                cv = evt.conversion
                @test cv.transmitted == Tuple(tr.rays[j+1].y[:, 1])
                @test dot((cv.transmitted .- cv.saddle), (cv.saddle .- cv.incoming)) > 0
                residual = basis_residual(p, cv.transmitted .* (di, di, inv(di), inv(di)))
                peakroot = max(peakroot, residual)
                @test residual <= 1e-8
                @test isapprox(abs2(cv.beta), -expm1(-2pi * cv.eta2); rtol = 1e-14)
                @test isapprox(cv.tau^2 + abs2(cv.beta), 1; rtol = 8eps())
            end
            budget = BigFloat(0)
            dep = zeros(Q, 3)
            for a in tr.amplitude
                if isempty(a.sigma)
                    @test a.status == :parent_absorbed
                    continue
                end
                @test all(>=(0.0), diff(a.dep, dims = 2))
                @test iszero(maximum(diff(a.lnP); init = 0.0))
                budget += exp(big(a.lnP[end])) + sum(big.(a.dep[:, end]))
                dep .+= Q.(a.dep[:, end])
                @test a.nmaslov == sum(
                    a.sigma[k] > a.sigma[k-1] && a.inkspace[k] != a.inkspace[k-1] for
                    k = 2:length(a.sigma)
                )
            end
            rel = abs(Float64(budget / exp(big(launch.lnE20)) - 1))
            peakpower = max(peakpower, rel)
            @test rel < 1e-12
            if i == 1 && n == 1e20
                mesh = ToroidalAnnulusGrid(
                    (4, 7, 5);
                    R0 = 0.67 / di,
                    r_inner = 0.035 / di,
                    r_outer = 0.14 / di,
                    elongation = 1.6,
                )
                for policy in (:midpoint, :resolved)
                    e = raycon_annulus_heating(
                        mesh,
                        p,
                        tr;
                        electron_species = 1,
                        electron_power = 0.25,
                        deposition = policy,
                    )
                    @test sum(
                        e.density[i, j] * H._tah_volume(mesh, CartesianIndex(i, j, k)) for i = 1:4,
                        j = 1:7, k = 1:5
                    ) == e.annulus_power
                    for k = 2:3
                        a = raycon_annulus_ion_heating(
                            mesh,
                            u,
                            p,
                            tr;
                            ion_species = k,
                            population = k - 1,
                            ion_power = 0.25,
                            deposition_scale = 1,
                            deposition = policy,
                        )
                        @test sum(a.node_power) * 5 == a.annulus_power
                        @test a.annulus_power + a.outside_power == dep[k] / 4
                    end
                end
                GC.gc()
                cost = @timed trace_rays(u, p; launch...)
                @show model cost.time cost.bytes
                flush(stdout)
            end
        end
    end
    @test splits >= 8
    @show splits peakroot peakpower Sys.maxrss()
end
@testset "Independent dimensional polarization, power and both heat maps" begin
    validate()
end
