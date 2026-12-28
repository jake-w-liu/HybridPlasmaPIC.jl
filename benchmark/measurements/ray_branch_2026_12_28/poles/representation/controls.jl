using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test, Serialization
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
const R = HybridPlasmaPIC.Raycon
const Q = Rational{BigInt}
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads()
flush(stdout)
const c = RayconConstants()
u(mi = 1.67262192369e-27; n = 1e20, B = 1.0) = PlasmaUnits(n, B, mi, c.e, 4e-7 * pi, c.c)
function constructor(units; model = :cld2x2, amass = [1 / 1836, 2.0, 3.0], mix = false)
    di = inertial_length(units)
    te = units.mi * alfven_speed(units)^2 / (1000units.e)
    R.RayconProblem(
        units;
        r0 = 0.67 / di,
        b0 = 7.9 / units.B0,
        iaspr = 0.22 / 0.67,
        q0 = 2,
        elong = 1.6,
        amass,
        acharge = [-1.0, 1.0, 2.0],
        n0 = 1e20 ./ units.n0 .* (mix ? [1.0, 0.5, 0.25] : [1.0, 0.52, 0.24]),
        na = mix ? fill(0.9, 3) : [1.0, 0.7, 0.7],
        nb = fill(mix ? 1.0 : 3.0, 3),
        t0 = fill(3 / te, 3),
        ta = fill(mix ? 0.9 : 1.0, 3),
        tb = ones(3),
        omega = 2pi * 80e6 / gyrofrequency(units),
        kphi = -10di,
        model,
        cnst = c,
    )
end
function mode_residual(p, y)
    # Independent SI susceptibility plus a determinant bound on an eigenvalue.
    r, z, kr, kz = big.(y)
    R0 = big(p.eq.r0)
    kappa = big(p.eq.elong)
    b0 = big(p.eq.b0)
    W = big(p.omega)
    f = b0 * kappa / (2p.eq.q0 * R0^2)
    B = (2f * r * z / kappa^2, b0 * R0 / r, -f * (2(z / kappa)^2 + r^2 - R0^2))
    b = sqrt(sum(abs2, B))
    K = (kr, big(p.kphi), kz)
    np2 = (sum(K .* B) * c.c / W / b)^2
    nt2 = sum(abs2, K) * (c.c / W)^2 - np2
    s2 = (r^2 * (z / kappa)^2 + (r^2 - R0^2)^2 / 4) / (p.eq.iaspr * R0^2)^2
    S, D, P = one(W), zero(W), one(W)
    for i in eachindex(p.acharge)
        m = big(c.mp) * p.amass[i]
        q = big(c.e) * p.acharge[i]
        omc = q * b / m
        wp2 = p.n0[i] * (1 - p.na[i] * s2)^p.nb[i] * q^2 / (m * c.eps0)
        S += wp2 / (omc^2 - W^2)
        D += wp2 * omc / (omc^2 - W^2) / W
        P -= wp2 / W^2
    end
    # Rotate k_perp onto the normal. Unitary phase makes the matrix real.
    M = [np2-S D -sqrt(np2 * nt2); D np2+nt2-S 0; -sqrt(np2 * nt2) 0 nt2-P]
    if p.model === :cld2x2
        M = M[1:2, 1:2]
    end
    # The spectral norm of the inverse is at least the largest column norm.
    Float64(1 / maximum(norm, eachcol(inv(M))))
end
function matrix()
    @testset "Independent mass and frequency tests" begin
        for mi in (
            c.mp,
            1.67262192369e-27,
            1.67262192595e-27,
            3.3435837768e-27,
            5.0073567446e-27,
            2c.mp,
            3c.mp,
            4c.mp,
        )
            units = u(mi)
            for masses in (
                [1 / 1836, 1.5, 3.0],
                [1.0, 2.0, 3.0],
                [1 // 1836, 1 // 2, 3 // 2],
                BigFloat[1/1836, 2.0, 3.0],
            )
                p = constructor(units; amass = masses)
                @test p.amass == [Float64(big(m) * big(mi) / big(c.mp)) for m in masses]
                for k in (2, 3), T in (Float32, Float64)
                    expected = T(big(p.amass[k]) * big(c.mp) / big(mi))
                    @test H._tah_raycon_ion_species(T, units, p, k) == (T(p.acharge[k]), expected)
                end
                om = stix_elements(p, 0.75, 0.0).omc
                f = 7.9 * 1.6 / (4 * 0.67^2)
                B = hypot(7.9 * 0.67 / 0.75, f * (0.75^2 - 0.67^2))
                @test om ≈ p.acharge .* (c.e * B / mi) ./ Float64.(masses) rtol = 1e-14
            end
        end
        for mass in (0, NaN, Inf, -1)
            @test_throws ArgumentError constructor(u(); amass = [1.0, 2, mass])
        end
        for f in (1, 2, 3)
            units = u(f * c.mp)
            preset = cmod_parameters(units)
            @test preset.amass .* units.mi ≈ cmod_parameters().amass .* c.mp rtol = 4eps()
        end
        constructor(u())
        @show @allocated constructor(u())
    end
    flush(stdout)
    @testset "Cold roots, conversion and normalized boundary" begin
        for model in (:cld2x2, :cld3x3), n in (1e16, 1e20, 1e23)
            units = u(; n)
            p = constructor(units; model)
            di = inertial_length(units)
            k = (; s = 0.4, theta = 0.001, kr = -31.5di, kz = 0.0)
            ksi = (; k..., kr = k.kr / di)
            X = [1 / di, 1 / di, di, di]
            yn = launch_ray(units, p; k...)
            yp = launch_ray(p; ksi...)
            @test yn ≈ yp .* X rtol = 3eps()
            @test mode_residual(p, yp) < 1e-8
            y = [yn[1] * di, yn[2] * di, yn[3] / di, yn[4] / di]
            @test antenna_focusing(units, p, yn) == antenna_focusing(p, y) .* di^2
            event = integrate_ray(units, p, yn, 0, 0.02)
            evt = integrate_ray(p, y, 0, 0.02)
            @test event.status == evt.status == :conversion_event
            @test event.sigma == evt.sigma && event.mon2 == evt.mon2
            @test event.zdot ≈ evt.zdot .* X rtol = 3eps()
            @test event.zddot ≈ evt.zddot .* X rtol = 3eps()
            cw = analyze_conversion(p, big.(evt.y[:, end]), big.(evt.zdot), big.(evt.zddot))
            @test is_valid(cw)
            @test mode_residual(p, cw.transmitted) < 1e-8
            @test abs2(cw.beta) + cw.tau^2 ≈ 1 atol = 4eps()
            focused = [4000.0 0; 0 8.0] .* di^2
            cfg = (; initial_step = 1e-10, damping = false)
            a = integrate_ray_amplitude(
                units,
                p,
                yn,
                focused,
                0,
                6e-10;
                cfg...,
                wmax_x = 3000di^2,
                wmax_k = 0.01 / di^2,
            )
            b = integrate_ray_amplitude(
                p,
                y,
                focused ./ di^2,
                0,
                6e-10;
                cfg...,
                wmax_x = 3000.0,
                wmax_k = 0.01,
            )
            @test a.inkspace == b.inkspace == [false, true, false]
            @test a.phase == b.phase && a.lnE2 == b.lnE2 && a.sigma == b.sigma
            @test a.W ≈ b.W .* map(q -> q ? 1 / di^2 : di^2, b.inkspace)' rtol = 3eps()
            kw = (;
                amplitude = true,
                sigma_span = 0.02,
                max_conversions = 1,
                lnE20 = -3.2,
                phase0 = 0.3,
            )
            w = [120.0 16.0; 16.0 38.0] .* di^2
            normrun = trace_rays(units, p; k..., kw..., W0 = w)
            sirun = trace_rays(p; ksi..., kw..., W0 = w ./ di^2)
            @test map(r -> r.parent, normrun.rays) == map(r -> r.parent, sirun.rays) == [0, 1]
            c1, c2 = only(normrun.conversions).conversion, only(sirun.conversions).conversion
            @test c1.gdlam ≈ c2.gdlam ./ X rtol = 3eps()
            @test c1.gdalf ≈ c2.gdalf ./ X rtol = 3eps()
            @test c1.beta == c2.beta && c1.tau == c2.tau
            for (r, s) in zip(normrun.rays, sirun.rays)
                @test r.y ≈ s.y .* X rtol = 3eps()
                @test r.sigma == s.sigma
            end
            total = 0.0
            for (r, s) in zip(normrun.amplitude, sirun.amplitude)
                @test r.status === s.status
                @test r.sigma == s.sigma && r.phase == s.phase
                @test r.y ≈ s.y .* X rtol = 3eps()
                @test r.inkspace == s.inkspace && r.nmaslov == s.nmaslov
                @test r.W ≈ s.W .* map(q -> q ? 1 / di^2 : di^2, s.inkspace)' rtol = 3eps()
                @test r.lnP == s.lnP && r.dep == s.dep
                if !isempty(r.sigma)
                    total += exp(last(r.lnP)) + sum(r.dep[:, end])
                    @test all(>=(0), diff(r.dep, dims = 2))
                end
            end
            @test total ≈ exp(kw.lnE20) rtol = 1e-12
            @show model n mode_residual(p, cw.transmitted) cw.eta2 total map(
                x -> x.status,
                normrun.amplitude,
            )
            if n == 1e20
                @show @allocated trace_rays(units, p; k..., kw..., W0 = w)
            end
            flush(stdout)
        end
    end
end
matrix()
