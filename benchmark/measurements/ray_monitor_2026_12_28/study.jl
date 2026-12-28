# Run in a single Julia and BLAS thread with --check-bounds=yes from
# a test project which resolves HybridPlasmaPIC to the checkout under test.
using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test
const R = HybridPlasmaPIC.Raycon
BLAS.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads()
function varied(model, freq = 62; kphi = 0.0)
    p = cmod_parameters(; model)
    RayconProblem(;
        p.eq,
        p.amass,
        p.acharge,
        p.n0,
        p.t0,
        p.ta,
        p.tb,
        p.na,
        p.nb,
        model,
        freq = freq * 1e6,
        kphi,
    )
end
const launch = (; s = 0.55, theta = 0.0, kr = -31.5, kz = 0.0)
const W0 = [0.0 0.0; 0.0 -900.0]
function radial_point(p, r)
    eq = p.eq
    c = p.cnst
    r0 = big(eq.r0)
    d = (r^2 - r0^2) / (2r0^2)
    s2 = (d / eq.iaspr)^2
    B = big(eq.b0) * hypot(r0 / r, d * eq.elong / eq.q0)
    w = big(p.omega)
    F = G = P = one(w)
    for i in eachindex(p.amass)
        n = p.n0[i] * (1 - p.na[i] * s2)^p.nb[i]
        m, e = big(c.mp) * p.amass[i], big(c.e) * p.acharge[i]
        w2 = n * e^2 / (m * c.eps0)
        gyro = e * B / m
        F -= w2 / (w * (w + gyro))
        G -= w2 / (w * (w - gyro))
        P -= w2 / w^2
    end
    q = 2F * G / (F + G)
    kr = -w / c.c * sqrt(q)
    gap = q - (F + G)
    # det transverse = FG - (F+G)/2 * q. On shell, derivative of
    # the finite eigenvalue is d(det)/dkR divided by the other eigenvalue.
    drds = -(F + G) * (c.c / w)^2 * kr / gap
    M = abs(gap * (p.model === :cld2x2 ? one(w) : q - P))
    return (; M, kr, drds)
end
function oracle(p, lo, hi)
    a, b = big(lo), big(hi)
    for _ = 1:180
        x = (2a + b) / 3
        y = (a + 2b) / 3
        if radial_point(p, x).M < radial_point(p, y).M
            b = y
        else
            a = x
        end
    end
    r = (a + b) / 2
    launchr = big(p.eq.r0) * sqrt(1 + 2 * big(launch.s) * p.eq.iaspr)
    function integral(N)
        h = (r - launchr) / N
        return h / 3 * sum(
            (j == 0 || j == N ? 1 : isodd(j) ? 4 : 2) / radial_point(p, launchr + j * h).drds for
            j = 0:N
        )
    end
    t1, t2 = integral(512), integral(1024)
    @test abs(t1 / t2 - 1) < 1e-10
    return (; sigma = Float64(t2), R = Float64(r), k = Float64(radial_point(p, r).kr))
end
function tangent(p, y, front, total, steps)
    function rhs(u)
        du = trajectory_rhs(p, u[1:20])
        push!(du, u[3] * du[1] + u[4] * du[2])
        return du
    end
    h = total / steps
    y0 = [y; vec(Matrix(1.0I, 4, 4)); 0.0]
    basis = [Matrix(1.0I, 2, 2); front]
    matrix(u) = reshape(u[5:20], 4, 4) * basis
    prev = matrix(y0)
    angle = 0
    for i = 1:steps
        k1 = rhs(y0)
        k2 = rhs(y0 .+ (h / 2) .* k1)
        k3 = rhs(y0 .+ (h / 2) .* k2)
        k4 = rhs(y0 .+ h .* k3)
        y0 .+= h / 6 .* (k1 .+ 2 .* (k2 .+ k3) .+ k4)
        now = matrix(y0)
        for d = 1:2
            if prev[d, d] * now[d, d] < 0
                angle -= sign(now[d+2, d] / now[d, d])
            end
        end
        prev = now
    end
    @assert norm(prev[:, 1][[2, 4]]) < 1e-7 && norm(prev[:, 2][[1, 3]]) < 1e-7
    return (;
        y = y0[1:4],
        W = prev[3:4, :] / prev[1:2, :],
        ln = -log(abs(det(prev[1:2, :]))),
        phase = y0[end] + π / 2 * angle,
        angle,
    )
end
function physical(a)
    W = [a.W[1, end] a.W[2, end]; a.W[2, end] a.W[3, end]]
    ln = a.lnE2[end]
    phase = a.phase[end]
    if a.inkspace[end]
        ln -= 2log(2π) + log(abs(det(W)))
        phase += dot(a.y[1:2, end], a.y[3:4, end]) - π / 4 * sum(sign, eigvals(Symmetric(W)))
        W = inv(W)
    end
    return (; W, ln, phase)
end
function corestudy(p)
    truth = oracle(p, 0.769, 0.772)
    @show p.model truth
    y0 = launch_ray(p; launch...)
    cases = 0
    for tol in (1e-6, 1e-8, 1e-10)
        errs = zeros(3)
        for t in (0.001, 0.012, 0.020), h in (t * 1e-7, 1e-10, 1e-8, 1e-6, 1e-4, t)
            tr = integrate_ray(p, y0, 0, t; initial_step = h, rtol = tol, atol = tol / 10)
            @test tr.status === :conversion_event &&
                  length(tr.sigma) > 15 &&
                  all(>(0), diff(tr.sigma))
            @test tr.y[3, end] < 0 && tr.mon2[end] < tr.mon2[end-1]
            er = abs.([last(tr.sigma), tr.y[1, end], tr.y[3, end]] ./ collect(values(truth)) .- 1)
            errs = max.(errs, er)
            @test maximum(er) < 10tol
            cases += 1
        end
        @show tol errs
        flush(stdout)
    end
    @show cases
    for tol in (1e-6, 1e-8, 1e-10)
        opts = (;
            launch...,
            sigma_span = 0.020,
            max_conversions = 1,
            amplitude = true,
            W0,
            damping = false,
            rtol = tol,
            atol = tol / 10,
        )
        run() = trace_rays(p; opts...)
        tr = run()
        old = Base.ScopedValues.with(run, R._legacy_monitor_replay => true)
        @show tol length(old.conversions) getproperty.(old.amplitude, :status)
        @test length(tr.conversions) == 1
        @test all(a -> a.status == :end_of_span, tr.amplitude)
        @test sum(a -> exp(last(a.lnP)), tr.amplitude) ≈ 1 atol = 2eps()
        ev = only(tr.conversions)
        cv = ev.conversion
        @test iszero(cv.gdalf[4]) && iszero(cv.gdlam[4])
        @test abs(dispersion_U(p, collect(cv.transmitted))) < 1e-8
        for (j, a) in enumerate(tr.amplitude)
            x = physical(a)
            @show j x
        end
        flush(stdout)
        if tol == 1e-10
            for steps in (1500, 3000)
                ref = tangent(p, y0, W0, ev.sigma, steps ÷ 10)
                for (j, a) in enumerate(tr.amplitude)
                    cvshift = j == 1 ? angle(cv.beta) : 0.0
                    lnshift = j == 1 ? log(abs2(cv.beta)) : -2π * cv.eta2
                    ans = tangent(
                        p,
                        collect(j == 1 ? cv.incoming : cv.transmitted),
                        ref.W,
                        0.02 - ev.sigma,
                        steps,
                    )
                    x = physical(a)
                    dW = norm(x.W - ans.W) / norm(ans.W)
                    dphase = abs(x.phase - ref.phase - ans.phase - cvshift)
                    dln = abs(x.ln - ref.ln - ans.ln - lnshift)
                    dy = norm(a.y[:, end] - ans.y) / norm(ans.y)
                    @show p.model j steps dW dphase dln dy ans.angle
                    @test dW < 5e-5 && dphase < 5e-6 && dln < 5e-5 && dy < 5e-7
                    flush(stdout)
                end
            end
        end
    end
end
@testset "Equatorial crossing, timing, transport and phase" begin
    for model in (:cld2x2, :cld3x3)
        corestudy(varied(model))
        GC.gc()
        @show Sys.maxrss() Base.gc_live_bytes()
    end
end
function convergence(model)
    for freq in (62, 63, 64), tol in (1e-6, 1e-8, 1e-10)
        p = varied(model, freq)
        function packet(theta)
            tr = trace_rays(
                p;
                launch...,
                theta,
                sigma_span = 0.020,
                max_conversions = 1,
                amplitude = true,
                W0,
                damping = false,
                rtol = tol,
                atol = tol / 10,
            )
            @test length(tr.conversions) == 1 && length(tr.rays) == 2
            @test all(a -> a.status === :end_of_span, tr.amplitude)
            @test sum(a -> exp(last(a.lnP)), tr.amplitude) ≈ 1 atol = 4eps()
            @test first(tr.conversions).conversion.incoming[3] < 0
            return tr
        end
        normal = packet(0.0)
        up = packet(1e-8)
        down = packet(-1e-8)
        Δln = maximum(
            abs(physical(a).ln - physical(b).ln) for (a, b) in zip(up.amplitude, down.amplitude)
        )
        Δsigma = maximum(
            abs(first(x.conversions).sigma - first(normal.conversions).sigma) for x in (up, down)
        )
        @test Δln < 1e-4 && Δsigma < 1e-10
        println((; model, freq, tol, Δln, Δsigma))
        flush(stdout)
    end
end
function budgets(model)
    p = varied(model)
    for n in (0, 1, 2, 3), damping in (false, true)
        tr = trace_rays(
            p;
            launch...,
            sigma_span = 0.020,
            max_conversions = n,
            amplitude = true,
            W0,
            damping,
        )
        @test all(
            a -> a.status === :end_of_span && all(iszero, a.dep) && all(iszero, a.y[[2, 4], :]),
            tr.amplitude,
        )
        @test sum(a -> exp(last(a.lnP)), tr.amplitude) ≈ 1 atol = 1e-14
        @test all(i -> tr.rays[i].parent == 1, 2:length(tr.rays))
        @test length(tr.conversions) == n
        println((;
            model,
            n,
            damping,
            status = map(a -> a.status, tr.amplitude),
            times = map(e -> e.sigma, tr.conversions),
        ))
        flush(stdout)
    end
end
function slopes(model)
    p = varied(model)
    for (s, theta) in ((0.55, 0.1), (0.4, 0.4), (0.7, 0.7), (0.21, -0.5))
        for kr in (-31.0, 8.0)
            pt = map_flux(p.eq, s, theta)
            y = [pt.r, pt.z, kr, 4.0]
            r = Ref((0.0, 0.0))
            v = R._monitored_rhs(p, y, r)
            f(h) = conversion_monitors(p, y + h * v).mon2
            h = 1e-9
            @test r[][2] ≈ (f(h) - f(-h)) / (2h) rtol = 5e-6
        end
    end
end

@testset "Symmetry and split limits" begin
    for model in (:cld2x2, :cld3x3)
        convergence(model)
        budgets(model)
        slopes(model)
    end
end
# Evaluate the characteristic polynomial without the rotating Stix
# basis. Differentiate by centered differences with 256-bit arithmetic.
function axial(p, y)
    eq, c = p.eq, p.cnst
    r, z, kr, kz = y
    r0 = big(eq.r0)
    e2 = big(eq.elong)^2
    dr2 = r^2 - r0^2
    scale = 1 / (eq.iaspr * r0^2)^2
    s2 = (r^2 * z^2 / e2 + dr2^2 / 4) * scale
    br = 2eq.psin * scale * r * z / e2
    bz = -eq.psin * scale * (dr2 + 2z^2 / e2)
    bt = eq.b0 * r0 / r
    B = sqrt(br^2 + bz^2 + bt^2)
    w = big(p.omega)
    S = P = one(w)
    D = zero(w)
    for i in eachindex(p.amass)
        n = p.n0[i] * (1 - p.na[i] * s2)^p.nb[i]
        m, e = big(c.mp) * p.amass[i], big(c.e) * p.acharge[i]
        w2 = n * e^2 / (m * c.eps0)
        gyro = e * B / m
        S += w2 / (gyro^2 - w^2)
        D += gyro / w * w2 / (gyro^2 - w^2)
        P -= w2 / w^2
    end
    npar2 = ((c.c / (w * B)) * (kr * br + p.kphi * bt + kz * bz))^2
    q = (c.c / w)^2 * (kr^2 + kz^2 + big(p.kphi)^2)
    nperp2 = q - npar2
    # Stix normal along k⊥, where there is no real 1,2 coupling.
    u = zero(w)
    for _ = 1:8
        x, y, z = npar2 - S - u, q - S - u, nperp2 - P - u
        det = x * y - D^2
        if p.model === :cld2x2
            u += det / (x + y)
        else
            cross = npar2 * nperp2
            u += (det * z - cross * y) / (det + z * (x + y) - cross)
        end
    end
    u
end
function axial_derivatives(p, state, h)
    start = big.(state)
    H = zeros(4, 4)
    for i = 1:4, j = 1:4
        H[i, j] =
            sum(
                a * b * axial(p, start + [h * (a * (l == i) + b * (l == j)) for l = 1:4]) for
                a in (-1, 1), b in (-1, 1)
            ) / (4h^2)
    end
    H
end
function axis_probe()
    for model in (:cld2x2, :cld3x3), kphi in (0.0, -10.0), ratio in (1.0, 1e-2, 1e-4, 1e-6)
        p = varied(model, 63; kphi)
        y = [
            p.eq.r0 + ratio * 9.146441269e-7,
            ratio * (-3.115490410706152e-5),
            -31.854261105475768,
            0.02436525269888976,
        ]
        core() = R._disp_core(p, y...; need1st = true, need2nd = true)
        current = core()
        ref = axial_derivatives(p, y, big"1e-14")
        second = axial_derivatives(p, y, big"1e-16")
        @test ref == second
        @test current.dU_mat ≈ ref rtol = 1e-10
        @test current.dU_mat == transpose(current.dU_mat)
        earlier = try
            norm(Base.ScopedValues.with(core, R._legacy_monitor_replay => true).dU_mat - ref) /
            norm(ref)
        catch e
            first(sprint(showerror, e), 90)
        end
        @show model kphi ratio earlier norm(current.dU_mat - ref) / norm(ref)
        if model === :cld3x3 && iszero(kphi) && ratio == 1
            @show y ref
        end
    end
end
@testset "Near-axis Hessian" begin
    axis_probe()
end
