include("common.jl")
include(joinpath(pwd(), "benchmark", "raycon_absorption_reference.jl"))
# Rotate k_perp onto one axis. In the order binormal, normal, parallel
# the matrix is tridiagonal. Jacobi's sign variations count all eigenvalues
# below a trial. No eigensolver, root seed, or circular cancellation.
function oracle(p, y)
    r, z, kr, kz = BigFloat.(y)
    eq = p.eq
    R0, e = big(eq.r0), big(eq.elong)
    f = big(eq.psin) / (eq.iaspr * R0^2)^2
    sr = sqrt(f * ((r * z / e)^2 + ((r^2 - R0^2) / 2)^2) / eq.psin)
    b = (2f * r * z / e^2, R0 * eq.b0 / r, -f * (r^2 - R0^2 + 2(z / e)^2))
    B = sqrt(sum(abs2, b))
    k = (kr, big(p.kphi), kz)
    om = big(p.omega)
    idx = p.cnst.c / om
    x = (sum(k .* b) * idx / B)^2
    l = sum(abs2, k) * idx^2
    t = l - x
    S, D, P = one(om), zero(om), one(om)
    gap = Inf
    for j in eachindex(p.amass)
        c = p.cnst
        n = p.n0[j] * (1 - p.na[j] * sr^2)^p.nb[j]
        m = big(c.mp) * p.amass[j]
        q = big(c.e) * p.acharge[j]
        oc = q * B / m
        wp2 = n * q^2 / (m * c.eps0)
        term = wp2 / (oc^2 - om^2)
        S += term
        D += term * oc / om
        P -= wp2 / om^2
        gap = min(gap, Float64(abs(1 - abs(oc / om))))
    end
    n = p.model === :cld2x2 ? 2 : 3
    function variations(v)
        a = l - S - v
        b = (x - S - v) * a - D^2
        c = (t - P - v) * b - x * t * a
        changes = (a < 0) + (signbit(a) != signbit(b))
        n == 2 ? changes : changes + (signbit(b) != signbit(c))
    end
    M = 4(maximum(abs, (l, S, D, P)) + 1)
    roots = map(1:n) do i
        lo, hi = -M, M
        for _ = 1:240
            m = (lo + hi) / 2
            if variations(m) < i
                lo = m
            else
                hi = m
            end
        end
        Float64((lo + hi) / 2)
    end
    return (; gap, root = argmin(abs, roots), roots)
end
@testset "Independent transmission and poles" begin
    for model in (:cld2x2, :cld3x3)
        case = polecase(model)
        p = case.prob
        y0 = R.launch_ray(p; s = 0.225, theta = 4.32, kr = -16.6, kz = 0.0)
        t = R.integrate_ray(p, y0, 0, 0.025)
        analyze() = R.analyze_conversion(p, t.y[:, end], t.zdot, t.zddot)
        legacy = Base.ScopedValues.with(analyze, R._legacy_saddle_replay => true)
        @test R.is_valid(legacy) && !R.is_valid(analyze())
        trip = oracle(p, legacy.transmitted)
        println((; model, trip, oldT = legacy.tau^2))
        @test trip.gap < 1e-10 && abs(trip.root) > 100
        @test abs(R.dispersion_U(p, legacy.transmitted) - trip.root) < 1e-8
        p = R.cmod_parameters(; model)
        for tol in (1e-6, 1e-7, 1e-8, 1e-9)
            y = R.trace_rays(
                p;
                s = 0.4,
                theta = 0.001,
                kr = -31.5,
                kz = 0.0,
                sigma_span = 0.02,
                max_conversions = 1,
                rtol = tol,
                atol = tol / 10,
            )
            c = only(y.conversions).conversion
            factor =
                dot(collect(c.transmitted .- c.incoming), collect(c.saddle .- c.incoming)) /
                sum(abs2, c.saddle .- c.incoming)
            check = oracle(p, c.transmitted)
            println((; model, tol, factor, T = c.tau^2, residual = check.root, gap = check.gap))
            @test abs(check.root) <= 1e-8
            @test factor > 1
            @test abs(abs2(c.beta) + c.tau^2 - 1) < 1e-10
        end
    end
end
@testset "Wall refinement and negative controls" begin
    case = setup(DEUTERIUM)
    p = case.prob
    s = R.plasma_profiles(p, 0.4)
    sample = [(s.n[1], s.T[1])]
    ref = RayconReference.integrate(RayconReference.gains(), 16384)
    for dep in (:midpoint, :resolved)
        for tol in (1e-6, 1e-7, 1e-8, 1e-9)
            heat = electrons(case; deposition = dep, rtol = tol, atol = tol / 10)
            run() = H._tah_rf_trace_feedback(case.mesh, heat, sample)
            run()
            cost = @timed run()
            density, power = cost.value
            e = Float64(sum(power[1:2]) / POWER)
            mapped = Float64(power[1] / POWER)
            println((;
                dep,
                tol,
                e,
                err = e - ref.electron,
                mapped,
                maperr = mapped - ref.mapped_electron,
                time = cost.time,
                bytes = cost.bytes,
            ))
            @test sum(power) == POWER
            @test H._tah_rf_integrated_power(case.mesh, density) == first(power)
            @test abs(e - ref.electron) < (tol == 1e-9 ? 2e-7 : 1e-5)
        end
    end
end
println("maxrss=", Sys.maxrss())
