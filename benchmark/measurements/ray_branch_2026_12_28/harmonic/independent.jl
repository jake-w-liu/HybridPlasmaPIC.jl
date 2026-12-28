using HybridPlasmaPIC, LinearAlgebra, Test
using HybridPlasmaPIC.Raycon
const R = HybridPlasmaPIC.Raycon
function bisect(f, lo, hi)
    bit = signbit(f(lo))
    @assert bit != signbit(f(hi))
    for _ = 1:231
        a = (lo + hi) / 2
        if signbit(f(a)) == bit
            lo = a
        else
            hi = a
        end
    end
    return (lo + hi) / 2
end
function stationary(a)
    length(a) == 2 && return [-a[1] / a[2]]
    d = BigFloat[i * a[i+1] for i = 1:length(a)-1]
    bounds = stationary(d)
    c = one(BigFloat) + maximum(abs.(a[1:end-1] ./ a[end]))
    pushfirst!(bounds, -c)
    push!(bounds, c)
    sort!(bounds)
    p(x) = evalpoly(x, Tuple(a))
    roots = BigFloat[]
    for (u, v) in zip(bounds[1:end-1], bounds[2:end])
        signbit(p(u)) == signbit(p(v)) || push!(roots, bisect(p, u, v))
    end
    return roots
end
function experiment(model, theta, guess, m, kphi)
    p = cmod_parameters(; model, kphi)
    eq, c = p.eq, p.cnst
    r0, tall = big(eq.r0), big(eq.elong)^2
    om, kf = big(p.omega), big(kphi)
    factor = big(eq.psin) / (big(eq.iaspr) * r0^2)^2
    S0 = big(0.4)
    st, ct = sincos(big(theta))
    coords(rho) = (r0 + rho * ct, -rho * st)
    label(r, z) = (r^2 * z^2 / tall + (r^2 - r0^2)^2 / 4) / (big(eq.iaspr) * r0^2)^2
    rho = bisect(t -> label(coords(t)...) - S0^2, big"0.", big"0.25")
    r, z = coords(rho)
    br = 2factor * r * z / tall
    bz = -factor * (r^2 - r0^2 + 2z^2 / tall)
    bf = big(eq.b0) * r0 / r
    b = sqrt(br^2 + bz^2 + bf^2)
    function determinant(k, w)
        kr = k * ct - m * st / rho
        kz = -k * st - m * ct / rho
        par = (c.c / w * (kr * br + kz * bz + kf * bf) / b)^2
        per = (c.c / w)^2 * (kr^2 + kz^2 + kf^2) - par
        S, D, P = one(r), zero(r), one(r)
        for i in eachindex(p.amass)
            n = p.n0[i] * (1 - p.na[i] * S0^2)^p.nb[i]
            q, mass = big(c.e) * p.acharge[i], big(c.mp) * p.amass[i]
            oc = q * b / mass
            term = n * q^2 / (mass * c.eps0 * (oc^2 - w^2))
            S += term
            D += oc / w * term
            P -= n * q^2 / (mass * c.eps0 * w^2)
        end
        a = par - S
        d = (a + per) * a - D^2
        model == :cld2x2 && return d
        return d * (per - P) - par * per * (a + per)
    end
    u = big.(collect(-2.0:2.0))
    poly = [t^i for t in u, i = 0:4] \ [determinant(t, om) for t in u]
    roots = stationary(poly)
    group = map(roots) do k
        h = big"1e-18"
        -(determinant(k + h, om) - determinant(k - h, om)) /
        (determinant(k, om + h) - determinant(k, om - h))
    end
    value = try
        y = launch_ray(p; s = 0.4, theta, kr = guess, kz = 0.0, m)
        y[3] * cos(theta) - y[4] * sin(theta)
    catch e
        e isa ArgumentError || rethrow()
        nothing
    end
    println((;
        model,
        theta,
        guess,
        m,
        kphi,
        roots = Float64.(roots),
        vgroup = Float64.(group),
        value,
    ))
    if value !== nothing
        @assert value <= 0
        @assert minimum(abs.(roots .- value)) < 1e-5
    end
end
setprecision(BigFloat, 256) do
    for model in (:cld2x2, :cld3x3),
        (theta, guess, m, kphi) in (
            (2.0, -31.5, 0, -10.0),
            (2.0, -31.5, -2, -30.0),
            (3.0, -1000.0, 0, -10.0),
            (2.0, -4390.2, -2, -5.0),
        )

        experiment(model, theta, guess, m, kphi)
    end
end
flush(stdout)
