function scaledverification(T)
    p = ParticleSet{1,T}(1; q = -1, m = 1)
    n = 256
    mn = T(0.3)
    r = Xoshiro(1531)
    work = ntuple(_ -> zeros(T, 1), 3)
    maxerr = changed = cert = 0
    for k = 1:n
        shift = mod(k, 8)
        d = ldexp(floatmin(T), shift)
        v = (T(1.25) * d, T(1.25) * d, T(1.25) * d)
        scale = floatmin(T) / 8
        ax = mod1(k, 3)
        u = Base.setindex(v, v[ax] - scale, ax)
        g = v .- u
        m = mn / (1 + mn)
        c = 2rand(r, T) - 1
        t = rand(r, T)
        sy, cx = sincospi(2t)
        s = sqrt(1 - c * c)
        dir = (s * cx, s * sy, c)
        old = PriorTiny._neutral_tiny_scatter(v, u, g, m, mn, one(T), dir, t)
        got = H._neutral_tiny_scatter(v, u, g, m, mn, one(T), dir, t)
        y, x = sincos(2big(pi) * big(t))
        rho = sqrt(1 - big(c)^2)
        unit = (rho * x, rho * y, big(c))
        expected =
            T.((big.(v) .+ big(mn) .* big.(u) .+ (big(mn) * big(scale)) .* unit) ./ (1 + big(mn)))
        scaled = H._neutral_bounded_scatter(v ./ floatmin(T), u ./ floatmin(T), c, t, one(T), mn)
        cert += scaled !== nothing
        changed += got != old
        @assert got == expected (T, k, v, u, c, t, got, expected)
    end
    println((; T, n, cert, changed))
end
for T in (Float32, Float64)
    scaledverification(T)
end
function publiccheck(T)
    p = ParticleSet{1,T}(1; q = -1, m = 1)
    n = 512
    mn = T(0.3)
    work = ntuple(_ -> zeros(T, 1), 3)
    d = floatmin(T)
    v = (T(1.25) * d, T(1.25) * d, T(1.25) * d)
    scale = d / 8
    u = Base.setindex(v, v[1] - scale, 1)
    m = mn / (1 + mn)
    changed = 0
    for k = 1:n
        r = Xoshiro(k)
        ntuple(_ -> randn(r, T), 3)
        rand(r, T)
        c = 2rand(r, T) - 1
        t = rand(r, T)
        sy, cx = sincos(2T(pi) * t)
        s = sqrt(1 - c * c)
        dir = (s * cx, s * sy, c)
        old = PriorTiny._neutral_tiny_scatter(v, u, v .- u, m, mn, one(T), dir, t)
        actual = Xoshiro(k)
        foreach((arr, x) -> arr[1] = x, p.v, v)
        collide_neutral_mcc!(
            p,
            T(1024);
            nσ = inv(floatmin(T)),
            T_n = 0,
            m_n = mn,
            u_n = u,
            rng = actual,
            work,
        )
        @assert actual == r
        got = map(first, p.v)
        y, x = sincos(2big(pi) * big(t))
        rho = sqrt(1 - big(c)^2)
        unit = (rho * x, rho * y, big(c))
        expected =
            T.((big.(v) .+ big(mn) .* big.(u) .+ (big(mn) * big(scale)) .* unit) ./ (1 + big(mn)))
        changed += got != old
        got != old && changed == 1 && println((; T, k, old, got))
        @assert got == expected (T, k, v, u, c, t, got, expected)
    end
    println((; T, n, changed))
end
for T in (Float32, Float64)
    publiccheck(T)
end
