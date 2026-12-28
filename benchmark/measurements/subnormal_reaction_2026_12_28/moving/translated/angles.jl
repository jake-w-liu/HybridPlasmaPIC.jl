include("check.jl")
# Quadrants with a reduced argument smaller than a full quarter turn;
# arbitrary angles are measured from the nearest pole independently.
function reftrig(t)
    n = floor(Int, 4big(t))
    f = 4big(t) - n
    y, x = if iszero(f)
        (big(0.0), big(1.0))
    elseif f == 1 // 2
        (sqrt(big(0.5)), sqrt(big(0.5)))
    else
        sincos(f * big(pi) / 2)
    end
    n == 1 && return -y, x
    n == 2 && return -x, -y
    n == 3 && return y, -x
    return x, y
end
function trigtest(T)
    r = Xoshiro(16315)
    tests = rand(r, T, 8192)
    for t = 0:8
        z = T(t / 8)
        for j in (-3, -1, 0, 1, 3)
            d = nextfloat(z, j)
            0 <= d < 1 && push!(tests, d)
        end
    end
    append!(tests, T[floatmin(T), eps(T), sqrt(eps(T)), prevfloat(one(T))])
    firstworst = 0.0
    ambiguous = 0
    for t in tests
        got = H._neutral_bounded_azimuth(t)
        for (z, a) in zip(got, reftrig(t))
            if isinf(z.error)
                ambiguous += 1
                continue
            end
            err = abs(a - sum(big.(z.value)))
            @assert err <= z.error (T, t, a, z, err)
            !iszero(z.error) && (firstworst = max(firstworst, Float64(err / z.error)))
        end
    end
    println((; T, angles = length(tests), ambiguous, firstworst))
end
function scatterref(v, u, mp, mn, z, t)
    x, y = reftrig(t)
    r = sqrt(1 - big(z)^2)
    dir = (r * x, r * y, big(z))
    a, b = big(mp), big(mn)
    speed = sqrt(sum(abs2, big.(v) .- big.(u)))
    out = (a .* big.(v) .+ b .* big.(u) .+ (b * speed) .* dir) ./ (a + b)
    return dir, out
end
function scattertest(T)
    gas = Xoshiro(8166)
    count = certain = exact = ambiguous = 0
    for i = 1:512, (mp, mn) in ((1, 1), (1, 1836), (1, 72945), (1 // 1836, 1), (2, 3))
        mp, mn = T(mp), T(mn)
        z = 2rand(gas, T) - 1
        t = rand(gas, T)
        if i <= 8
            t = T((i - 1) / 8)
            z = T(0)
        elseif i <= 16
            z = isodd(i) ? -prevfloat(one(T)) : prevfloat(one(T))
        end
        v, u = ntuple(_ -> ntuple(_ -> T(randn(gas)), 3), 2)
        dir, p = scatterref(v, u, mp, mn, z, t)
        if isodd(i)
            target = mod1(i, 3)
            shift = T(p[target])
            v = Base.setindex(v, v[target] - shift, target)
            u = Base.setindex(u, u[target] - shift, target)
            dir, p = scatterref(v, u, mp, mn, z, t)
        end
        reference = T.(p)
        got = H._neutral_bounded_scatter(v, u, z, t, mp, mn)
        if got === nothing
            ambiguous += 1
        else
            @assert got == reference (T, i, v, u, z, t, got, reference)
            certain += 1
        end
        exactout = H._neutral_exact_scatter(v, u, T.(dir), t, mp, mn)
        @assert exactout == reference (T, i, v, u, z, t, exactout, reference)
        out = H._neutral_precise_scatter(v, u, T.(dir), t, mp, mn)
        @assert out == exactout
        exact += 1
        count += 1
    end
    println((; T, count, exact, certain, ambiguous))
end
setprecision(BigFloat, 512) do
    for T in (Float32, Float64)
        trigtest(T)
        scattertest(T)
    end
end
include(
    joinpath(
        pwd(),
        "benchmark/measurements/subnormal_reaction_2026_12_28/relative/typical_after.jl",
    ),
)
@show Sys.maxrss()
