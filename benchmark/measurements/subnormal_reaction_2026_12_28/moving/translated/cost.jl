module PriorTiny
using HybridPlasmaPIC: _IEEEFloat, _neutral_precise_scatter
const source = read(joinpath(@__DIR__, "initial.jl"), String)
const a = first(findfirst("function _neutral_tiny_scatter(", source))
const b = first(findnext("\nend\n", source, a)) + 3
include_string(@__MODULE__, source[a:b], "earlier_tiny.jl")
end
function visits(f, records)
    s = 0.0
    for x in records
        y = f(x...)
        s += sum(Float64, y)
    end
    return s
end
function cost(T, mode; n = (mode === :edge ? 256 : 4096))
    q = nextfloat(zero(T))
    mn = T(0.3)
    mp = one(T)
    mu = mn / (one(T) + mn)
    rng = Xoshiro(8388)
    data = map(1:n) do k
        x = rand(rng, T)
        t = rand(rng, T)
        z = 2x - 1
        s = sqrt(1 - z^2)
        sy, cx = sincospi(2t)
        dir = (s * cx, s * sy, z)
        drift = mode === :large ? one(T) : T(1.25) * floatmin(T)
        g0 = mode === :edge ? floatmin(T) / 8 : 32q
        v = (drift, drift, drift)
        u = (drift - g0, drift, drift)
        if mode === :large
            u = (zero(T), drift, drift)
            mn = 32q
            mu = mn
        end
        (v, u, v .- u, mu, mn, mp, dir, t)
    end
    fs = (PriorTiny._neutral_tiny_scatter, H._neutral_tiny_scatter)
    for f in fs
        visits(f, data)
    end
    # Both orders and the median of seven calls after warmup.
    bytes = map(f -> @allocated(visits(f, data)), fs)
    times = zeros(2, 7)
    for j = 1:7, i in (iseven(j) ? (1, 2) : (2, 1))
        times[i, j] = 1e6 * @elapsed visits(fs[i], data)
    end
    med = map(i -> sort(times[i, :])[4], (1, 2))
    mismatches = count(data) do r
        fs[1](r...) != fs[2](r...)
    end
    println((; T, mode, n, bytes, median_us = med, mismatches))
end
for T in (Float32, Float64), mode in (:large, :tiny, :edge)
    cost(T, mode)
end
@show Sys.maxrss()
