# Independent direct real-space B-spline scatter, inverse DFT, and analytic OU.
const Q174 = Rational{BigInt}
function knot174(x, p)
    y = abs(x)
    p == 1 && return max(1 - y, 0.0)
    p == 2 && return y <= 0.5 ? 0.75 - y * y : 0.5 * max(1.5 - y, 0.0)^2
    return y < 1 ? (2.0 / 3.0 - y^2 + y^3 / 2) : max(2 - y, 0.0)^3 / 6
end
function spread174(x, n, p)
    w = zeros(Float64, n)
    p == 0 && (w[mod(floor(Int, x + 0.5), n)+1] = 1; return w)
    for j = floor(Int, x)-2:floor(Int, x)+2
        w[mod(j, n)+1] += knot174(x - j, p)
    end
    return w
end
function grid174(pos, n, p)
    weights = map(spread174, pos, n, ntuple(_ -> p, length(n)))
    return [prod(weights[d][I[d]] for d in eachindex(n)) for I in CartesianIndices(n)]
end
function solve174(rows, n, p, x, bg)
    rho = fill(Float64(bg), n)
    for s = 1:2, i in axes(x[s], 2)
        rho .+= Float64(rows[s].q) * rows[s].weight[i] .* grid174(Tuple(x[s][:, i]), n, p)
    end
    E = ntuple(_ -> zeros(n), 3)
    for K in CartesianIndices(n)
        j = Tuple(K) .- 1
        f = ntuple(
            d -> n[d] == 2 * j[d] ? 0.0 : (j[d] > n[d] ÷ 2 ? j[d] - n[d] : j[d]) / n[d],
            length(n),
        )
        k = 2pi .* f
        q2 = sum(abs2, k)
        iszero(q2) && continue
        basis = [
            cispi(2 * sum(j[d] * (I[d] - 1) / n[d] for d = 1:length(n))) for
            I in CartesianIndices(n)
        ]
        c = sum(conj.(basis) .* rho) / length(rho)
        for d = 1:length(n)
            E[d] .+= real.((-im * k[d] / q2 * c) .* basis)
        end
    end
    return rho, E
end
function force174(E, pos, n, p)
    g = grid174(Tuple(pos), n, p)
    return [sum(g .* E[d]) for d = 1:3]
end
function phil174(key, a, b, c, d)
    kl, kh = UInt64(key) % UInt32, UInt32(UInt64(key) >> 32)
    A, B, C, D = UInt32(a), UInt32(b), UInt32(c), UInt32(d)
    for t = 0:9
        U = UInt64(0xd2511f53) * A
        V = UInt64(0xcd9e8d57) * C
        A, B, C, D = UInt32(V >> 32) ⊻ B ⊻ (kl + UInt32(t) * 0x9e3779b9),
        V % UInt32,
        UInt32(U >> 32) ⊻ D ⊻ (kh + UInt32(t) * 0xbb67ae85),
        U % UInt32
    end
    return (UInt64(A) << 32 | B, UInt64(C) << 32 | D)
end
function slot174(seed, slot, lane, code)
    return first(phil174(seed, slot % UInt32, UInt64(slot) >> 32, lane, code))
end
function coord174(seed, slot, d, L)
    x = typeof(L)(Float64(slot174(seed, slot, d, 0x50414952) >> 11) * 2.0^-53 * Float64(L))
    return x == L ? zero(L) : x
end
life174(seed, i) = -log((Float64(slot174(seed, i, 0, 0x50484f54) >> 12) + 0.5) * 2.0^-52)
function direction174(seed, i)
    for t = 0:99
        draw = slot174(seed, i, t, 0x5245434f)
        q = Int((draw >> 32) & 3)
        q == 3 || return (q + 1, isodd(draw) ? -1 : 1)
    end
    error("invalid draw")
end
function mix174(x::UInt64)
    f = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    g = (f ⊻ (f >> 27)) * 0x94d049bb133111eb
    return g ⊻ (g >> 31)
end
function bathkey174(seed, epoch = 0)
    key = mix174(UInt64(seed) ⊻ 0x4850494350484c31)
    for salt in (0x4355444145534f55, UInt64(epoch))
        key = mix174((key + 0x9e3779b97f4a7c15) ⊻ salt)
    end
    return key
end
function sample174(seed, s, i, k, d)
    a, b = phil174(bathkey174(seed), d - 1, 65537 * s, i, k)
    u, v = (a >> 11) * 2.0^-53, (b >> 11) * 2.0^-53
    @assert u > 0
    return sqrt(-2log(u)) * cospi(2v)
end
function expected174(old, params, s, i, k, d, m, h)
    ν = params.frequency[s]
    iszero(ν) && return old
    return exp(-ν * h) * old +
           sqrt((-expm1(-2ν * h)) * params.temperature / m) * sample174(params.seed, s, i, k, d)
end
function matrix174(vec)
    return permutedims(reduce(hcat, collect(vec)))
end
function tally174(before, after, rows)
    K = zero(Q174)
    P = zeros(Q174, 3)
    for s = 1:2, i in axes(before[s], 2), d = 1:3
        factor = Q174(rows[s].m) * Q174(rows[s].weight[i])
        v1 = Q174(before[s][d, i])
        v2 = Q174(after[s][d, i])
        K += factor * (v2^2 - v1^2) / 2
        P[d] += factor * (v2 - v1)
    end
    return (K, Tuple(P))
end
@assert phil174(0, 0, 0, 0, 0) == (0x6627e8d5e169c58d, 0xbc57ac4c9b00dbd8)
@assert all(
    isapprox(sum(spread174(x, n, p)), 1; atol = 8e-16) for x in (0.0, 0.5, 2.75, 1.9375),
    n in (2, 3, 4), p = 0:3
)
println("independent oracle sanity checked")
