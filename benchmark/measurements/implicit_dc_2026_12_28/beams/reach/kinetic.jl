# Meet in the middle over represented axial velocity endpoints. The
# benchmark starts with six mobile markers and zero transverse motion.
# No assumption about the current, projection, or nonlinear iteration
# can make the best kinetic discrepancy smaller within this velocity box.
const U = Int128(1) << 24
const KDEN = 2U^2

function energy_terms(mass, old, endpoint, radius)
    M = Int128(mass)
    a = Int128(old * U)
    @assert 0 <= M <= Int128(1) << 50 && abs(a) <= 2U
    # With six terms bounded by 2^100 each, Int128 accumulation is exact.
    first = -floor32(-endpoint + radius)
    last = floor32(endpoint + radius)
    @assert first <= last && 1 // 2 <= abs(first) <= 2 && 1 // 2 <= abs(last) <= 2
    terms = Int128[]
    x = first
    while x <= last
        b = Int128(Float64(x) * U)
        @assert abs(RowQ(b) / U - endpoint) <= radius
        push!(terms, M * (b^2 - a^2))
        x = nextfloat(x)
    end
    return terms
end

function kinetic_limits(ref, radius)
    K = RowQ(ref.DK)
    terms = map(4:9) do i
        m = RowQ(ref.weight[i]) * RowQ(ref.m[i])
        energy_terms(m, RowQ(ref.v0[i]), RowQ(ref.v1[i]), radius)
    end
    partial(a, b, c) = sort!([i + j + k for i in a for j in b for k in c])
    a, b = partial(terms[1:3]...), partial(terms[4:6]...)
    target = floor(Int128, K * KDEN)
    # Find both sides of K exactly, then take the smaller distance.
    i, j = 1, length(b)
    below = above = nothing
    while i <= length(a) && j > 0
        s = a[i] + b[j]
        if s <= target
            if below === nothing || below < s
                below = s
            end
            i += 1
        else
            if above === nothing || s < above
                above = s
            end
            j -= 1
        end
    end
    err = minimum(abs(RowQ(v) / KDEN - K) for v in (below, above) if v !== nothing)
    return (
        error = err,
        states = length(a) * length(b),
        lo = RowQ(first(a) + first(b)) / KDEN,
        hi = RowQ(last(a) + last(b)) / KDEN,
    )
end
