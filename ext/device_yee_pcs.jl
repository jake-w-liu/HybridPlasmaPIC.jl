# PCS cardinal weights on the floor chart. Faces have the degree-lowered
# cloud, so dS_j/df is the preceding face weight minus the following one.
# Each backend supplies two checked native operations returning (value, ok).
@inline function _dyee_pcs_weights(f::T, add, mul) where {T}
    unit, half, sixth = one(T), T(0.5), one(T) / T(6)
    l, okl = add(unit, -f)
    l2, okl2 = mul(l, l)
    r2, okr2 = mul(f, f)
    mix, okmix = mul(l, f)
    bias, okbias = add(unit, mix)
    l3, okl3 = mul(l2, l)
    r3, okr3 = mul(r2, f)
    ls, okls = mul(l, bias)
    rs, okrs = mul(f, bias)
    lc, oklc = mul(T(3), ls)
    rc, okrc = mul(T(3), rs)
    li, okli = add(unit, lc)
    ri, okri = add(unit, rc)
    s0, oks0 = mul(sixth, l3)
    s1, oks1 = mul(sixth, li)
    s2, oks2 = mul(sixth, ri)
    s3, oks3 = mul(sixth, r3)
    w0, okw0 = mul(half, l2)
    w1, okw1 = add(half, mix)
    w2, okw2 = mul(half, r2)
    valid =
        okl &&
        okl2 &&
        okr2 &&
        okmix &&
        okbias &&
        okl3 &&
        okr3 &&
        okls &&
        okrs &&
        oklc &&
        okrc &&
        okli &&
        okri &&
        oks0 &&
        oks1 &&
        oks2 &&
        oks3 &&
        okw0 &&
        okw1 &&
        okw2
    return (s0, s1, s2, s3), (w0, w1, w2), valid
end

@inline function _dyee_pcs_simpson(a::T, m::T, b::T, add, mul) where {T}
    endpoints, summed = add(a, b)
    middle, scaled = mul(T(4), m)
    combined, added = add(endpoints, middle)
    value, averaged = mul(one(T) / T(6), combined)
    return value, summed && scaled && added && averaged
end

# The normalized Simpson rule integrates every PCS node and face polynomial
# exactly within the represented chart, in exact arithmetic.
@inline function _dyee_pcs_path_means(a::T, b::T, add, mul) where {T}
    na, fa, oka = _dyee_pcs_weights(a, add, mul)
    a == b && return na, fa, oka
    endpoint_sum, summed = add(a, b)
    mid, centered = mul(T(0.5), endpoint_sum)
    nm, fm, okm = _dyee_pcs_weights(mid, add, mul)
    nb, fb, okb = _dyee_pcs_weights(b, add, mul)
    nodes = map((x, y, z) -> _dyee_pcs_simpson(x, y, z, add, mul), na, nm, nb)
    faces = map((x, y, z) -> _dyee_pcs_simpson(x, y, z, add, mul), fa, fm, fb)
    valid = oka && summed && centered && okm && okb && all(last, nodes) && all(last, faces)
    return map(first, nodes), map(first, faces), valid
end

@inline function _dyee_pcs_path_admitted(crossing, a, b, displacement)
    if crossing == 0
        return a == b || (b > a ? displacement > 0 : displacement < 0)
    end
    return (crossing == 1 && b < a && displacement > 0) ||
           (crossing == -1 && b > a && displacement < 0)
end
