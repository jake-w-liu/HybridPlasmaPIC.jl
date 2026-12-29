# Three rounded ratios, their squares and two positive additions bound the
# relative norm error by fewer than sixteen epsilons. The conservative margin
# certifies physical subluminality of the stored operands without an on-device
# exact-arithmetic fallback. Underflow in this norm adds only subnormal quanta.
const _CYE_MAX_BETA2 = 1.0 - 16eps(Float64)

@inline function _cye_rel_norm2(a)
    x, y, z = a
    xy = CUDA.add_rn(CUDA.mul_rn(x, x), CUDA.mul_rn(y, y))
    return CUDA.add_rn(xy, CUDA.mul_rn(z, z))
end

@inline function _cye_rel_beta(v, c)
    allowed = all(x -> _ch_supported(x) && abs(x) < c, v)
    allowed || return (0.0, 0.0, 0.0), 0.0, false
    beta = map(x -> CUDA.div_rn(x, c), v)
    beta2 = _cye_rel_norm2(beta)
    return beta, beta2, beta2 <= _CYE_MAX_BETA2
end

function _cye_rel_velocities!(status, v, c, count)
    p = _ch_index()
    if p <= count
        @inbounds velocity = (v[1][p], v[2][p], v[3][p])
        _, _, valid = _cye_rel_beta(velocity, c)
        valid || _ch_flag!(status, 6, p, 1)
    end
    return nothing
end

function _cye_rel_particle_values!(status, x, v, weight, L, c, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            position, w = x[p], weight[p]
            velocity = (v[1][p], v[2][p], v[3][p])
            _ch_supported(position) && 0 <= position < L || _ch_flag!(status, 1, p, 1)
            _ch_supported(w) && w >= 0 || _ch_flag!(status, 1, p, 5)
            _, _, valid = _cye_rel_beta(velocity, c)
            valid || _ch_flag!(status, 6, p, 1)
        end
    end
    return nothing
end

@inline function _cye_rel_square_words(x)
    product = CUDA.mul_rn(x, x)
    return product, CUDA.fma_rn(x, x, -product)
end

# Power-of-two scaling keeps the light-speed square and leading particle
# squares in a normal range. Evaluate the fast-particle gap from original
# velocity components, including their square residuals, before taking sqrt.
@inline function _cye_rel_gamma(v, beta2, light, power)
    beta2 <= 0.5 && return CUDA.div_rn(1.0, sqrt(CUDA.sub_rn(1.0, beta2)))
    c = _cye_rel_square_words(light)
    a, b, d = map(x -> _cye_rel_square_words(ldexp(x, -power)), v)
    hi, lo = _CH._eft_sum_dd((c[2], c[1], -a[2], -a[1], -b[2], -b[1], -d[2], -d[1]))
    gap = CUDA.add_rn(hi, lo)
    return gap > 0 ? CUDA.div_rn(light, sqrt(gap)) : NaN
end

@inline function _cye_rel_div(a, b)
    value = CUDA.div_rn(a, b)
    return value, _ch_supported(value) && (_ch_zero(a) || !_ch_zero(value))
end

@inline function _cye_rel_scale(f, v)
    x, okx = _cye_product(f, v[1])
    y, oky = _cye_product(f, v[2])
    z, okz = _cye_product(f, v[3])
    return (x, y, z), okx && oky && okz
end

@inline function _cye_rel_add(a, b)
    x, okx = _cye_sum(a[1], b[1])
    y, oky = _cye_sum(a[2], b[2])
    z, okz = _cye_sum(a[3], b[3])
    return (x, y, z), okx && oky && okz
end

@inline function _cye_rel_cross_row(a, b, c, d)
    first, ok1 = _cye_product(a, b)
    second, ok2 = _cye_product(c, d)
    result, ok3 = _cye_sum(first, -second)
    return result, ok1 && ok2 && ok3
end

@inline function _cye_rel_cross(a, b)
    x, okx = _cye_rel_cross_row(a[2], b[3], a[3], b[2])
    y, oky = _cye_rel_cross_row(a[3], b[1], a[1], b[3])
    z, okz = _cye_rel_cross_row(a[1], b[2], a[2], b[1])
    return (x, y, z), okx && oky && okz
end

# Normalized proper velocity w = gamma*v/c. Magnetic factors use physical B;
# electric factors incorporate the additional c inverse of this velocity unit.
@inline function _cye_rel_kick(v, E, B, electric, magnetic, c, light, power)
    beta, beta2, admitted = _cye_rel_beta(v, c)
    admitted || return v, false
    all(_ch_zero, E) && all(_ch_zero, B) && return v, true
    all(i -> _ch_supported(beta[i]) && (_ch_zero(v[i]) || !_ch_zero(beta[i])), 1:3) ||
        return v, false
    gamma = _cye_rel_gamma(v, beta2, light, power)
    _ch_supported(gamma) && gamma >= 1 || return v, false
    w, okw = _cye_rel_scale(gamma, beta)
    electric_kick, oke = _cye_rel_scale(electric, E)
    minus, okm = _cye_rel_add(w, electric_kick)
    magnetic_kick, okb = _cye_rel_scale(magnetic, B)
    gm = sqrt(CUDA.add_rn(1.0, _cye_rel_norm2(minus)))
    okw && oke && okm && okb && _ch_supported(gm) || return v, false
    tx, okx = _cye_rel_div(magnetic_kick[1], gm)
    ty, oky = _cye_rel_div(magnetic_kick[2], gm)
    tz, okz = _cye_rel_div(magnetic_kick[3], gm)
    t = (tx, ty, tz)
    denominator = CUDA.add_rn(1.0, _cye_rel_norm2(t))
    scale, oks = _cye_rel_div(2.0, denominator)
    okx && oky && okz && oks && _ch_supported(denominator) || return v, false
    s, oks = _cye_rel_scale(scale, t)
    cross_t, okt = _cye_rel_cross(minus, t)
    rotated, okr = _cye_rel_add(minus, cross_t)
    cross_s, okc = _cye_rel_cross(rotated, s)
    plus, okp = _cye_rel_add(minus, cross_s)
    final, okf = _cye_rel_add(plus, electric_kick)
    gf = sqrt(CUDA.add_rn(1.0, _cye_rel_norm2(final)))
    oks && okt && okr && okc && okp && okf && _ch_supported(gf) || return v, false
    x, okx = _cye_rel_div(final[1], gf)
    y, oky = _cye_rel_div(final[2], gf)
    z, okz = _cye_rel_div(final[3], gf)
    result, okv = _cye_rel_scale(c, (x, y, z))
    _, _, subluminal = _cye_rel_beta(result, c)
    return result, okx && oky && okz && okv && subluminal
end

function _cye_rel_boris!(status, out, v, E, B, electric, magnetic, c, light, power, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            velocity = (v[1][p], v[2][p], v[3][p])
            e = (E[1][p], E[2][p], E[3][p])
            b = (B[1][p], B[2][p], B[3][p])
            result, valid = _cye_rel_kick(velocity, e, b, electric, magnetic, c, light, power)
            if valid
                out[1][p], out[2][p], out[3][p] = result
            else
                _ch_flag!(status, 6, p, 2)
            end
        end
    end
    return nothing
end

function _cye_replay_drift!(status, xnew, x, vx, h, L, dx, offsets, count)
    p = _ch_index()
    if p <= count
        @inbounds wrapped, _, _, failure = _cye_drift_endpoint(x[p], vx[p], h, L, dx, offsets, p)
        if iszero(failure)
            @inbounds xnew[p] = wrapped
        else
            _ch_flag!(status, 4, p, failure)
        end
    end
    return nothing
end
