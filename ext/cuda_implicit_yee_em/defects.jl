# Every term is the rounded primary value plus an interval for the
# discarded part. The historical residuals form the restart receipt.
# This second gate prevents cancellation in that arithmetic from
# concealing a violation of the same endpoint tolerance.
@inline _ciy_exact(x) = (x, 0.0, 0.0)

@inline function _ciy_compensated_add(x, y)
    h, r = _cx_two_sum(x[1], y[1])
    lo = CUDA.add_rm(r, CUDA.add_rm(x[2], y[2]))
    hi = CUDA.add_rp(r, CUDA.add_rp(x[3], y[3]))
    return h, lo, hi
end

@inline _ciy_difference(x, y) = _ciy_compensated_add(x, (-y[1], -y[3], -y[2]))

@inline function _ciy_scale(a, x)
    h = CUDA.mul_rn(a, x[1])
    l, u = signbit(a) ? (x[3], x[2]) : (x[2], x[3])
    lo = CUDA.fma_rm(a, l, CUDA.fma_rm(a, x[1], -h))
    hi = CUDA.fma_rp(a, u, CUDA.fma_rp(a, x[1], -h))
    return h, lo, hi
end

@inline function _ciy_abs_bound(x)
    lo, hi = CUDA.add_rm(x[1], x[2]), CUDA.add_rp(x[1], x[3])
    return isfinite(lo) && isfinite(hi) ? max(abs(lo), abs(hi)) : Inf
end

# A lower bound on the scale keeps the relative tolerance conservative.
@inline function _ciy_abs_lower(x)
    return max(0.0, CUDA.add_rm(x[1], x[2]), -CUDA.add_rp(x[1], x[3]))
end

@inline function _ciy_balance_ok(a, b, atol, rtol)
    scale = max(1.0, _ciy_abs_lower(a), _ciy_abs_lower(b))
    return _ciy_abs_bound(_ciy_difference(a, b)) <= CUDA.fma_rm(rtol, scale, atol)
end

@inline function _ciy_mean(a, b)
    return _ciy_compensated_add(_ciy_scale(0.5, _ciy_exact(a)), _ciy_scale(0.5, _ciy_exact(b)))
end

# Preserve the scalar check on the actual gathered values. The second
# pass carries each independent gather enclosure through both products
# before subtracting, even when both fields pass a relative error test.
@inline _ciy_rotation(field::Float64, u, a, b, rel) = _ciy_scale(field, u)
@inline function _ciy_rotation(field, u, a, b, rel)
    rel !== nothing && return _ciy_scale(u[1], field)
    a == b && return _ciy_scale(a, field)
    half = _ciy_scale(0.5, field)
    return _ciy_compensated_add(_ciy_scale(a, half), _ciy_scale(b, half))
end

# The proper-velocity mover uses the represented discrete gradient.
# In the classical case retain the low part of the arithmetic mean.
@inline function _ciy_lorentz_bound(v0, v1, p, v, e, b, kick, rel)
    u = ntuple(Val(3)) do d
        @inbounds rel === nothing ? _ciy_mean(v0[d][p], v1[d][p]) : _ciy_exact(v[d])
    end
    result = 0.0
    @inbounds for d = 1:3
        j, k = _cye_next(d, 3), _cye_previous(d, 3)
        left = _ciy_rotation(b[k], u[j], v0[j][p], v1[j][p], rel)
        right = _ciy_rotation(b[j], u[k], v0[k][p], v1[k][p], rel)
        electric = e[d] isa Float64 ? _ciy_exact(e[d]) : e[d]
        force = _ciy_compensated_add(electric, _ciy_difference(left, right))
        change = _ciy_difference(_ciy_exact(v1[d][p]), _ciy_exact(v0[d][p]))
        defect = _ciy_difference(change, _ciy_scale(kick, force))
        result = max(result, CUDA.div_rp(_ciy_abs_bound(defect), max(1.0, abs(v0[d][p]))))
    end
    return result
end

@inline function _ciy_curl_bound(old, new, i, j, factor)
    @inbounds a = _ciy_mean(old[i], new[i])
    @inbounds b = _ciy_mean(old[j], new[j])
    return _ciy_scale(factor, _ciy_difference(a, b))
end

@inline function _ciy_maxwell_bound(E0, B0, E1, B1, impulse, d, i, j, k, electric, magnetic)
    @inbounds begin
        de = _ciy_difference(_ciy_exact(E1[d][i]), _ciy_exact(E0[d][i]))
        db = _ciy_difference(_ciy_exact(B1[d][i]), _ciy_exact(B0[d][i]))
        if d != 1
            other = 5 - d
            ce = _ciy_curl_bound(B0[other], B1[other], i, j, d == 2 ? -electric : electric)
            cb = _ciy_curl_bound(E0[other], E1[other], k, i, d == 2 ? magnetic : -magnetic)
            de, db = _ciy_difference(de, ce), _ciy_difference(db, cb)
        end
        de = _ciy_compensated_add(de, _ciy_exact(impulse[d][i]))
        return max(
            CUDA.div_rp(_ciy_abs_bound(de), max(1.0, abs(E0[d][i]))),
            CUDA.div_rp(_ciy_abs_bound(db), max(1.0, abs(B0[d][i]))),
        )
    end
end
