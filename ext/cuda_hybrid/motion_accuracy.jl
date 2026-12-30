# A cold start or a field node can span many velocity bins. When a bound
# built from different rows fails, evaluate the scalar first-order certificate
# on each device thread. Preserve the same operation order as the native kick.
# Explicit rounded products keep the compiler from contracting them with sums
# in the error-free transform. See src/particles/boris_accuracy.jl.
const _CHWord = _CH._BorisFirstOrder
struct _CHWordOps <: _CH._ScalarOps end
@inline function _CH._scalar_add(::_CHWordOps, a::_CHWord, b::_CHWord)
    s = CUDA.add_rn(a.value, b.value)
    t = CUDA.sub_rn(s, a.value)
    error = CUDA.add_rn(CUDA.sub_rn(a.value, CUDA.sub_rn(s, t)), CUDA.sub_rn(b.value, t))
    return _CHWord(s, error + (a.error + b.error))
end
@inline _CH._scalar_sub(ops::_CHWordOps, a::_CHWord, b::_CHWord) = _CH._scalar_add(ops, a, -b)
@inline function _CH._scalar_mul(::_CHWordOps, a::_CHWord, b::_CHWord)
    v = CUDA.mul_rn(a.value, b.value)
    return _CHWord(v, fma(a.value, b.value, -v) + (a.value * b.error + b.value * a.error))
end
@inline function _CH._scalar_div(::_CHWordOps, a::_CHWord, b::_CHWord)
    v = CUDA.div_rn(a.value, b.value)
    residual = fma(-v, b.value, a.value) + (a.error - v * b.error)
    return _CHWord(v, CUDA.div_rn(residual, b.value))
end
@inline _CH._scalar_add(ops::_CHWordOps, a::Int, b::_CHWord{T}) where {T} =
    _CH._scalar_add(ops, _CH._first_order(T(a)), b)
@inline _CH._scalar_div(ops::_CHWordOps, a::Int, b::_CHWord{T}) where {T} =
    _CH._scalar_div(ops, _CH._first_order(T(a)), b)
@inline _CH._scalar_div(ops::_CHWordOps, a::_CHWord{T}, b::Int) where {T} =
    _CH._scalar_div(ops, a, _CH._first_order(T(b)))

# Near underflow the sum of squares can vanish although every nonzero
# component is normal. The largest component still bounds the Euclidean
# norm from below. Retain all coefficient, error and range checks.
@inline function _ch_motion_norm_lower(x)
    lower = _CH._boris_norm_lower(x)
    return iszero(lower) ? max(abs(x[1]), abs(x[2]), abs(x[3])) : lower
end

@inline function _ch_kick_certified(u, e, b, factor, dt, ::Val{:boris})
    v, parts = _CH._boris_kick_parts(u..., e..., b..., factor.qm, dt, _CUDARNOps())
    _CH._boris_kick_in_range(v, parts, u..., factor.qm, dt) || return false
    _CH._first_order_at_rest(u, e, factor, dt) && return true
    qm, normal = _CH._first_order_factor(factor)
    _CH._first_order_half_step(parts[1], normal, factor, dt) && parts[8] <= one(dt) || return false
    inputs = map(_CH._first_order, (u..., e..., b...))
    out, _ = _CH._boris_kick_parts(inputs..., qm, _CH._first_order(dt), _CHWordOps())
    lower = max(_ch_motion_norm_lower(u), _ch_motion_norm_lower((parts[2], parts[3], parts[4])))
    return all(map((w, x) -> isequal(w.value, x), out, v)) && _CH._first_order_within(out, lower)
end

@inline function _ch_kick_certified(u, e, b, factor, h::T, mode) where {T}
    _CH._first_order_at_rest(u, e, factor, h) && return true
    ops = _CHWordOps()
    qm, normal = _CH._first_order_factor(factor)
    coefficient = _CH._scalar_mul(ops, _CH._first_order(h), qm)
    hq = coefficient.value
    normal && abs(hq) >= floatmin(T) / eps(T) || return false
    v, parts = _CH._euler_kick_parts(u..., e..., b..., hq, mode, _CUDARNOps())
    _CH._euler_kick_in_range(v, parts, u, h, factor.qm, hq) || return false
    inputs = map(_CH._first_order, (u..., e..., b...))
    out, _ = _CH._euler_kick_parts(inputs..., coefficient, mode, ops)
    speed, electric, magnetic = map(_ch_motion_norm_lower, (u, e, b))
    lower = max(speed, abs(hq) * max(electric, speed * magnetic))
    return all(map((w, x) -> isequal(w.value, x), out, v)) && _CH._first_order_within(out, lower)
end

function _ch_verify_motion!(status, v, E, B, factor, dt, mode, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            u = (v[1][p], v[2][p], v[3][p])
            e = (E[1][p], E[2][p], E[3][p])
            b = (B[1][p], B[2][p], B[3][p])
            _ch_kick_certified(u, e, b, factor, dt, mode) || _ch_flag!(status, 4, p, 0)
        end
    end
    return nothing
end

function _ch_boris_admission(st, w, v, hk, factor, kick, scales)
    admitted, bound = _CH._boris_batch_admission(hk, factor, kick, scales...)
    admitted && return true, bound
    range, _ = _CH._boris_batch_certificate(hk, factor.qm, kick, scales...)
    range || return false, bound
    _ch_launch!(
        st,
        "per-particle Boris certificate",
        _ch_verify_motion!,
        length(v[1]),
        v,
        w.Ep,
        w.Bp,
        factor,
        kick,
        Val(:boris),
    )
    return true, bound
end
