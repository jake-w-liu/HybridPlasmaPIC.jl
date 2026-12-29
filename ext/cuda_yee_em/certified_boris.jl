# Native Boris with a distinct absolute forward-error bound for each
# marker and component. The centre is always the unmodified native
# operation in the shared Boris formula. All radii round outwards.
struct _CYEBorisWord{T<:_CXReal} <: Number
    value::T
    radius::T
end

@inline _cye_point(x) = _CYEBorisWord(x, zero(x))
@inline function _cye_residual(a, b, c)
    return max(abs(CUDA.fma_rm(a, b, c)), abs(CUDA.fma_rp(a, b, c)))
end

@inline function Base.:+(x::_CYEBorisWord, y::_CYEBorisWord)
    # TwoSum recovers the exact residual of a finite rounded sum.
    a, b = x.value, y.value
    s = CUDA.add_rn(a, b)
    v = CUDA.sub_rn(s, a)
    e = CUDA.add_rn(CUDA.sub_rn(a, CUDA.sub_rn(s, v)), CUDA.sub_rn(b, v))
    return _CYEBorisWord(s, CUDA.add_rp(abs(e), CUDA.add_rp(x.radius, y.radius)))
end

@inline Base.:-(x::_CYEBorisWord, y::_CYEBorisWord) = x + _CYEBorisWord(-y.value, y.radius)
@inline Base.:+(a::Int, b::_CYEBorisWord) = _cye_point(oftype(b.value, a)) + b

@inline function Base.:*(x::_CYEBorisWord, y::_CYEBorisWord)
    a, b = x.value, y.value
    r = CUDA.mul_rn(a, b)
    radius = _cye_residual(a, b, -r)
    radius = CUDA.fma_rp(abs(a), y.radius, radius)
    radius = CUDA.fma_rp(abs(b), x.radius, radius)
    return _CYEBorisWord(r, CUDA.fma_rp(x.radius, y.radius, radius))
end

@inline function Base.:/(x::_CYEBorisWord, y::_CYEBorisWord)
    # For q = RN(a/b), the numerator of the error is
    # a - q b + delta_a - q delta_b, over b + delta_b.
    a, b = x.value, y.value
    q = CUDA.div_rn(a, b)
    den = CUDA.sub_rm(abs(b), y.radius)
    num = CUDA.add_rp(_cye_residual(-q, b, a), x.radius)
    r = CUDA.fma_rp(abs(q), y.radius, num)
    return _CYEBorisWord(q, den > 0 ? CUDA.div_rp(r, den) : oftype(q, Inf))
end
@inline Base.:/(a::Int, b::_CYEBorisWord) = _cye_point(oftype(b.value, a)) / b
@inline Base.:/(a::_CYEBorisWord, b::Int) = a / _cye_point(oftype(a.value, b))

# An ulp budget alone cannot distinguish a last-binade rounding error
# from an exact velocity that would round to infinity. Compare to the
# first overflowing midpoint without representing the midpoint itself.
@inline function _cye_finite_endpoint(a::_CYEBorisWord{T}) where {T}
    margin = CUDA.sub_rm(floatmax(T), abs(a.value))
    half_spacing = T === Float32 ? Float32(0x1p103) : 0x1p970
    return a.radius < CUDA.add_rm(margin, half_spacing)
end

@inline function _cye_local_kick(v, E, B, q, m, half)
    factor = _cye_point(q) / _cye_point(m)
    words, parts =
        _CH._boris_kick_parts(map(_cye_point, (v..., E..., B...))..., factor, _cye_point(half))
    native = map(a -> a.value, words)
    stages = map(a -> a.value, parts)
    # Guard the native path independently of the accuracy certificate.
    valid =
        _CH._boris_kick_in_range(native, stages, v..., factor.value, half) &&
        all(_ch_supported, native) &&
        all(_cye_finite_endpoint, words)
    # max(abs(v_i), lower(abs(h E_i))) bounds the exact Euclidean
    # operation scale from below. Its binade thus gives a safe four-ulp
    # budget even at a power-of-two boundary and through cancellation.
    scale = max(abs(v[1]), abs(v[2]), abs(v[3]))
    for i = 2:4
        scale = max(scale, CUDA.sub_rm(abs(parts[i].value), parts[i].radius))
    end
    if scale >= floatmin(typeof(scale))
        power = Int(_cesr_exponent(Float64(scale))) - precision(typeof(scale)) + 3
        bound = ldexp(1.0, power)
        valid &= all(a -> a.radius <= bound, words)
    else
        valid &= all(iszero, v) && all(iszero, E)
    end
    return native, valid
end

function _cye_particle_kick!(status, out, v, x, E, B, L, dx, n, shape, q, m, half, count)
    p = _ch_index()
    if p <= count
        @inbounds cell, f, valid = _cye_force_location(shape, x[p], L, dx, n)
        if !valid
            _ch_flag!(status, 3, p, 0)
            return nothing
        end
        electric, magnetic, resolved = _cye_forces(shape, E, B, cell, f, n)
        resolved || _ch_flag!(status, 3, p, 1)
        @inbounds u = (v[1][p], v[2][p], v[3][p])
        result, ok = _cye_local_kick(u, electric, magnetic, q, m, half)
        ok || _ch_flag!(status, 4, p, 1)
        @inbounds for d = 1:3
            out[d][p] = result[d]
        end
    end
    return nothing
end
