# Share the native CIC stencil and the canonical scalar TSC basis. Both
# electrostatic gathers and the number scatter traverse this same support.
@inline function _ces_stencil(::_CH.CIC, x, L, dx, n)
    stencil, valid = _ch_stencil(x, L, dx, n)
    return stencil[1], valid
end

@inline function _ces_stencil(::_CH.TSC, x, L, dx, n)
    s = _CH._periodic_cell_position(x, L, dx)
    lower = floor(s)
    invalid = (0, (0.0, 0.0, 0.0))
    isfinite(s) && 0 <= lower <= n || return (invalid, false)
    base = unsafe_trunc(Int, lower)
    fraction = CUDA.sub_rn(s, lower)
    # Match CPU TSC's nearest-even center without rounding s+0.5 into a tie.
    center = (fraction > 0.5 || (fraction == 0.5 && isodd(base))) ? base + 1 : base
    center <= n || return (invalid, false)
    return (center - 1, _CH._tsc_weights(s, center, _CUDARNOps())), true
end

function _ces_deposit!(status, raw, x, weight, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds stencil, valid = _ces_stencil(shape, x[p], L, dx, n)
        if !valid
            _ch_flag!(status, 3, p, 0)
            return nothing
        end
        @inbounds w = weight[p]
        base, weights = stencil
        for o in eachindex(weights)
            factor = weights[o]
            value = CUDA.mul_rn(w, factor)
            if !_ch_supported(factor) ||
               !_ch_supported(value) ||
               _CH._deposition_product_lost(w, factor, value)
                _ch_flag!(status, 5, p, o)
                return nothing
            end
            node = _CH._wrapped_cell(base + o - 1, n)
            CUDA.atomic_add!(pointer(raw, node), value)
        end
    end
    return nothing
end

function _ces_accumulate!(status, rho, raw, charge, dx, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            value, lost = _CH._moment_candidate(raw[i], 1.0, dx, Val(:postscale), _CUDARNOps())
            part = _CH._charge_moment_parts(rho[i], charge, value, _CUDARNOps())
            if lost ||
               !_ch_supported(value) ||
               !_ch_supported(part.increment) ||
               _CH._deposition_product_lost(charge, value, part.increment) ||
               !_ch_supported(part.value)
                _ch_flag!(status, 5, i, 1)
            end
            rho[i] = part.value
        end
    end
    return nothing
end

@inline function _ces_gather(field, x, L, dx, n, shape)
    stencil, valid = _ces_stencil(shape, x, L, dx, n)
    valid || return (0.0, false)
    base, weights = stencil
    result = 0.0
    for o in eachindex(weights)
        node = _CH._wrapped_cell(base + o - 1, n)
        @inbounds value = field[node]
        factor = weights[o]
        product = CUDA.mul_rn(value, factor)
        if !_ch_supported(factor) ||
           !_ch_supported(product) ||
           _CH._deposition_product_lost(value, factor, product)
            return (0.0, false)
        end
        result = CUDA.add_rn(result, product)
        _ch_supported(result) || return (0.0, false)
    end
    return (result, true)
end

@inline function _ces_velocity(v, Ex, x, kick, L, dx, n, shape)
    _ch_zero(kick) && return (v, true)
    electric, valid = _ces_gather(Ex, x, L, dx, n, shape)
    valid || return (0.0, false)
    _ch_zero(electric) && return (v, true)
    delta = CUDA.mul_rn(kick, electric)
    if !_ch_supported(delta) || _CH._deposition_product_lost(kick, electric, delta)
        return (0.0, false)
    end
    value = CUDA.add_rn(v, delta)
    return (value, _ch_supported(value))
end

function _ces_kick_drift!(status, xnew, vxnew, x, vx, Ex, kick, h, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            half, valid = _ces_velocity(vx[p], Ex, x[p], kick, L, dx, n, shape)
            if !valid
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            displacement = CUDA.mul_rn(h, half)
            endpoint = CUDA.add_rn(x[p], displacement)
            if !_ch_supported(displacement) ||
               !_ch_supported(endpoint) ||
               _CH._deposition_product_lost(h, half, displacement)
                _ch_flag!(status, 4, p, 2)
                return nothing
            end
            wrapped = _CH._periodic_coordinate(endpoint, 0.0, L, L)
            if !(_ch_supported(wrapped) && 0 <= wrapped < L)
                _ch_flag!(status, 4, p, 3)
                return nothing
            end
            xnew[p], vxnew[p] = wrapped, half
        end
    end
    return nothing
end

function _ces_finish_kick!(status, vx, x, Ex, kick, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            value, valid = _ces_velocity(vx[p], Ex, x[p], kick, L, dx, n, shape)
            if !valid
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            vx[p] = value
        end
    end
    return nothing
end

# The projected modes are zero by policy. Every nonprojected product must
# resolve without underflow, like the resident FFT scaling and inverse store.
function _ces_poisson_mode!(status, out, charge, multiplier, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            value = charge[i]
            coefficient = imag(multiplier[i])
            if !isfinite(value)
                _ch_flag!(status, 8, i, 2)
                return nothing
            end
            if _ch_zero(coefficient)
                out[i] = zero(ComplexF64)
            else
                real_part = CUDA.mul_rn(-imag(value), coefficient)
                imaginary_part = CUDA.mul_rn(real(value), coefficient)
                if !_ch_supported(real_part) ||
                   !_ch_supported(imaginary_part) ||
                   _CH._deposition_product_lost(imag(value), coefficient, real_part) ||
                   _CH._deposition_product_lost(real(value), coefficient, imaginary_part)
                    _ch_flag!(status, 8, i, 2)
                end
                out[i] = ComplexF64(real_part, imaginary_part)
            end
        end
    end
    return nothing
end
