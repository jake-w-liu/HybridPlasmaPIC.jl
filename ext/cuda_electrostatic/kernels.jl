@inline function _ces_stencil(shape, x, L, dx, n)
    stencil, valid = _ch_stencil(shape, x, L, dx, n)
    return stencil[1], valid
end

@inline function _ces_deposit_row!(status, raw, x, w, p, L, dx, n, shape)
    stencil, valid = _ces_stencil(shape, x, L, dx, n)
    if !valid
        _ch_flag!(status, 3, p, 0)
        return nothing
    end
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
    return nothing
end

function _ces_deposit!(status, raw, x, weight, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds _ces_deposit_row!(status, raw, x[p], weight[p], p, L, dx, n, shape)
    end
    return nothing
end

function _ces_deposit_pair_inventory!(
    status,
    raw,
    x,
    other,
    weight,
    opening,
    other_opening,
    L,
    dx,
    n,
    shape,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            coordinate = x[p]
            if p <= opening || coordinate != other[other_opening+p-opening]
                _ces_deposit_row!(status, raw, coordinate, weight[p], p, L, dx, n, shape)
            end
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
            endpoint = _ch_drift_position(x[p], half, h, L, displacement)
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

# The joint DC and Nyquist modes are exactly the fields constant on
# each parity class. Every cell in a class uses the same representative.
@inline function _ces_parity_reference(charge, I::CartesianIndex{D}) where {D}
    n = size(charge)
    first = ntuple(d -> iseven(n[d]) ? 1 + ((I[d] - 1) & 1) : 1, Val(D))
    return @inbounds charge[first...]
end

@inline _ces_extent(v, I, charge) = (abs(v), abs(v - _ces_parity_reference(charge, I)))
@inline _ces_extent_merge(a, b) = (max(a[1], b[1]), max(a[2], b[2]))

function _ces_center!(status, out, charge, threshold, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            ref = _ces_parity_reference(charge, CartesianIndices(charge)[i])
            v = charge[i]
            out[i] = abs(ref) > threshold ? CUDA.sub_rn(v, ref) : v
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
