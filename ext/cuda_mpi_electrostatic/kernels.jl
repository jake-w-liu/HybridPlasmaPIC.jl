# All particles and charge use the exact same represented logical ownership.
# Use the floor chart for both shapes, including for the current receipt.
# A nonzero first-cell displacement lost in x/dx can carry normal charge.
@inline _dcp_location(x, L, dx, n) = _cye_grid_location(_CH.CIC(), x, L, dx, n)

@inline function _dcp_cell(x, L, dx, n)
    base, fraction, valid = _dcp_location(x, L, dx, n)
    valid || return (0, 0.0, false)
    return (_CH._wrapped_cell(base, n), fraction, true)
end

@inline _dcp_shape_position(::_CH.CIC, x, L, dx, n) = true
@inline _dcp_shape_position(shape::_CH.TSC, x, L, dx, n) =
    last(_cye_grid_location(shape, x, L, dx, n))

# At a negative nearest-node offset the center is the right node of the
# floor-owned cell, including the nearest-even choice at a half-cell tie.
@inline _dcp_tsc_center(i, offset) = i + Int(offset < 0)

@inline function _dcp_owner(cell, lower, upper, n, distance)
    lower <= cell <= upper && return 1
    # With just one remote cell, both exits reach the same cell. Preserve
    # the crossing direction so the receiver appends its left arrivals first.
    distance < 0 && cell == (lower == 1 ? n : lower - 1) && return 2
    distance > 0 && cell == (upper == n ? 1 : upper + 1) && return 3
    return 0
end

function _dcp_owned!(status, x, L, dx, n, lower, upper, shape, marker_counts, count)
    p = _ch_index()
    if p <= count
        @inbounds position = x[p]
        cell, _, valid = _dcp_cell(position, L, dx, n)
        if !(valid && lower <= cell <= upper && _dcp_shape_position(shape, position, L, dx, n))
            _ch_flag!(status, 1, p, 1)
        elseif marker_counts !== nothing
            CUDA.atomic_add!(pointer(marker_counts, cell - lower + 1), Int64(1))
        end
    end
    return nothing
end

# The physical x, L and dx are represented at particle precision. Widen only
# the local chart and charge scaling, as in CUDA Yee. Round each contribution
# to the slab precision before its atomic accumulation. Global binary32
# atomic addition flushes subnormals. For |term| >= 2^-101 the gaps on
# either side are at least 2^-125, even at a binade boundary. A subnormal
# prior sum is strictly less than half that gap, and cancellation with
# another normal gives zero or at least that gap. Below this cutoff keep
# gradual underflow through the final normal-or-zero check.
@inline function _dcp_accumulate!(rho, i, value)
    term, represented = _cye_store(value, eltype(rho))
    represented || return false
    _ch_zero(term) && return true
    ptr = pointer(rho, i)
    if term isa Float64 || abs(term) >= Float32(0x1p-101)
        CUDA.atomic_add!(ptr, term)
    else
        old = 0.0f0
        while true
            assumed = old
            old = CUDA.atomic_cas!(ptr, assumed, CUDA.add_rn(assumed, term))
            reinterpret(UInt32, old) == reinterpret(UInt32, assumed) && break
        end
    end
    return true
end

# Charge scratch for CIC contains the owned nodes and their right neighbor.
@inline function _dcp_charge_row!(::_CH.CIC, rho, i, fraction, density, x, L, dx, n)
    left, okl = _cye_product(density, CUDA.sub_rn(1.0, fraction))
    right, okr = _cye_product(density, fraction)
    okl && okr || return false
    return _dcp_accumulate!(rho, i, left) && _dcp_accumulate!(rho, i + 1, right)
end

# The TSC scratch starts with node zero, followed by the owned nodes and
# two right neighbor nodes. The local center is i or i+1.
@inline function _dcp_charge_row!(shape::_CH.TSC, rho, i, fraction, density, x, L, dx, n)
    _, offset, valid = _cye_grid_location(shape, x, L, dx, n)
    valid || return false
    center = _dcp_tsc_center(i, offset)
    weights = _cye_tsc_node_weights(offset)
    @inbounds for k = 1:3
        value, resolved = _cye_product(density, weights[k])
        resolved || return false
        _dcp_accumulate!(rho, center + k - 1, value) || return false
    end
    return true
end

@inline function _dcp_charge_marker!(
    status,
    rho,
    position,
    weight,
    p,
    q,
    L,
    dx,
    n,
    lower,
    upper,
    shape,
)
    cell, fraction, valid = _dcp_cell(position, L, dx, n)
    _, density, charged = _cye_charge_density(q, weight, dx)
    if !(valid && lower <= cell <= upper && charged)
        _ch_flag!(status, 5, p, 1)
        return nothing
    end
    _dcp_charge_row!(shape, rho, cell - lower + 1, fraction, density, position, L, dx, n) ||
        _ch_flag!(status, 5, p, 1)
    return nothing
end

function _dcp_charge!(status, rho, x, weight, q, L, dx, n, lower, upper, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds _dcp_charge_marker!(
            status,
            rho,
            x[p],
            weight[p],
            p,
            q,
            L,
            dx,
            n,
            lower,
            upper,
            shape,
        )
    end
    return nothing
end

function _dcp_close_charge!(status, out, rho, incoming, background, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            deposited = i == 1 ? CUDA.add_rn(rho[i], incoming) : rho[i]
            value = CUDA.add_rn(deposited, background)
            _ch_supported(deposited) || _ch_flag!(status, 5, i, 1)
            _ch_supported(value) || _ch_flag!(status, 5, i, 1)
            out[i] = value
        end
    end
    return nothing
end

function _dcp_close_tsc_charge!(status, out, rho, first_two, last, background, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            deposited = rho[i+1]
            if i <= 2
                deposited = CUDA.add_rn(deposited, first_two[i])
                _ch_supported(deposited) || _ch_flag!(status, 5, i, 1)
            end
            if i == count
                deposited = CUDA.add_rn(deposited, last)
                _ch_supported(deposited) || _ch_flag!(status, 5, i, 1)
            end
            value = CUDA.add_rn(deposited, background)
            _ch_supported(value) || _ch_flag!(status, 5, i, 1)
            out[i] = value
        end
    end
    return nothing
end

@inline function _dcp_apply_kick(v, electric, kick)
    _ch_zero(electric) && return (v, true)
    increment, resolved = _cye_product(electric, kick)
    value = CUDA.add_rn(v, increment)
    return value, resolved && _ch_supported(value)
end

@inline function _dcp_kick(::_CH.CIC, v, field, halo, cell, lower, kick, x, L, dx, n)
    _ch_zero(kick) && return (v, true)
    @inbounds electric = field[cell-lower+1]
    return _dcp_apply_kick(v, electric, kick)
end

@inline function _dcp_kick(shape::_CH.TSC, v, field, halo, cell, lower, kick, x, L, dx, n)
    _ch_zero(kick) && return (v, true)
    _, offset, valid = _cye_grid_location(shape, x, L, dx, n)
    valid || return (v, false)
    i = _dcp_tsc_center(cell - lower + 1, offset)
    @inbounds begin
        left = i == 1 ? halo[1] : field[i-1]
        right = i > length(field) ? halo[2] : field[i]
    end
    electric, gathered = _cye_weighted_gather((left, right), (1, 2), _cye_tsc_face_weights(offset))
    represented, resolved = _cye_store(electric, typeof(v))
    gathered && resolved || return (v, false)
    return _dcp_apply_kick(v, represented, kick)
end

function _dcp_drift!(
    status,
    xnext,
    vxnext,
    masks,
    x,
    vx,
    E,
    kick,
    h,
    L,
    dx,
    n,
    lower,
    upper,
    shape,
    halo,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            cell, _, valid = _dcp_cell(x[p], L, dx, n)
            if !(valid && lower <= cell <= upper)
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            half, kicked = _dcp_kick(shape, vx[p], E, halo, cell, lower, kick, x[p], L, dx, n)
            distance, drifted = _cye_product(h, half)
            if !(kicked && drifted && abs(distance) < dx / 2)
                _ch_flag!(status, 4, p, 2)
                return nothing
            end
            # The unwrapped sum can overflow or be negative subnormal even
            # when the rounded wrapped coordinate is normal or zero.
            endpoint = CUDA.add_rn(x[p], distance)
            wrapped = endpoint
            if endpoint < 0 || endpoint >= L
                wrapped, _, _ = _dcp_wrap_residue(x[p], abs(distance), Int64(0), distance < 0, L)
            end
            if !(_ch_supported(wrapped) && 0 <= wrapped < L)
                _ch_flag!(status, 4, p, 3)
                return nothing
            end
            new_cell, _, located = _dcp_cell(wrapped, L, dx, n)
            role = _dcp_owner(new_cell, lower, upper, n, distance)
            local_travel = min(abs(new_cell - cell), n - abs(new_cell - cell))
            if !(located && role != 0 && local_travel <= 1)
                _ch_flag!(status, 4, p, 4)
                return nothing
            end
            xnext[p], vxnext[p] = wrapped, half
            for c = 1:3
                masks[c][p] = Int32(c == role)
            end
        end
    end
    return nothing
end

function _dcp_finish!(status, vx, x, E, kick, L, dx, n, lower, upper, shape, halo, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            cell, _, valid = _dcp_cell(x[p], L, dx, n)
            if !(valid && lower <= cell <= upper)
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            value, kicked = _dcp_kick(shape, vx[p], E, halo, cell, lower, kick, x[p], L, dx, n)
            kicked || _ch_flag!(status, 4, p, 2)
            vx[p] = value
        end
    end
    return nothing
end

const _DCP_WORDS = 7
@inline _dcp_words(::Type{Float64}) = _DCP_WORDS
@inline _dcp_words(::Type{Float32}) = 4

# Pack the five binary32 values and the tag into three words. Keep the
# remaining full-width ID word intact. The wire format never casts an ID
# to floating point and preserves the sign of zero in every component.
@inline _dcp_halves(a::Float32, b::UInt32) = UInt64(reinterpret(UInt32, a)) | (UInt64(b) << 32)
@inline _dcp_low(word) = reinterpret(Float32, word % UInt32)
@inline _dcp_high(word) = _dcp_low(word >> 32)
@inline function _dcp_record(x::Float32, vx, v2, v3, weight, id, tag)
    return (
        _dcp_halves(x, reinterpret(UInt32, vx)),
        _dcp_halves(v2, reinterpret(UInt32, v3)),
        _dcp_halves(weight, tag),
        id,
    )
end

@inline function _dcp_record(x, vx, v2, v3, weight, id, tag)
    return (
        reinterpret(UInt64, x),
        reinterpret(UInt64, vx),
        reinterpret(UInt64, v2),
        reinterpret(UInt64, v3),
        reinterpret(UInt64, weight),
        id,
        UInt64(tag),
    )
end

@inline function _dcp_store_record!(packet, offset, record)
    @inbounds for c in eachindex(record)
        packet[offset+c] = record[c]
    end
    return nothing
end

@inline function _dcp_read_record(packet, offset, ::Type{Float32})
    @inbounds begin
        a, b, c = packet[offset+1], packet[offset+2], packet[offset+3]
        return (
            _dcp_low(a),
            _dcp_high(a),
            _dcp_low(b),
            _dcp_high(b),
            _dcp_low(c),
            packet[offset+4],
            c >> 32,
        )
    end
end

@inline function _dcp_read_record(packet, offset, ::Type{Float64} = Float64)
    @inbounds return (
        reinterpret(Float64, packet[offset+1]),
        reinterpret(Float64, packet[offset+2]),
        reinterpret(Float64, packet[offset+3]),
        reinterpret(Float64, packet[offset+4]),
        reinterpret(Float64, packet[offset+5]),
        packet[offset+6],
        packet[offset+7],
    )
end

function _dcp_pack!(status, send, masks, scan, x, vx, v2, v3, weight, id, tag, count)
    p = _ch_index()
    if p <= count
        @inbounds for c = 2:3
            if !iszero(masks[c][p])
                offset = _dcp_words(eltype(x)) * (Int(scan[c][p]) - 1)
                packet = send[c-1]
                record = _dcp_record(x[p], vx[p], v2[p], v3[p], weight[p], id[p], tag[p])
                _dcp_store_record!(packet, offset, record)
            end
        end
    end
    return nothing
end

function _dcp_keep!(status, dest, masks, scan, x, vx, v2, v3, weight, id, tag, count)
    p = _ch_index()
    if p <= count
        @inbounds if !iszero(masks[1][p])
            j = Int(scan[1][p])
            dest[1][j], dest[2][j] = x[p], vx[p]
            dest[3][j], dest[4][j], dest[5][j] = v2[p], v3[p], weight[p]
            dest[6][j], dest[7][j] = id[p], tag[p]
        end
    end
    return nothing
end

function _dcp_unpack!(status, dest, packet, start, count)
    p = _ch_index()
    if p <= count
        j = start + p
        T = eltype(dest[1])
        offset = _dcp_words(T) * (p - 1)
        @inbounds begin
            x, vx, v2, v3, weight, id, tag = _dcp_read_record(packet, offset, T)
            if tag > typemax(UInt32)
                _ch_flag!(status, 1, p, 7)
                return nothing
            end
            dest[1][j], dest[2][j], dest[3][j] = x, vx, v2
            dest[4][j], dest[5][j], dest[6][j], dest[7][j] = v3, weight, id, UInt32(tag)
        end
    end
    return nothing
end

function _dcp_scaled_sum_input!(status, scratch, values, n, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            value = CUDA.div_rn(values[i], eltype(values)(n))
            _ch_supported(value) && (_ch_zero(values[i]) || !_ch_zero(value)) ||
                _ch_flag!(status, 2, i, 1)
            scratch[i] = value
        end
    end
    return nothing
end

function _dcp_gauss_increment!(status, out, rho, mean, dx, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            delta = CUDA.sub_rn(rho[i], mean)
            value, resolved = _cye_product(dx, delta)
            _ch_supported(delta) && resolved || _ch_flag!(status, 2, i, 2)
            out[i] = value
        end
    end
    return nothing
end

function _dcp_close_prefix!(status, Ex, lower, n, prefix, tail, count)
    i = _ch_index()
    if i <= count
        j = lower + i - 1
        T = eltype(Ex)
        ratio = CUDA.div_rn(T(j), T(n))
        correction, resolved = _cye_product(ratio, tail)
        @inbounds begin
            value = j == n ? zero(T) : CUDA.sub_rn(CUDA.add_rn(Ex[i], prefix), correction)
            resolved && _ch_supported(value) || _ch_flag!(status, 2, i, 3)
            Ex[i] = value
        end
    end
    return nothing
end

function _dcp_field_mean!(status, field, mean, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            value = CUDA.sub_rn(field[i], mean)
            _ch_supported(value) || _ch_flag!(status, 2, i, 4)
            field[i] = value
        end
    end
    return nothing
end
