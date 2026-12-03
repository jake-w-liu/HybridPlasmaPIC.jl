# All particles and charge use the exact same represented logical ownership.
@inline function _dcp_cell(x, L, dx, n)
    stencil, valid = _ch_stencil(x, L, dx, n)
    base, weights = stencil[1]
    valid && _ch_supported(weights[2]) && 0 <= weights[2] < 1 || return (0, 0.0, false)
    return (_CH._wrapped_cell(base, n), weights[2], true)
end

@inline function _dcp_owner(cell, lower, upper, n)
    lower <= cell <= upper && return 1
    cell == (lower == 1 ? n : lower - 1) && return 2
    cell == (upper == n ? 1 : upper + 1) && return 3
    return 0
end

function _dcp_owned!(status, x, L, dx, n, lower, upper, count)
    p = _ch_index()
    if p <= count
        @inbounds cell, _, valid = _dcp_cell(x[p], L, dx, n)
        valid && lower <= cell <= upper || _ch_flag!(status, 1, p, 1)
    end
    return nothing
end

# Node j and the edge to its right are owned by the same slab. Only the last
# cell's upper CIC node lands in the one-entry right halo.
function _dcp_charge!(status, rho, x, weight, q, L, dx, n, lower, upper, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            cell, fraction, valid = _dcp_cell(x[p], L, dx, n)
            charge, charged = _cye_product(q, weight[p])
        end
        density = CUDA.div_rn(charge, dx)
        left, okl = _cye_product(density, CUDA.sub_rn(1.0, fraction))
        right, okr = _cye_product(density, fraction)
        if !(
            valid &&
            lower <= cell <= upper &&
            charged &&
            _ch_supported(density) &&
            (_ch_zero(charge) || !_ch_zero(density)) &&
            okl &&
            okr
        )
            _ch_flag!(status, 5, p, 1)
            return nothing
        end
        i = cell - lower + 1
        !_ch_zero(left) && CUDA.atomic_add!(pointer(rho, i), left)
        !_ch_zero(right) && CUDA.atomic_add!(pointer(rho, i + 1), right)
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

@inline function _dcp_kick(v, field, cell, lower, kick)
    _ch_zero(kick) && return (v, true)
    @inbounds electric = field[cell-lower+1]
    _ch_zero(electric) && return (v, true)
    increment, resolved = _cye_product(electric, kick)
    value = CUDA.add_rn(v, increment)
    return value, resolved && _ch_supported(value)
end

function _dcp_drift!(status, xnext, vxnext, masks, x, vx, E, kick, h, L, dx, n, lower, upper, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            cell, _, valid = _dcp_cell(x[p], L, dx, n)
            if !(valid && lower <= cell <= upper)
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            half, kicked = _dcp_kick(vx[p], E, cell, lower, kick)
            distance, drifted = _cye_product(h, half)
            endpoint = CUDA.add_rn(x[p], distance)
            if !(kicked && drifted && abs(distance) < dx / 2 && _ch_supported(endpoint))
                _ch_flag!(status, 4, p, 2)
                return nothing
            end
            wrapped, _ = _cye_wrap(endpoint, L)
            if !(_ch_supported(wrapped) && 0 <= wrapped < L)
                _ch_flag!(status, 4, p, 3)
                return nothing
            end
            new_cell, _, located = _dcp_cell(wrapped, L, dx, n)
            role = _dcp_owner(new_cell, lower, upper, n)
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

function _dcp_finish!(status, vx, x, E, kick, L, dx, n, lower, upper, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            cell, _, valid = _dcp_cell(x[p], L, dx, n)
            if !(valid && lower <= cell <= upper)
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            value, kicked = _dcp_kick(vx[p], E, cell, lower, kick)
            kicked || _ch_flag!(status, 4, p, 2)
            vx[p] = value
        end
    end
    return nothing
end

const _DCP_WORDS = 7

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
    @inbounds for c = 1:_DCP_WORDS
        packet[offset+c] = record[c]
    end
    return nothing
end

@inline function _dcp_read_record(packet, offset)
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
                offset = _DCP_WORDS * (Int(scan[c][p]) - 1)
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
        offset = _DCP_WORDS * (p - 1)
        @inbounds begin
            x, vx, v2, v3, weight, id, tag = _dcp_read_record(packet, offset)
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
            value = CUDA.div_rn(values[i], Float64(n))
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
        ratio = CUDA.div_rn(Float64(j), Float64(n))
        correction, resolved = _cye_product(ratio, tail)
        @inbounds begin
            value = j == n ? 0.0 : CUDA.sub_rn(CUDA.add_rn(Ex[i], prefix), correction)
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
