@inline _cye_next(i, n) = i == n ? 1 : i + 1
@inline _cye_previous(i, n) = i == 1 ? n : i - 1

include("../device_yee_pcs.jl")

@inline function _cye_sum(a, b)
    value = CUDA.add_rn(a, b)
    return value, _ch_supported(value) && (!_ch_zero(value) || a == -b)
end

@inline function _cye_product(a, b)
    value = CUDA.mul_rn(a, b)
    valid = _ch_supported(value) && !_CH._deposition_product_lost(a, b, value)
    return value, valid
end

@inline function _cye_location(x, L, dx, n)
    stencil, valid = _ch_stencil(x, L, dx, n)
    cell, weights = stencil[1]
    f = weights[2]
    return cell, f, valid && _ch_supported(f) && 0 <= f < 1
end

@inline _cye_location(::_CH.CIC, x, L, dx, n) = _cye_location(x, L, dx, n)
@inline _cye_location(::_CH.PCS, x, L, dx, n) = _cye_location(x, L, dx, n)

@inline function _cye_location(::_CH.TSC, x, L, dx, n)
    s, center, valid = _ch_tsc_chart(x, L, dx, n)
    f = CUDA.sub_rn(s, Float64(center))
    return center, f, valid && _ch_supported(f) && -0.5 <= f <= 0.5
end

# One binary64 chart for grid coupling, including charge and trajectory
# replay. Widen the represented endpoint before taking any quotient.
@inline function _cye_grid_location(shape, x, L, dx, n)
    cell, f, valid = _cye_location(shape, Float64(x), Float64(L), Float64(dx), n)
    # Even a normal x can lose its whole quotient on a very wide grid.
    # Its weighted contribution to the neighboring node can still be normal.
    return cell, f, valid && (cell != 0 || !_ch_zero(f) || _ch_zero(x))
end

@inline function _cye_force_location(shape, x, L, dx, n)
    cell, f, valid = _cye_grid_location(shape, x, L, dx, n)
    # CIC face fields jump at cell planes. The quotient of a point
    # just to the left can round to the plane, even at the seam.
    # Evaluate that same nodal weight from the physical cell instead.
    if shape isa _CH.CIC &&
       cell > 0 &&
       iszero(f) &&
       CUDA.fma_rn(-Float64(cell), Float64(dx), Float64(x)) < 0
        return cell - 1, 1.0, valid
    end
    return cell, f, valid
end

@inline _cye_tsc_node_weights(f) = _CH._tsc_weights(f, 0, _CUDARNOps())
@inline _cye_tsc_face_weights(f) = (CUDA.sub_rn(0.5, f), CUDA.add_rn(0.5, f))

@inline function _cye_node_gather(field, i, j, f)
    @inbounds begin
        a, oka = _cye_product(Float64(field[i]), CUDA.sub_rn(1.0, f))
        b, okb = _cye_product(Float64(field[j]), f)
    end
    value = CUDA.add_rn(a, b)
    return value, oka && okb && _ch_supported(value)
end

@inline function _cye_gather_fields(::_CH.CIC, E, B, cell, f, n)
    i = _CH._wrapped_cell(cell, n)
    j = _cye_next(i, n)
    ey, oky = _cye_node_gather(E[2], i, j, f)
    ez, okz = _cye_node_gather(E[3], i, j, f)
    # Bx is already validated constant and copied by both field rows.
    @inbounds return (E[1][i], ey, ez), (B[1][i], B[2][i], B[3][i]), oky && okz
end

@inline function _cye_weighted_gather(field, indices, weights)
    @inbounds value, valid = _cye_product(Float64(field[indices[1]]), weights[1])
    @inbounds for k = 2:length(weights)
        part, ok = _cye_product(Float64(field[indices[k]]), weights[k])
        value = CUDA.add_rn(value, part)
        valid = valid && ok && _ch_supported(value)
    end
    return value, valid
end

@inline function _cye_gather_fields(::_CH.TSC, E, B, center, f, n)
    i = _CH._wrapped_cell(center, n)
    faces = (_cye_previous(i, n), i)
    nodes = (faces..., _cye_next(i, n))
    face_weights = _cye_tsc_face_weights(f)
    node_weights = _cye_tsc_node_weights(f)
    ex, okx = _cye_weighted_gather(E[1], faces, face_weights)
    ey, oky = _cye_weighted_gather(E[2], nodes, node_weights)
    ez, okz = _cye_weighted_gather(E[3], nodes, node_weights)
    by, okby = _cye_weighted_gather(B[2], faces, face_weights)
    bz, okbz = _cye_weighted_gather(B[3], faces, face_weights)
    @inbounds return (ex, ey, ez), (B[1][i], by, bz), okx && oky && okz && okby && okbz
end

@inline function _cye_pcs_nodes(cell, n)
    i = _CH._wrapped_cell(cell - 1, n)
    j = _cye_next(i, n)
    k = _cye_next(j, n)
    return (i, j, k, _cye_next(k, n))
end

@inline function _cye_gather_fields(::_CH.PCS, E, B, cell, f, n)
    nodal, staggered, resolved = _dyee_pcs_weights(f, _cye_sum, _cye_product)
    nodes = _cye_pcs_nodes(cell, n)
    faces = (nodes[1], nodes[2], nodes[3])
    ex, okx = _cye_weighted_gather(E[1], faces, staggered)
    ey, oky = _cye_weighted_gather(E[2], nodes, nodal)
    ez, okz = _cye_weighted_gather(E[3], nodes, nodal)
    by, okby = _cye_weighted_gather(B[2], faces, staggered)
    bz, okbz = _cye_weighted_gather(B[3], faces, staggered)
    @inbounds return (ex, ey, ez),
    (B[1][nodes[2]], by, bz),
    resolved && okx && oky && okz && okby && okbz
end

@inline function _cye_forces(shape, E, B, cell, f, n)
    e, b, resolved = _cye_gather_fields(shape, E, B, cell, f, n)
    eltype(E[1]) === Float64 && return e, b, resolved
    electric = map(a -> _cye_store(a, Float32), e)
    magnetic = map(a -> _cye_store(a, Float32), b)
    return map(first, electric),
    map(first, magnetic),
    resolved && all(last, electric) && all(last, magnetic)
end

function _cye_pcs_locations!(status, x, L, dx, n, count)
    p = _ch_index()
    if p <= count
        @inbounds _, _, valid = _cye_grid_location(_CH.PCS(), x[p], L, dx, n)
        valid || _ch_flag!(status, 3, p, 0)
    end
    return nothing
end

function _cye_gather!(status, Ep, Bp, E, B, x, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds cell, f, valid = _cye_force_location(shape, x[p], L, dx, n)
        if !valid
            _ch_flag!(status, 3, p, 0)
            return nothing
        end
        electric, magnetic, resolved = _cye_forces(shape, E, B, cell, f, n)
        resolved || _ch_flag!(status, 3, p, 1)
        @inbounds for c = 1:3
            Ep[c][p] = electric[c]
            Bp[c][p] = magnetic[c]
        end
    end
    return nothing
end

function _cye_boris!(status, out, v, E, B, qm, half, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            u = (v[1][p], v[2][p], v[3][p])
            e = (E[1][p], E[2][p], E[3][p])
            b = (B[1][p], B[2][p], B[3][p])
            result = first(_CH._boris_kick_parts(u..., e..., b..., qm, half, _CUDARNOps()))
            for c = 1:3
                _ch_supported(result[c]) || _ch_flag!(status, 4, p, c)
                out[c][p] = result[c]
            end
        end
    end
    return nothing
end

@inline _cye_charge_density(q::Float32, weight, dx) =
    _cye_charge_density(Float64(q), Float64(weight), Float64(dx))

@inline function _cye_charge_density(q, weight, dx)
    amplitude, resolved = _cye_product(q, weight)
    value = CUDA.div_rn(amplitude, dx)
    # The current shares the same represented amplitude before division.
    valid = resolved && _ch_supported(value) && (_ch_zero(amplitude) || !_ch_zero(value))
    return amplitude, value, valid
end

@inline function _cye_charge!(::_CH.CIC, rho, cell, f, density, n)
    lower, okl = _cye_product(density, CUDA.sub_rn(1.0, f))
    upper, oku = _cye_product(density, f)
    okl && oku || return false
    i = _CH._wrapped_cell(cell, n)
    !_ch_zero(lower) && CUDA.atomic_add!(pointer(rho, i), lower)
    !_ch_zero(upper) && CUDA.atomic_add!(pointer(rho, _cye_next(i, n)), upper)
    return true
end

@inline function _cye_charge!(::_CH.TSC, rho, center, f, density, n)
    weights = _cye_tsc_node_weights(f)
    i = _CH._wrapped_cell(center, n)
    nodes = (_cye_previous(i, n), i, _cye_next(i, n))
    @inbounds for k = 1:3
        value, valid = _cye_product(density, weights[k])
        valid || return false
        !_ch_zero(value) && CUDA.atomic_add!(pointer(rho, nodes[k]), value)
    end
    return true
end

@inline function _cye_charge!(::_CH.PCS, rho, cell, f, density, n)
    _ch_zero(density) && return true
    nodal, _, resolved = _dyee_pcs_weights(f, _cye_sum, _cye_product)
    resolved || return false
    nodes = _cye_pcs_nodes(cell, n)
    @inbounds for k = 1:4
        value, valid = _cye_product(density, nodal[k])
        valid || return false
        !_ch_zero(value) && CUDA.atomic_add!(pointer(rho, nodes[k]), value)
    end
    return true
end

function _cye_deposit!(status, rho, x, weight, q, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            cell, f, valid = _cye_grid_location(shape, x[p], L, dx, n)
            _, density, resolved = _cye_charge_density(q, weight[p], dx)
        end
        if !(valid && resolved && _cye_charge!(shape, rho, cell, f, density, n))
            _ch_flag!(status, 5, p, 1)
        end
    end
    return nothing
end

# One straight piece inside a cell. The exact logical duration fraction is
# given by length/total for a crossing, or one for the stationary/same-cell row.
@inline function _cye_trajectory_piece!(::_CH.CIC, I, cell, a, b, fraction, q, load_y, load_z, n)
    sweep = CUDA.sub_rn(b, a)
    average = CUDA.mul_rn(0.5, CUDA.add_rn(a, b))
    longitudinal, okx = _cye_product(q, sweep)
    left = CUDA.sub_rn(1.0, average)
    yl, okl = _cye_product(load_y, fraction)
    zl, okr = _cye_product(load_z, fraction)
    y_left, okyl = _cye_product(yl, left)
    y_right, okyr = _cye_product(yl, average)
    z_left, okzl = _cye_product(zl, left)
    z_right, okzr = _cye_product(zl, average)
    if !(
        okx &&
        okl &&
        okr &&
        okyl &&
        okyr &&
        okzl &&
        okzr &&
        _ch_supported(sweep) &&
        _ch_supported(average) &&
        (_ch_zero(a) && _ch_zero(b) || !_ch_zero(average))
    )
        return false
    end
    i = _CH._wrapped_cell(cell, n)
    j = _cye_next(i, n)
    !_ch_zero(longitudinal) && CUDA.atomic_add!(pointer(I[1], i), longitudinal)
    !_ch_zero(y_left) && CUDA.atomic_add!(pointer(I[2], i), y_left)
    !_ch_zero(y_right) && CUDA.atomic_add!(pointer(I[2], j), y_right)
    !_ch_zero(z_left) && CUDA.atomic_add!(pointer(I[3], i), z_left)
    !_ch_zero(z_right) && CUDA.atomic_add!(pointer(I[3], j), z_right)
    return true
end

# Integrate one nearest-node chart. The staggered linear face weights
# differentiate the quadratic charge via left-face minus right-face.
@inline function _cye_trajectory_piece!(::_CH.TSC, I, center, a, b, fraction, q, load_y, load_z, n)
    _ch_zero(fraction) && return true
    sweep = CUDA.sub_rn(b, a)
    longitudinal, okx = _cye_product(q, sweep)
    yl, oky = _cye_product(load_y, fraction)
    zl, okz = _cye_product(load_z, fraction)
    okx && oky && okz && _ch_supported(sweep) || return false

    first_faces = _cye_tsc_face_weights(a)
    last_faces = _cye_tsc_face_weights(b)
    weights =
        a == b ? _cye_tsc_node_weights(a) :
        _CH._tsc_chart_average(first_faces, last_faces, _CUDARNOps())
    i = _CH._wrapped_cell(center, n)
    indices = (_cye_previous(i, n), i, _cye_next(i, n))
    @inbounds for k = 1:2
        average = CUDA.mul_rn(0.5, CUDA.add_rn(first_faces[k], last_faces[k]))
        x, valid = _cye_product(longitudinal, average)
        valid || return false
        !_ch_zero(x) && CUDA.atomic_add!(pointer(I[1], indices[k]), x)
    end
    @inbounds for k = 1:3
        y, yok = _cye_product(yl, weights[k])
        z, zok = _cye_product(zl, weights[k])
        yok && zok || return false
        !_ch_zero(y) && CUDA.atomic_add!(pointer(I[2], indices[k]), y)
        !_ch_zero(z) && CUDA.atomic_add!(pointer(I[3], indices[k]), z)
    end
    return true
end

@inline function _cye_trajectory_piece!(::_CH.PCS, I, cell, a, b, fraction, q, load_y, load_z, n)
    _ch_zero(fraction) && return true
    sweep, swept = _cye_sum(b, -a)
    longitudinal, okx = _cye_product(q, sweep)
    transverse_y, oky = _cye_product(load_y, fraction)
    transverse_z, okz = _cye_product(load_z, fraction)
    swept && okx && oky && okz || return false
    _ch_zero(longitudinal) && _ch_zero(transverse_y) && _ch_zero(transverse_z) && return true
    nodal, staggered, weights_ok = _dyee_pcs_path_means(a, b, _cye_sum, _cye_product)
    weights_ok || return false
    nodes = _cye_pcs_nodes(cell, n)
    @inbounds for k = 1:3
        x, valid = _cye_product(longitudinal, staggered[k])
        valid || return false
        !_ch_zero(x) && CUDA.atomic_add!(pointer(I[1], nodes[k]), x)
    end
    @inbounds for k = 1:4
        y, yok = _cye_product(transverse_y, nodal[k])
        z, zok = _cye_product(transverse_z, nodal[k])
        yok && zok || return false
        !_ch_zero(y) && CUDA.atomic_add!(pointer(I[2], nodes[k]), y)
        !_ch_zero(z) && CUDA.atomic_add!(pointer(I[3], nodes[k]), z)
    end
    return true
end

@inline _cye_crossing(::_CH.CIC, crossed, a, b, distance) = -1 <= crossed <= 1
@inline _cye_crossing(::_CH.PCS, crossed, a, b, distance) =
    _dyee_pcs_path_admitted(crossed, a, b, distance)

@inline function _cye_crossing(::_CH.TSC, crossed, a, b, distance)
    if crossed == 0
        return a == b || (b > a ? distance > 0 : distance < 0)
    end
    return (crossed == 1 && b < a && distance > 0) || (crossed == -1 && b > a && distance < 0)
end

@inline _cye_chart_boundary(::_CH.CIC, crossed) = crossed > 0 ? (1.0, 0.0) : (0.0, 1.0)
@inline _cye_chart_boundary(::_CH.PCS, crossed) = _cye_chart_boundary(_CH.CIC(), crossed)
@inline _cye_chart_boundary(::_CH.TSC, crossed) = crossed > 0 ? (0.5, -0.5) : (-0.5, 0.5)

@inline function _cye_wrap(endpoint, L)
    if endpoint < 0
        x = CUDA.add_rn(endpoint, L)
        return x >= L ? (0.0, 0) : (x, -1)
    elseif endpoint >= L
        return CUDA.sub_rn(endpoint, L), 1
    end
    return endpoint, 0
end

@inline function _cye_drift_endpoint(x, vx, h, L, dx)
    distance, resolved = _cye_product(h, vx)
    endpoint = CUDA.add_rn(x, distance)
    resolved && abs(distance) < dx / 2 && _ch_supported(endpoint) ||
        return (endpoint, 0, distance, 4)
    wrapped, winding = _cye_wrap(endpoint, L)
    failure = _ch_supported(wrapped) && 0 <= wrapped < L ? 0 : 5
    return wrapped, winding, distance, failure
end

function _cye_drift_current!(status, xnew, I, x, v, offsets, weight, q, h, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            wrapped, winding, distance, failure =
                _cye_drift_endpoint(x[p], v[1][p], h, L, dx, offsets, p)
            if !iszero(failure)
                _ch_flag!(status, 4, p, failure)
                return nothing
            end
            xnew[p] = wrapped
            amplitude, density, valid = _cye_charge_density(q, weight[p], dx)
            if !valid
                _ch_flag!(status, 5, p, 1)
                return nothing
            end
            _ch_zero(amplitude) && return nothing
            c0, f0, valid0 = _cye_grid_location(shape, x[p], L, dx, n)
            c1, f1, valid1 = _cye_grid_location(shape, wrapped, L, dx, n)
            c1 += winding * n
            crossed = c1 - c0
            if !(valid0 && valid1 && _cye_crossing(shape, crossed, f0, f1, distance))
                _ch_flag!(status, 5, p, 2)
                return nothing
            end
            vy, oky = _cye_product(Float64(v[2][p]), Float64(h))
            vz, okz = _cye_product(Float64(v[3][p]), Float64(h))
            load_y, okl = _cye_product(density, vy)
            load_z, okr = _cye_product(density, vz)
            if !(oky && okz && okl && okr)
                _ch_flag!(status, 5, p, 3)
                return nothing
            end
            if crossed == 0
                ok = _cye_trajectory_piece!(shape, I, c0, f0, f1, 1.0, amplitude, load_y, load_z, n)
            else
                interface0, interface1 = _cye_chart_boundary(shape, crossed)
                first_length = abs(CUDA.sub_rn(interface0, f0))
                second_length = abs(CUDA.sub_rn(f1, interface1))
                total = CUDA.add_rn(first_length, second_length)
                if !(_ch_supported(total) && total > 0)
                    _ch_flag!(status, 5, p, 4)
                    return nothing
                end
                t0 = CUDA.div_rn(first_length, total)
                t1 = CUDA.div_rn(second_length, total)
                if !(
                    _ch_supported(t0) &&
                    _ch_supported(t1) &&
                    (_ch_zero(first_length) || !_ch_zero(t0)) &&
                    (_ch_zero(second_length) || !_ch_zero(t1))
                )
                    _ch_flag!(status, 5, p, 4)
                    return nothing
                end
                ok =
                    _cye_trajectory_piece!(
                        shape,
                        I,
                        c0,
                        f0,
                        interface0,
                        t0,
                        amplitude,
                        load_y,
                        load_z,
                        n,
                    ) && _cye_trajectory_piece!(
                        shape,
                        I,
                        c1,
                        interface1,
                        f1,
                        t1,
                        amplitude,
                        load_y,
                        load_z,
                        n,
                    )
            end
            ok || _ch_flag!(status, 5, p, 5)
        end
    end
    return nothing
end

@inline function _cye_curl_increment(a, b, factor)
    difference = CUDA.sub_rn(a, b)
    value, resolved = _cye_product(factor, difference)
    return value, _ch_supported(difference) && resolved
end

# Both layouts end with the transverse pair. The charged layout also has a
# longitudinal component and the integrated current.
function _cye_magnetic!(status, out::NTuple{C}, B, E, factor, n, count) where {C}
    i = _ch_index()
    if i <= count
        j = _cye_next(i, n)
        @inbounds begin
            y, oky = _cye_curl_increment(E[C][j], E[C][i], factor)
            z, okz = _cye_curl_increment(E[C-1][j], E[C-1][i], factor)
            by = CUDA.add_rn(B[C-1][i], y)
            bz = CUDA.sub_rn(B[C][i], z)
            oky && okz && _ch_supported(by) && _ch_supported(bz) || _ch_flag!(status, 2, i, 2)
            C == 3 && (out[1][i] = B[1][i])
            out[C-1][i], out[C][i] = by, bz
        end
    end
    return nothing
end

function _cye_electric!(status, out::NTuple{C}, E, B, I, factor, n, count) where {C}
    i = _ch_index()
    if i <= count
        j = _cye_previous(i, n)
        @inbounds begin
            y, oky = _cye_curl_increment(B[C][i], B[C][j], factor)
            z, okz = _cye_curl_increment(B[C-1][i], B[C-1][j], factor)
            ey_vacuum = CUDA.sub_rn(E[C-1][i], y)
            ez_vacuum = CUDA.add_rn(E[C][i], z)
            ex, ey, ez = if C == 3
                longitudinal = _ch_zero(I[1][i]) ? E[1][i] : CUDA.sub_rn(E[1][i], I[1][i])
                longitudinal, CUDA.sub_rn(ey_vacuum, I[2][i]), CUDA.sub_rn(ez_vacuum, I[3][i])
            else
                0.0, ey_vacuum, ez_vacuum
            end
            oky &&
                okz &&
                _ch_supported(ey_vacuum) &&
                _ch_supported(ez_vacuum) &&
                _ch_supported(ex) &&
                _ch_supported(ey) &&
                _ch_supported(ez) || _ch_flag!(status, 2, i, 3)
            C == 3 && (out[1][i] = ex)
            out[C-1][i], out[C][i] = ey, ez
        end
    end
    return nothing
end

function _cye_gauss_mode!(status, out, modes, multiplier, count)
    i = _ch_index()
    if i <= count
        @inbounds value, factor = modes[i], multiplier[i]
        if !isfinite(value)
            _ch_flag!(status, 8, i, 2)
            return nothing
        elseif i == 1
            @inbounds out[i] = zero(ComplexF64)
            return nothing
        end
        a, b, c, d = real(value), imag(value), real(factor), imag(factor)
        ac, oac = _cye_product(a, c)
        bd, obd = _cye_product(b, d)
        ad, oad = _cye_product(a, d)
        bc, obc = _cye_product(b, c)
        re, im = CUDA.sub_rn(ac, bd), CUDA.add_rn(ad, bc)
        oac && obd && oad && obc && _ch_supported(re) && _ch_supported(im) ||
            _ch_flag!(status, 8, i, 2)
        @inbounds out[i] = ComplexF64(re, im)
    end
    return nothing
end

function _cye_electric_mean!(status, Ex, offset, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            value = CUDA.add_rn(Ex[i], offset)
            _ch_supported(value) || _ch_flag!(status, 2, i, 1)
            Ex[i] = value
        end
    end
    return nothing
end
