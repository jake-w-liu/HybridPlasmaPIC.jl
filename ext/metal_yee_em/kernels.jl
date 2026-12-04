# Every local Boris DAG operation checks its original operands for a lost
# native result before the candidate can be published.
struct _MetalYeeBorisOps{F} <: _MES._ScalarOps
    flag::F
end

@inline function _mye_checked(ops, result)
    last(result) || _mes_mark!(ops.flag)
    return first(result)
end
@inline _MES._scalar_add(ops::_MetalYeeBorisOps, a, b) =
    _mye_checked(ops, _mes_add(Float32(a), Float32(b)))
@inline _MES._scalar_sub(ops::_MetalYeeBorisOps, a, b) =
    _mye_checked(ops, _mes_add(Float32(a), -Float32(b)))
@inline _MES._scalar_mul(ops::_MetalYeeBorisOps, a, b) =
    _mye_checked(ops, _mes_mul(Float32(a), Float32(b)))
@inline _MES._scalar_div(ops::_MetalYeeBorisOps, a, b) =
    _mye_checked(ops, _mes_div(Float32(a), Float32(b)))

@inline function _mye_nodal(a, i, j, f)
    @inbounds left, okl = _mes_mul(a[i], 1.0f0 - f)
    @inbounds right, okr = _mes_mul(a[j], f)
    value, added = _mes_add(left, right)
    return value, okl && okr && added
end

@inline _mye_location(::_MES.CIC, x, dx, n) = _mes_location(x, dx, n)
@inline _mye_location(::_MES.TSC, x, dx, n) = _mes_tsc_location(x, dx, n)

function _mye_locations!(flag, count, x, dx, n, shape = _MES.CIC())
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds _, _, located = _mye_location(shape, x[p], dx, n)
        located || _mes_mark!(flag)
    end
    return nothing
end

function _mye_tsc_locations!(flag, count, x, dx, n)
    return _mye_locations!(flag, count, x, dx, n, _MES.TSC())
end

@inline function _mye_kick_fields(::_MES.CIC, flag, E, B, x, dx, n)
    cell, fraction, located = _mes_location(x, dx, n)
    located || return (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    i = _MES._wrapped_cell(cell, n)
    j = _mes_next(i, n)
    ey, yok = _mye_nodal(E[2], i, j, fraction)
    ez, zok = _mye_nodal(E[3], i, j, fraction)
    @inbounds return (E[1][i], ey, ez, B[1][i], B[2][i], yok && zok)
end

@inline function _mye_tsc_nodal(a, i, j, k, weights, ops)
    @inbounds begin
        left = _MES._scalar_mul(ops, a[i], weights[1])
        center = _MES._scalar_mul(ops, a[j], weights[2])
        right = _MES._scalar_mul(ops, a[k], weights[3])
    end
    return _MES._scalar_add(ops, _MES._scalar_add(ops, left, center), right)
end

@inline function _mye_kick_fields(::_MES.TSC, flag, E, B, x, dx, n)
    center, delta, located = _mes_tsc_location(x, dx, n)
    located || return (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, false)
    i = _MES._wrapped_cell(center - 1, n)
    j = _mes_next(i, n)
    k = _mes_next(j, n)
    left, right, supported = _mes_tsc_face_weights(delta)
    ex, xok = _mes_tsc_face_value(E[1], i, j, left, right)
    by, byok = _mes_tsc_face_value(B[1], i, j, left, right)
    bz, bzok = _mes_tsc_face_value(B[2], i, j, left, right)
    nodal = _mes_tsc_nodal_weights(flag, delta)
    ops = _MetalYeeBorisOps(flag)
    ey = _mye_tsc_nodal(E[2], i, j, k, nodal, ops)
    ez = _mye_tsc_nodal(E[3], i, j, k, nodal, ops)
    return ex, ey, ez, by, bz, supported && xok && byok && bzok && !_mes_failed(flag)
end

function _mye_kick!(flag, count, out, v, x, E, B, Bx, coefficient, dx, n, shape = _MES.CIC())
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            vx, vy, vz = v[1][p], v[2][p], v[3][p]
            if _mes_zero(coefficient)
                out[1][p], out[2][p], out[3][p] = vx, vy, vz
                return nothing
            end
            ex, ey, ez, by, bz, gathered = _mye_kick_fields(shape, flag, E, B, x[p], dx, n)
            if !gathered
                _mes_mark!(flag)
                return nothing
            end
            # The shared DAG's leading (qm*dt)/2 is the already rounded
            # original q*h/(4m). Doubling is exact in the admitted domain.
            velocity = first(
                _MES._boris_kick_parts(
                    vx,
                    vy,
                    vz,
                    ex,
                    ey,
                    ez,
                    Bx,
                    by,
                    bz,
                    coefficient,
                    2.0f0,
                    Val(false),
                    _MetalYeeBorisOps(flag),
                ),
            )
            if all(_mes_supported, velocity)
                out[1][p], out[2][p], out[3][p] = velocity
            else
                _mes_mark!(flag)
            end
        end
    end
    return nothing
end

function _mye_tsc_kick!(flag, count, out, v, x, E, B, Bx, coefficient, dx, n)
    return _mye_kick!(flag, count, out, v, x, E, B, Bx, coefficient, dx, n, _MES.TSC())
end

@inline function _mye_current_piece!(::_MES.CIC, flag, I, cell, a, b, duration, charge, jy, jz, n)
    sweep, swept = _mes_add(b, -a)
    pair_sum, added = _mes_add(a, b)
    middle, averaged = _mes_mul(pair_sum, 0.5f0)
    longitudinal, xok = _mes_mul(charge, sweep)
    segment_y, yok = _mes_mul(jy, duration)
    segment_z, zok = _mes_mul(jz, duration)
    yl, okl = _mes_mul(segment_y, 1.0f0 - middle)
    yr, okr = _mes_mul(segment_y, middle)
    zl, pkl = _mes_mul(segment_z, 1.0f0 - middle)
    zr, pkr = _mes_mul(segment_z, middle)
    if !(swept && added && averaged && xok && yok && zok && okl && okr && pkl && pkr)
        _mes_mark!(flag)
        return nothing
    end
    i = _MES._wrapped_cell(cell, n)
    j = _mes_next(i, n)
    _mes_scatter!(flag, I[1], i, longitudinal)
    _mes_scatter!(flag, I[2], i, yl)
    _mes_scatter!(flag, I[2], j, yr)
    _mes_scatter!(flag, I[3], i, zl)
    _mes_scatter!(flag, I[3], j, zr)
    return nothing
end

@inline function _mye_tsc_nodal_mean(flag, a, b)
    first = _mes_tsc_nodal_weights(flag, a)
    a == b && return first
    ops = _MetalYeeBorisOps(flag)
    midpoint = _MES._scalar_mul(ops, _MES._scalar_add(ops, a, b), 0.5f0)
    middle = _mes_tsc_nodal_weights(flag, midpoint)
    last = _mes_tsc_nodal_weights(flag, b)
    # Each nodal shape is quadratic on a nearest-node chart.
    return ntuple(Val(3)) do i
        endpoints = _MES._scalar_add(ops, first[i], last[i])
        weighted_middle = _MES._scalar_mul(ops, 4.0f0, middle[i])
        _MES._scalar_div(ops, _MES._scalar_add(ops, endpoints, weighted_middle), 6.0f0)
    end
end

@inline function _mye_current_piece!(::_MES.TSC, flag, I, center, a, b, duration, charge, jy, jz, n)
    _mes_zero(duration) && return nothing
    left, right, resolved = _mes_tsc_current_leg(a, b, charge)
    if !resolved
        _mes_mark!(flag)
        return nothing
    end
    _mes_tsc_scatter!(flag, I[1], center - 1, left, n)
    _mes_tsc_scatter!(flag, I[1], center, right, n)
    (_mes_zero(jy) && _mes_zero(jz)) && return nothing
    weights = _mye_tsc_nodal_mean(flag, a, b)
    ops = _MetalYeeBorisOps(flag)
    segment_y = _MES._scalar_mul(ops, jy, duration)
    segment_z = _MES._scalar_mul(ops, jz, duration)
    for o in eachindex(weights)
        y = _MES._scalar_mul(ops, segment_y, weights[o])
        z = _MES._scalar_mul(ops, segment_z, weights[o])
        _mes_failed(flag) && return nothing
        node = _MES._wrapped_cell(center + o - 2, n)
        _mes_scatter!(flag, I[2], node, y)
        _mes_scatter!(flag, I[3], node, z)
    end
    return nothing
end

@inline function _mye_path_chart(::_MES.CIC, old, wrapped, winding, displacement, dx, n)
    left, f0, ok0 = _mes_location(old, dx, n)
    right, f1, ok1 = _mes_location(wrapped, dx, n)
    right += winding * n
    crossing = right - left
    return left, right, f0, f1, crossing, ok0 && ok1 && -1 <= crossing <= 1
end

@inline _mye_path_chart(::_MES.TSC, old, wrapped, winding, displacement, dx, n) =
    _mes_tsc_path_chart(old, wrapped, winding, displacement, dx, n)

@inline _mye_chart_ends(::_MES.CIC, crossing) =
    crossing > 0 ? (1.0f0, 0.0f0) : (0.0f0, 1.0f0)
@inline _mye_chart_ends(::_MES.TSC, crossing) =
    crossing > 0 ? (0.5f0, -0.5f0) : (-0.5f0, 0.5f0)

function _mye_drift!(flag, count, xnew, I, x, v, weight, q, h, L, dx, n, shape = _MES.CIC())
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            old = x[p]
            dxp, drifted = _mes_mul(h, v[1][p])
            endpoint, added = _mes_add(old, dxp)
            if !(drifted && added && abs(dxp) < dx / 2.0f0)
                _mes_mark!(flag)
                return nothing
            end
            wrapped, winding, resolved = _mes_wrap(endpoint, L)
            left, right, f0, f1, crossing, located =
                _mye_path_chart(shape, old, wrapped, winding, dxp, dx, n)
            charge, charged = _mes_mul(q, weight[p])
            if !(resolved && 0 <= wrapped < L && located && charged)
                _mes_mark!(flag)
                return nothing
            end
            xnew[p] = wrapped
            _mes_zero(charge) && return nothing
            density, divided = _mes_div(charge, dx)
            vy, yok = _mes_mul(v[2][p], h)
            vz, zok = _mes_mul(v[3][p], h)
            jy, bound_y = _mes_mul(density, vy)
            jz, bound_z = _mes_mul(density, vz)
            if !(divided && yok && zok && bound_y && bound_z)
                _mes_mark!(flag)
                return nothing
            end
            if iszero(crossing)
                _mye_current_piece!(shape, flag, I, left, f0, f1, 1.0f0, charge, jy, jz, n)
            else
                face0, face1 = _mye_chart_ends(shape, crossing)
                first, reached = _mes_add(face0, -f0)
                second, departed = _mes_add(f1, -face1)
                length0, length1 = abs(first), abs(second)
                total, combined = _mes_add(length0, length1)
                if !(reached && departed && combined && total > 0.0f0)
                    _mes_mark!(flag)
                    return nothing
                end
                t0, dt0 = _mes_div(length0, total)
                t1, dt1 = _mes_div(length1, total)
                if !(dt0 && dt1)
                    _mes_mark!(flag)
                    return nothing
                end
                _mye_current_piece!(shape, flag, I, left, f0, face0, t0, charge, jy, jz, n)
                _mye_current_piece!(shape, flag, I, right, face1, f1, t1, charge, jy, jz, n)
            end
        end
    end
    return nothing
end

function _mye_tsc_drift!(flag, count, xnew, I, x, v, weight, q, h, L, dx, n)
    return _mye_drift!(flag, count, xnew, I, x, v, weight, q, h, L, dx, n, _MES.TSC())
end

function _mye_electric!(flag, count, out, E, B, impulse, coefficient)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        j = _mes_previous(i, count)
        @inbounds begin
            ey, yok = _mvm_field_update(E[2][i], B[2][i], B[2][j], -coefficient)
            ez, zok = _mvm_field_update(E[3][i], B[1][i], B[1][j], coefficient)
            ex, xsrc = _mes_add(E[1][i], -impulse[1][i])
            ey, ysrc = _mes_add(ey, -impulse[2][i])
            ez, zsrc = _mes_add(ez, -impulse[3][i])
            yok && zok && xsrc && ysrc && zsrc || _mes_mark!(flag)
            out[1][i], out[2][i], out[3][i] = ex, ey, ez
        end
    end
    return nothing
end

function _mye_add_mean!(flag, count, Ex, mean_ex)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds value, added = _mes_add(Ex[i], mean_ex)
        added || _mes_mark!(flag)
        @inbounds Ex[i] = value
    end
    return nothing
end
