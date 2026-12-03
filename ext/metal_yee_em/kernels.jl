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

function _mye_locations!(flag, count, x, dx, n)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds _, _, located = _mes_location(x[p], dx, n)
        located || _mes_mark!(flag)
    end
    return nothing
end

function _mye_kick!(flag, count, out, v, x, E, B, Bx, coefficient, dx, n)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            vx, vy, vz = v[1][p], v[2][p], v[3][p]
            if _mes_zero(coefficient)
                out[1][p], out[2][p], out[3][p] = vx, vy, vz
                return nothing
            end
            cell, fraction, located = _mes_location(x[p], dx, n)
            if !located
                _mes_mark!(flag)
                return nothing
            end
            i = _MES._wrapped_cell(cell, n)
            j = _mes_next(i, n)
            ey, yok = _mye_nodal(E[2], i, j, fraction)
            ez, zok = _mye_nodal(E[3], i, j, fraction)
            if !(yok && zok)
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
                    E[1][i],
                    ey,
                    ez,
                    Bx,
                    B[1][i],
                    B[2][i],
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

@inline function _mye_current_piece!(flag, I, cell, a, b, duration, charge, jy, jz, n)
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

function _mye_drift!(flag, count, xnew, I, x, v, weight, q, h, L, dx, n)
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
            left, f0, ok0 = _mes_location(old, dx, n)
            right, f1, ok1 = _mes_location(wrapped, dx, n)
            right += winding * n
            crossing = right - left
            charge, charged = _mes_mul(q, weight[p])
            if !(resolved && 0 <= wrapped < L && ok0 && ok1 && -1 <= crossing <= 1 && charged)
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
                _mye_current_piece!(flag, I, left, f0, f1, 1.0f0, charge, jy, jz, n)
            else
                face0, face1 = crossing > 0 ? (1.0f0, 0.0f0) : (0.0f0, 1.0f0)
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
                _mye_current_piece!(flag, I, left, f0, face0, t0, charge, jy, jz, n)
                _mye_current_piece!(flag, I, right, face1, f1, t1, charge, jy, jz, n)
            end
        end
    end
    return nothing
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
