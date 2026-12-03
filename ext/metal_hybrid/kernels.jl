@inline function _mhy_cic(x, dx, n)
    cell, fraction, valid = _mes_location(x, dx, n)
    left = _MES._wrapped_cell(cell, n)
    return left, _mes_next(left, n), fraction, valid
end

@inline function _mhy_gather(flag, field, i, j, fraction)
    ops = _MetalYeeBorisOps(flag)
    return ntuple(c -> _mye_checked(ops, _mye_nodal(field[c], i, j, fraction)), Val(3))
end

function _mhy_push!(
    flag,
    count,
    new_x,
    new_v,
    midpoint,
    x,
    v,
    fields_E,
    fields_B,
    half_kick,
    h,
    L,
    dx,
    n,
    ::Val{prime},
) where {prime}
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            position = x[p]
            i, j, fraction, valid = _mhy_cic(position, dx, n)
            if !valid
                _mes_mark!(flag)
                return nothing
            end
            E = _mhy_gather(flag, fields_E, i, j, fraction)
            B = _mhy_gather(flag, fields_B, i, j, fraction)
            velocity = (v[1][p], v[2][p], v[3][p])
            ops = _MetalYeeBorisOps(flag)
            if prime
                velocity = first(
                    _MES._euler_kick_parts(velocity..., E..., B..., half_kick, Val(:prime), ops),
                )
            end
            # Setting the DAG's duration to 2 leaves the already rounded q*h/(2m).
            velocity = first(
                _MES._boris_kick_parts(velocity..., E..., B..., half_kick, 2.0f0, Val(false), ops),
            )
            shift = _MES._scalar_mul(ops, h, velocity[1])
            if !(abs(shift) < L)
                _mes_mark!(flag)
                return nothing
            end
            end_actual = _MES._scalar_add(ops, position, shift)
            mid_actual = _MES._scalar_add(ops, position, _MES._scalar_mul(ops, 0.5f0, shift))
            finish, _, ok1 = _mes_wrap(end_actual, L)
            middle, _, ok2 = _mes_wrap(mid_actual, L)
            if !(
                ok1 &&
                ok2 &&
                _mes_supported(finish) &&
                _mes_supported(middle) &&
                0 <= finish < L &&
                0 <= middle < L &&
                all(_mes_supported, velocity)
            )
                _mes_mark!(flag)
                return nothing
            end
            new_x[p], midpoint[p] = finish, middle
            new_v[1][p], new_v[2][p], new_v[3][p] = velocity
        end
    end
    return nothing
end

function _mhy_predict!(flag, count, out, v, x, fields_E, fields_B, half_kick, dx, n)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            i, j, fraction, valid = _mhy_cic(x[p], dx, n)
            if !valid
                _mes_mark!(flag)
                return nothing
            end
            E = _mhy_gather(flag, fields_E, i, j, fraction)
            B = _mhy_gather(flag, fields_B, i, j, fraction)
            velocity = (v[1][p], v[2][p], v[3][p])
            value = first(
                _MES._euler_kick_parts(
                    velocity...,
                    E...,
                    B...,
                    half_kick,
                    Val(:predict),
                    _MetalYeeBorisOps(flag),
                ),
            )
            all(_mes_supported, value) || _mes_mark!(flag)
            out[1][p], out[2][p], out[3][p] = value
        end
    end
    return nothing
end

function _mhy_deposit!(flag, count, raw, x, v, weight, dx, n)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            i, j, fraction, valid = _mhy_cic(x[p], dx, n)
            if !valid
                _mes_mark!(flag)
                return nothing
            end
            amplitude = weight[p]
            ops = _MetalYeeBorisOps(flag)
            factors = (amplitude, ntuple(c -> _MES._scalar_mul(ops, amplitude, v[c][p]), Val(3))...)
            for c = 1:4
                left = _MES._scalar_mul(ops, factors[c], 1.0f0 - fraction)
                right = _MES._scalar_mul(ops, factors[c], fraction)
                _mes_scatter!(flag, raw[c], i, left)
                _mes_scatter!(flag, raw[c], j, right)
            end
        end
    end
    return nothing
end

function _mhy_accumulate!(flag, count, out, raw, q, dx)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        ops = _MetalYeeBorisOps(flag)
        @inbounds for c = 1:4
            value = _MES._scalar_div(ops, raw[c][i], dx)
            out[c][i] = _MES._charge_moment_parts(out[c][i], q, value, ops).value
        end
    end
    return nothing
end

function _mhy_normalize!(flag, count, n, ui, nfloor)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds density = n[i]
        if !(_mes_supported(density) && density >= nfloor)
            _mes_mark!(flag)
            return nothing
        end
        ops = _MetalYeeBorisOps(flag)
        inverse = _MES._hybrid_density_inverse(density, Float32, ops)
        @inbounds for c = 1:3
            ui[c][i] = _MES._ion_moment_value(ui[c][i], inverse, ops)
        end
    end
    return nothing
end

function _mhy_pressure!(flag, count, pe, ninv, n, Te, nfloor)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds density = n[i]
        if !(_mes_supported(density) && density >= nfloor)
            _mes_mark!(flag)
            return nothing
        end
        ops = _MetalYeeBorisOps(flag)
        @inbounds pe[i] = _MES._isothermal_pressure_value(Te, density, ops)
        @inbounds ninv[i] = _MES._hybrid_density_inverse(density, Float32, ops)
    end
    return nothing
end

function _mhy_ohm!(flag, count, E, ui, B, J, gradp, ninv)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds begin
            u = (ui[1][i], ui[2][i], ui[3][i])
            b = (B[1][i], B[2][i], B[3][i])
            j = (J[1][i], J[2][i], J[3][i])
            inverse, pressure = ninv[i], gradp[i]
            z = 0.0f0
            ops = _MetalYeeBorisOps(flag)
            ex = _MES._ohm_scalar_native(
                u[2],
                u[3],
                b[2],
                b[3],
                j[2],
                j[3],
                inverse,
                z,
                j[1],
                z,
                z,
                pressure,
                ops,
            )
            ey = _MES._ohm_scalar_native(
                u[3],
                u[1],
                b[3],
                b[1],
                j[3],
                j[1],
                inverse,
                z,
                j[2],
                z,
                z,
                nothing,
                ops,
            )
            ez = _MES._ohm_scalar_native(
                u[1],
                u[2],
                b[1],
                b[2],
                j[1],
                j[2],
                inverse,
                z,
                j[3],
                z,
                z,
                nothing,
                ops,
            )
            for (c, value) in enumerate((ex, ey, ez))
                !value.needs_completion && _mes_supported(value.value) || _mes_mark!(flag)
                E[c][i] = value.value
            end
        end
    end
    return nothing
end

@inline _mhy_affine(ops, op, initial, rates::Tuple{Float32}) =
    _MES._rk4_affine_native(op, initial, only(rates), ops)
@inline _mhy_affine(ops, op, initial, rates::NTuple{4,Float32}) =
    _MES._rk4_affine_native(op, initial, rates..., ops)

function _mhy_affine!(flag, count, out, initial, rates, op)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        ops = _MetalYeeBorisOps(flag)
        @inbounds begin
            out[1][i] = initial[1][i]
            for c = 2:3
                value = _mhy_affine(ops, op, initial[c][i], map(rate -> rate[c][i], rates))
                value.resolved && _mes_supported(value.value) || _mes_mark!(flag)
                out[c][i] = value.value
            end
        end
    end
    return nothing
end

function _mhy_axial_and_density!(flag, count, Bx, n, nfloor)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds valid =
            _mes_supported(Bx[i]) &&
            Bx[i] == Bx[1] &&
            (n === nothing || (_mes_supported(n[i]) && n[i] >= nfloor))
        valid || _mes_mark!(flag)
    end
    return nothing
end
