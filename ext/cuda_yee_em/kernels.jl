@inline _cye_next(i, n) = i == n ? 1 : i + 1
@inline _cye_previous(i, n) = i == 1 ? n : i - 1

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

@inline function _cye_node_gather(field, i, j, f)
    @inbounds begin
        a, oka = _cye_product(field[i], CUDA.sub_rn(1.0, f))
        b, okb = _cye_product(field[j], f)
    end
    value = CUDA.add_rn(a, b)
    return value, oka && okb && _ch_supported(value)
end

function _cye_gather!(status, Ep, Bp, E, B, x, L, dx, n, count)
    p = _ch_index()
    if p <= count
        @inbounds cell, f, valid = _cye_location(x[p], L, dx, n)
        if !valid
            _ch_flag!(status, 3, p, 0)
            return nothing
        end
        i = _CH._wrapped_cell(cell, n)
        j = _cye_next(i, n)
        ey, oky = _cye_node_gather(E[2], i, j, f)
        ez, okz = _cye_node_gather(E[3], i, j, f)
        oky && okz || _ch_flag!(status, 3, p, 1)
        @inbounds begin
            Ep[1][p], Ep[2][p], Ep[3][p] = E[1][i], ey, ez
            # Bx is already validated constant and copied by both field rows.
            Bp[1][p], Bp[2][p], Bp[3][p] = B[1][i], B[2][i], B[3][i]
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
            result =
                first(_CH._boris_kick_parts(u..., e..., b..., qm, half, Val(false), _CUDARNOps()))
            for c = 1:3
                _ch_supported(result[c]) || _ch_flag!(status, 4, p, c)
                out[c][p] = result[c]
            end
        end
    end
    return nothing
end

@inline function _cye_charge_density(q, weight, dx)
    amplitude, resolved = _cye_product(q, weight)
    value = CUDA.div_rn(amplitude, dx)
    # The current shares the same represented amplitude before division.
    valid = resolved && _ch_supported(value) && (_ch_zero(amplitude) || !_ch_zero(value))
    return amplitude, value, valid
end

function _cye_deposit!(status, rho, x, weight, q, L, dx, n, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            cell, f, valid = _cye_location(x[p], L, dx, n)
            _, density, resolved = _cye_charge_density(q, weight[p], dx)
        end
        lower, okl = _cye_product(density, CUDA.sub_rn(1.0, f))
        upper, oku = _cye_product(density, f)
        if !(valid && resolved && okl && oku)
            _ch_flag!(status, 5, p, 1)
            return nothing
        end
        i = _CH._wrapped_cell(cell, n)
        !_ch_zero(lower) && CUDA.atomic_add!(pointer(rho, i), lower)
        !_ch_zero(upper) && CUDA.atomic_add!(pointer(rho, _cye_next(i, n)), upper)
    end
    return nothing
end

# One straight piece inside a cell. The exact logical duration fraction is
# given by length/total for a crossing, or one for the stationary/same-cell row.
@inline function _cye_trajectory_piece!(I, cell, a, b, fraction, q, load_y, load_z, n)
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

@inline function _cye_wrap(endpoint, L)
    if endpoint < 0
        x = CUDA.add_rn(endpoint, L)
        return x >= L ? (0.0, 0) : (x, -1)
    elseif endpoint >= L
        return CUDA.sub_rn(endpoint, L), 1
    end
    return endpoint, 0
end

function _cye_drift_current!(status, xnew, I, x, v, weight, q, h, L, dx, n, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            distance, resolved = _cye_product(h, v[1][p])
            endpoint = CUDA.add_rn(x[p], distance)
            if !(resolved && abs(distance) < dx / 2 && _ch_supported(endpoint))
                _ch_flag!(status, 4, p, 4)
                return nothing
            end
            wrapped, winding = _cye_wrap(endpoint, L)
            if !(_ch_supported(wrapped) && 0 <= wrapped < L)
                _ch_flag!(status, 4, p, 5)
                return nothing
            end
            xnew[p] = wrapped
            amplitude, density, valid = _cye_charge_density(q, weight[p], dx)
            if !valid
                _ch_flag!(status, 5, p, 1)
                return nothing
            end
            _ch_zero(amplitude) && return nothing
            c0, f0, valid0 = _cye_location(x[p], L, dx, n)
            c1, f1, valid1 = _cye_location(wrapped, L, dx, n)
            c1 += winding * n
            crossed = c1 - c0
            if !(valid0 && valid1 && -1 <= crossed <= 1)
                _ch_flag!(status, 5, p, 2)
                return nothing
            end
            vy, oky = _cye_product(v[2][p], h)
            vz, okz = _cye_product(v[3][p], h)
            load_y, okl = _cye_product(density, vy)
            load_z, okr = _cye_product(density, vz)
            if !(oky && okz && okl && okr)
                _ch_flag!(status, 5, p, 3)
                return nothing
            end
            if crossed == 0
                ok = _cye_trajectory_piece!(I, c0, f0, f1, 1.0, amplitude, load_y, load_z, n)
            else
                interface0, interface1 = crossed > 0 ? (1.0, 0.0) : (0.0, 1.0)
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
                        I,
                        c0,
                        f0,
                        interface0,
                        t0,
                        amplitude,
                        load_y,
                        load_z,
                        n,
                    ) &&
                    _cye_trajectory_piece!(I, c1, interface1, f1, t1, amplitude, load_y, load_z, n)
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

function _cye_magnetic!(status, out, B, E, factor, n, count)
    i = _ch_index()
    if i <= count
        j = _cye_next(i, n)
        @inbounds begin
            y, oky = _cye_curl_increment(E[3][j], E[3][i], factor)
            z, okz = _cye_curl_increment(E[2][j], E[2][i], factor)
            by = CUDA.add_rn(B[2][i], y)
            bz = CUDA.sub_rn(B[3][i], z)
            oky && okz && _ch_supported(by) && _ch_supported(bz) || _ch_flag!(status, 2, i, 2)
            out[1][i], out[2][i], out[3][i] = B[1][i], by, bz
        end
    end
    return nothing
end

function _cye_electric!(status, out, E, B, I, factor, n, count)
    i = _ch_index()
    if i <= count
        j = _cye_previous(i, n)
        @inbounds begin
            y, oky = _cye_curl_increment(B[3][i], B[3][j], factor)
            z, okz = _cye_curl_increment(B[2][i], B[2][j], factor)
            ey_vacuum = CUDA.sub_rn(E[2][i], y)
            ez_vacuum = CUDA.add_rn(E[3][i], z)
            ex = _ch_zero(I[1][i]) ? E[1][i] : CUDA.sub_rn(E[1][i], I[1][i])
            ey = CUDA.sub_rn(ey_vacuum, I[2][i])
            ez = CUDA.sub_rn(ez_vacuum, I[3][i])
            oky &&
                okz &&
                _ch_supported(ey_vacuum) &&
                _ch_supported(ez_vacuum) &&
                _ch_supported(ex) &&
                _ch_supported(ey) &&
                _ch_supported(ez) || _ch_flag!(status, 2, i, 3)
            out[1][i], out[2][i], out[3][i] = ex, ey, ez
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
