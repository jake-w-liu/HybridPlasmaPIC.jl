@inline function _aoh_product(status, a, b, i, channel)
    value = CUDA.mul_rn(a, b)
    if !_ch_supported(value) || (!iszero(a) && !iszero(b) && iszero(value))
        _ch_flag!(status, 9, i, channel)
    end
    return value
end

function _aoh_particle_values!(status, x, v, weight, L, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            _ch_supported(x[p]) && 0 <= x[p] <= L || _ch_flag!(status, 1, p, 1)
            _ch_supported(weight[p]) && weight[p] >= 0 || _ch_flag!(status, 1, p, 5)
            for c = 1:3
                _ch_supported(v[c][p]) || _ch_flag!(status, 1, p, c + 1)
            end
        end
    end
    return nothing
end

@inline function _aoh_cic(x, L, dx, n)
    s = x == L ? Float64(n - 1) : CUDA.div_rn(x, dx)
    lo = floor(s)
    0 <= lo <= n - 1 || return ((0, (0.0, 0.0)), false)
    fraction = CUDA.sub_rn(s, lo)
    return ((unsafe_trunc(Int, lo), (CUDA.sub_rn(1.0, fraction), fraction)), true)
end

function _aoh_deposit!(status, raw, x, v, weight, q, L, dx, n, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            iszero(weight[p]) && return nothing
            (base, shape), valid = _aoh_cic(x[p], L, dx, n)
            if !valid
                _ch_flag!(status, 5, p, 0)
                return nothing
            end
            charge = _aoh_product(status, q, weight[p], p, 1)
            vals = (
                charge,
                _aoh_product(status, charge, v[1][p], p, 2),
                _aoh_product(status, charge, v[2][p], p, 3),
                _aoh_product(status, charge, v[3][p], p, 4),
            )
            for k = 1:2
                iszero(shape[k]) && continue
                i = clamp(base + k, 1, n)
                for c = 1:4
                    value = _aoh_product(status, vals[c], shape[k], p, c)
                    CUDA.atomic_add!(pointer(raw[c], i), value)
                end
            end
        end
    end
    return nothing
end

@inline _aoh_volume(i, n, dx) = i == 1 || i == n ? dx / 2 : dx

function _aoh_finish_moments!(status, n, ui, raw, dx, floor, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            charge = raw[1][i]
            density = CUDA.div_rn(charge, _aoh_volume(i, count, dx))
            if !(_ch_supported(charge) && charge > 0 && _ch_supported(density) && density >= floor)
                _ch_flag!(status, 5, i, 1)
                return nothing
            end
            n[i] = density
            for c = 1:3
                momentum = raw[c+1][i]
                velocity = CUDA.div_rn(momentum, charge)
                if !_ch_supported(momentum) ||
                   !_ch_supported(velocity) ||
                   (!iszero(momentum) && iszero(velocity))
                    _ch_flag!(status, 5, i, c + 1)
                end
                ui[c][i] = velocity
            end
        end
    end
    return nothing
end

@inline function _aoh_derivative(status, a, i, n, dx)
    left, right = max(1, i - 1), min(n, i + 1)
    @inbounds difference = CUDA.sub_rn(a[right], a[left])
    value = CUDA.div_rn(difference, (right - left) * dx)
    _ch_supported(difference) && _ch_supported(value) && (iszero(difference) || !iszero(value)) ||
        _ch_flag!(status, 6, i, 1)
    return value
end

function _aoh_pressure!(status, pressure, ninv, n, Te, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            pressure[i] = _aoh_product(status, Te, n[i], i, 1)
            inverse = CUDA.div_rn(1.0, n[i])
            _ch_supported(inverse) && inverse > 0 || _ch_flag!(status, 6, i, 1)
            ninv[i] = inverse
        end
    end
    return nothing
end

function _aoh_curl_pressure!(status, J, gradp, B, pressure, dx, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            J[1][i] = 0.0
            J[2][i] = -_aoh_derivative(status, B[3], i, count, dx)
            J[3][i] = _aoh_derivative(status, B[2], i, count, dx)
            gradp[1][i] = _aoh_derivative(status, pressure, i, count, dx)
        end
    end
    return nothing
end

function _aoh_current!(status, J, B, dx, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            J[1][i] = 0.0
            J[2][i] = -_aoh_derivative(status, B[3], i, count, dx)
            J[3][i] = _aoh_derivative(status, B[2], i, count, dx)
        end
    end
    return nothing
end

@inline function _aoh_advective_sat(status, by, bz, velocity, normal, target, volume, i)
    sigma = max(0.0, -normal * velocity)
    iszero(sigma) && return 0.0, 0.0
    py = _aoh_product(status, sigma, CUDA.sub_rn(by, target[1]), i, 3)
    pz = _aoh_product(status, sigma, CUDA.sub_rn(bz, target[2]), i, 3)
    sy, sz = -CUDA.div_rn(py, volume), -CUDA.div_rn(pz, volume)
    _ch_supported(sy) &&
        _ch_supported(sz) &&
        (iszero(py) || !iszero(sy)) &&
        (iszero(pz) || !iszero(sz)) || _ch_flag!(status, 9, i, 3)
    return sy, sz
end

function _aoh_rate_work!(status, rate, values, E, B, J, u, targets, dx, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            by, bz = B[2][i], B[3][i]
            ey, ez = E[2][i], E[3][i]
            ry = _aoh_derivative(status, E[3], i, n, dx)
            rz = -_aoh_derivative(status, E[2], i, n, dx)
            volume = _aoh_volume(i, n, dx)
            raw =
                CUDA.add_rn(_aoh_product(status, by, ry, i, 1), _aoh_product(status, bz, rz, i, 1))
            current = CUDA.add_rn(
                _aoh_product(status, J[2][i], ey, i, 2),
                _aoh_product(status, J[3][i], ez, i, 2),
            )
            rate[1][i] = 0.0
            sat = assembly = left = right = 0.0
            if i == 1 || i == n
                side = i == 1 ? 1 : 2
                normal = i == 1 ? -1.0 : 1.0
                sy, sz =
                    _aoh_advective_sat(status, by, bz, u[1][i], normal, targets[side], volume, i)
                stored_y, stored_z = CUDA.add_rn(ry, sy), CUDA.add_rn(rz, sz)
                sat = CUDA.add_rn(
                    _aoh_product(status, by, sy, i, 3),
                    _aoh_product(status, bz, sz, i, 3),
                )
                combined = CUDA.add_rn(
                    _aoh_product(status, by, stored_y, i, 4),
                    _aoh_product(status, bz, stored_z, i, 4),
                )
                assembly = CUDA.sub_rn(CUDA.sub_rn(combined, raw), sat)
                flux =
                    normal * CUDA.sub_rn(
                        _aoh_product(status, ey, bz, i, 5),
                        _aoh_product(status, ez, by, i, 6),
                    )
                left, right = i == 1 ? (flux, 0.0) : (0.0, flux)
                ry, rz = stored_y, stored_z
            end
            _ch_supported(ry) && _ch_supported(rz) || _ch_flag!(status, 6, i, 2)
            rate[2][i], rate[3][i] = ry, rz
            values[1][i] = _aoh_product(status, volume, raw, i, 1)
            values[2][i] = _aoh_product(status, volume, current, i, 2)
            values[3][i] = _aoh_product(status, volume, sat, i, 3)
            values[4][i] = _aoh_product(status, volume, assembly, i, 4)
            values[5][i], values[6][i] = left, right
            _ch_supported(left) && _ch_supported(right) || _ch_flag!(status, 9, i, 5)
        end
    end
    return nothing
end

function _aoh_magnetic_energy!(status, out, B, dx, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            by, bz = B[2][i], B[3][i]
            energy =
                CUDA.add_rn(_aoh_product(status, by, by, i, 1), _aoh_product(status, bz, bz, i, 1))
            out[i] = _aoh_product(status, _aoh_volume(i, n, dx) / 2, energy, i, 1)
        end
    end
    return nothing
end

function _aoh_gather!(status, out, field, x, L, dx, n, count)
    p = _ch_index()
    if p <= count
        @inbounds row, valid = _aoh_cic(x[p], L, dx, n)
        if !valid
            _ch_flag!(status, 3, p, 0)
            return nothing
        end
        value = _CH._gather_vector_stencil(
            (row,),
            (n,),
            CartesianIndices((2,)),
            Float64,
            Val(:fold_x),
            Val(false),
            _CUDARNOps(),
        ) do index
            @inbounds (field[1][index[1]], field[2][index[1]], field[3][index[1]])
        end
        for c = 1:3
            _ch_supported(value[c]) || _ch_flag!(status, 3, p, c)
            @inbounds out[c][p] = value[c]
        end
    end
    return nothing
end

@inline _aoh_hit(overrun) = overrun > 0 || (iszero(overrun) && !signbit(overrun))

@inline function _aoh_reflect(x, speed, h, L)
    if speed < 0
        overrun = CUDA.fma_rn(-speed, h, -x)
        return _aoh_hit(overrun) ? (overrun, -speed, 1) : (-overrun, speed, 0)
    elseif speed > 0 && x >= L / 2
        # The gap is exact by Sterbenz. The sign of the fused residual gets
        # the contact side even when an underflow rounds to signed zero.
        gap = CUDA.sub_rn(L, x)
        overrun = CUDA.fma_rn(speed, h, -gap)
        _aoh_hit(overrun) && return (CUDA.sub_rn(L, overrun), -speed, 2)
    end
    return CUDA.fma_rn(speed, h, x), speed, 0
end

function _aoh_boris_drift!(
    status,
    xout,
    vout,
    work,
    x,
    v,
    E,
    B,
    weight,
    q,
    m,
    qm,
    h,
    L,
    absorbing,
    exits,
    keep,
    kick,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            old = (v[1][p], v[2][p], v[3][p])
            electric = (E[1][p], E[2][p], E[3][p])
            magnetic = (B[1][p], B[2][p], B[3][p])
            kicked = first(
                _CH._boris_kick_parts(
                    old...,
                    electric...,
                    magnetic...,
                    qm,
                    h,
                    Val(false),
                    _CUDARNOps(),
                ),
            )
            travel = CUDA.mul_rn(abs(kicked[1]), h)
            if !all(_ch_supported, kicked) || !(0 <= travel < L / 2)
                _ch_flag!(status, 4, p, 4)
                return nothing
            end
            endpoint, axial, face = _aoh_reflect(x[p], kicked[1], h, L)
            absorbed = exits !== nothing && face != 0 && absorbing[face]
            if exits !== nothing
                exits[p] = absorbed ? Int32(face) : Int32(0)
                keep[p] = Int32(!absorbed)
            end
            if absorbed
                endpoint, axial = (face == 1 ? 0.0 : L), kicked[1]
            end
            if !(_ch_supported(endpoint) && 0 <= endpoint <= L)
                _ch_flag!(status, 4, p, 4)
                return nothing
            end
            xout[p] = endpoint
            vout[1][p], vout[2][p], vout[3][p] = axial, kicked[2], kicked[3]
            kinetic = electric_work = 0.0
            for c = 1:3
                average = CUDA.add_rn(old[c] / 2, kicked[c] / 2)
                kinetic = CUDA.add_rn(
                    kinetic,
                    _aoh_product(status, average, CUDA.sub_rn(kicked[c], old[c]), p, c),
                )
                electric_work =
                    CUDA.add_rn(electric_work, _aoh_product(status, average, electric[c], p, c))
            end
            macro_mass = _aoh_product(status, m, weight[p], p, 1)
            macro_charge = _aoh_product(status, q, weight[p], p, 2)
            if kick !== nothing
                for c = 1:3
                    kick[c][p] =
                        _aoh_product(status, macro_mass, CUDA.sub_rn(kicked[c], old[c]), p, c)
                end
            end
            impulse =
                face == 0 || absorbed ? 0.0 : 2 * _aoh_product(status, macro_mass, kicked[1], p, 3)
            work[1][p] = _aoh_product(status, macro_mass, kinetic, p, 1)
            work[2][p] = _aoh_product(
                status,
                _aoh_product(status, h, macro_charge, p, 2),
                electric_work,
                p,
                2,
            )
            work[3][p], work[4][p] = face == 1 ? (impulse, 0.0) : (0.0, impulse)
            _ch_supported(impulse) || _ch_flag!(status, 9, p, 3)
        end
    end
    return nothing
end

function _aoh_equal_fields!(status, actual, saved, count)
    i = _ch_index()
    if i <= count
        @inbounds for c in eachindex(actual)
            isequal(actual[c][i], saved[c][i]) || _ch_flag!(status, 6, i, c)
        end
    end
    return nothing
end
