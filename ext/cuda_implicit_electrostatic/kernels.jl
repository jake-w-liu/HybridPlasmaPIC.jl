# A chart's center is a node. Its two faces have indices center-1 and center.
@inline _cie_cell(i, n) = _CH._wrapped_cell(i, n)

function _cie_keys!(status, keys, x, L, dx, n, count)
    p = _ch_index()
    if p <= count
        @inbounds center, _, valid = _cye_location(_CH.TSC(), x[p], L, dx, n)
        if valid
            @inbounds keys[p] = (UInt64(_cie_cell(center, n)) << 32) | UInt64(p)
        else
            _ch_flag!(status, 3, p, 1)
        end
    end
    return nothing
end

function _cie_offsets!(status, offsets, keys, count)
    i = _ch_index()
    if i <= count
        first, last = 1, length(keys) + 1
        target = UInt64(i) << 32
        @inbounds while first < last
            middle = first + (last - first) ÷ 2
            if keys[middle] < target
                first = middle + 1
            else
                last = middle
            end
        end
        @inbounds offsets[i] = first
    end
    return nothing
end

@inline _cie_row(key::UInt64) = Int(key & UInt64(0xffffffff))

# Signed displacement times the normalized path integral of each linear face
# basis function. Both operations use these same charts including across x=0.
@inline function _cie_orbit_faces(crossed, a, b)
    if crossed == 0
        left, right = _cye_tsc_face_weights(CUDA.mul_rn(0.5, CUDA.add_rn(a, b)))
        return CUDA.sub_rn(b, a), (0.0, left, right, 0.0)
    end
    first, second = _cye_chart_boundary(_CH.TSC(), crossed)
    d1 = abs(CUDA.sub_rn(first, a))
    d2 = abs(CUDA.sub_rn(b, second))
    total = CUDA.add_rn(d1, d2)
    if _ch_zero(total)
        at_face = crossed > 0 ? (0.0, 0.0, 1.0, 0.0) : (0.0, 1.0, 0.0, 0.0)
        return 0.0, at_face
    end
    k1, k2 = CUDA.div_rn(d1, total), CUDA.div_rn(d2, total)
    l1, r1 = _cye_tsc_face_weights(CUDA.mul_rn(0.5, CUDA.add_rn(a, first)))
    l2, r2 = _cye_tsc_face_weights(CUDA.mul_rn(0.5, CUDA.add_rn(second, b)))
    a1, a2 = CUDA.mul_rn(k1, l1), CUDA.mul_rn(k1, r1)
    b1, b2 = CUDA.mul_rn(k2, l2), CUDA.mul_rn(k2, r2)
    if crossed > 0
        return total, (0.0, a1, CUDA.add_rn(a2, b1), b2)
    end
    return -total, (b1, CUDA.add_rn(a1, b2), a2, 0.0)
end

@inline _cie_midpoint(a, b) = CUDA.add_rn(CUDA.mul_rn(0.5, a), CUDA.mul_rn(0.5, b))

function _cie_particles!(
    status,
    x1,
    vpred,
    residual,
    impulse,
    work,
    x0,
    v0,
    v1,
    weight,
    mid_E,
    kick,
    q,
    mass,
    h,
    L,
    dx,
    n,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            vbar = _cie_midpoint(v0[p], v1[p])
            distance, drift_ok = _cye_product(h, vbar)
            endpoint, endpoint_ok = _cye_sum(x0[p], distance)
            if !(drift_ok && endpoint_ok && abs(distance) < dx / 2)
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            wrapped, winding = _cye_wrap(endpoint, L)
            c0, f0, valid0 = _cye_location(_CH.TSC(), x0[p], L, dx, n)
            c1, f1, valid1 = _cye_location(_CH.TSC(), wrapped, L, dx, n)
            crossed = (c1 + winding * n) - c0
            if !(
                _ch_supported(wrapped) &&
                0 <= wrapped < L &&
                valid0 &&
                valid1 &&
                _cye_crossing(_CH.TSC(), crossed, f0, f1, distance)
            )
                _ch_flag!(status, 4, p, 2)
                return nothing
            end
            sweep, coefficients = _cie_orbit_faces(crossed, f0, f1)
            faces = ntuple(i -> _cie_cell(c0 + i - 3, n), Val(4))
            electric, gathered = _cye_weighted_gather(mid_E, faces, coefficients)
            change, kicked = _cye_product(kick, electric)
            velocity, velocity_ok = _cye_sum(v0[p], change)
            dv, dv_ok = _cye_sum(v1[p], -v0[p])
            r, r_ok = _cye_sum(dv, -change)
            amplitude, _, charge_ok = _cye_charge_density(q, weight[p], dx)
            swept, swept_ok = _cye_product(amplitude, sweep)
            pieces = ntuple(i -> _cye_product(swept, coefficients[i]), Val(4))
            if !(
                gathered &&
                kicked &&
                velocity_ok &&
                dv_ok &&
                r_ok &&
                charge_ok &&
                swept_ok &&
                all(last, pieces)
            )
                _ch_flag!(status, 5, p, 1)
                return nothing
            end
            weighted_mass, m_ok = _cye_product(mass, weight[p])
            momentum, p_ok = _cye_product(weighted_mass, dv)
            kinetic, k_ok = _cye_product(momentum, vbar)
            force, f_ok = _cye_product(amplitude, electric)
            push, push_ok = _cye_product(force, distance)
            path_distance, path_distance_ok = _cye_product(dx, sweep)
            path, path_ok = _cye_product(force, path_distance)
            if !(m_ok && p_ok && k_ok && f_ok && push_ok && path_distance_ok && path_ok)
                _ch_flag!(status, 5, p, 2)
                return nothing
            end
            x1[p] = wrapped
            vpred[p] = velocity
            residual[p] = abs(r)
            impulse[p] = map(first, pieces)
            work[1][p] = kinetic
            work[2][p] = push
            work[3][p] = path
        end
    end
    return nothing
end

function _cie_midfield!(status, midpoint, E0, E1, n)
    i = _ch_index()
    if i <= n
        @inbounds value = _cie_midpoint(E0[i], E1[i])
        if !_ch_supported(value)
            _ch_flag!(status, 5, i, 3)
            return nothing
        end
        @inbounds midpoint[i] = value
    end
    return nothing
end

# Carry the rounding errors of each ordered sum through every species.
# The three residual vectors are free during both source assemblies.
@inline function _cie_begin_sum(x, acc, i)
    acc.first && return (x, 0.0, 0.0, 0.0)
    @inbounds return (x, acc.tail[i], acc.lo[i], acc.hi[i])
end

@inline function _cie_add_term(words, part)
    x, tail, lo, hi = words
    _, lost = _cx_two_sum(x, part)
    x, ok = _cye_sum(x, part)
    tail, rest = _cx_two_sum(tail, lost)
    lo, hi = CUDA.add_rm(lo, rest), CUDA.add_rp(hi, rest)
    return (x, tail, lo, hi), ok && isfinite(lo) && isfinite(hi)
end

@inline function _cie_finish_sum!(status, grid, i, words, acc, scale, component)
    x, tail, lo, hi = words
    @inbounds begin
        if acc.last
            # Keep the historical value when its error is resolved.
            # The implicit Yee solver uses this same local bound.
            x, ok = _ciy_charge_total(x, tail, lo, hi, scale, acc.atol, acc.rtol)
            ok || _ch_flag!(status, 5, i, component)
        else
            acc.tail[i], acc.lo[i], acc.hi[i] = tail, lo, hi
        end
        grid[i] = x
    end
    return nothing
end

function _cie_assemble_impulse!(status, I, pieces, keys, offsets, acc, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            words = _cie_begin_sum(I[i], acc, i)
            for shift = -1:2
                bin = _cie_cell(i - 1 + shift, n)
                for row = offsets[bin]:(offsets[bin+1]-1)
                    words, valid = _cie_add_term(words, pieces[_cie_row(keys[row])][3-shift])
                    if !valid
                        _ch_flag!(status, 5, i, 4)
                        return nothing
                    end
                end
            end
            _cie_finish_sum!(status, I, i, words, acc, 1.0, 4)
        end
    end
    return nothing
end

function _cie_assemble_charge!(status, rho, x, w, q, keys, offsets, L, dx, acc, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            words = _cie_begin_sum(rho[i], acc, i)
            for shift = -2:2
                bin = _cie_cell(i - 1 + shift, n)
                for row = offsets[bin]:(offsets[bin+1]-1)
                    p = _cie_row(keys[row])
                    center, f, valid = _cye_location(_CH.TSC(), x[p], L, dx, n)
                    _, load, loaded = _cye_charge_density(q, w[p], dx)
                    if !(valid && loaded)
                        _ch_flag!(status, 5, p, 5)
                        return nothing
                    end
                    stencil = _cye_tsc_node_weights(f)
                    for k = 1:3
                        _cie_cell(center + k - 2, n) == i || continue
                        part, resolved = _cye_product(stencil[k], load)
                        words, finite = _cie_add_term(words, part)
                        if !(resolved && finite)
                            _ch_flag!(status, 5, i, 6)
                            return nothing
                        end
                    end
                end
            end
            _cie_finish_sum!(status, rho, i, words, acc, dx, 6)
        end
    end
    return nothing
end

function _cie_ampere!(
    status,
    prediction,
    residual,
    grid_work,
    field_work,
    E0,
    E1,
    I,
    midpoint,
    dx,
    n,
)
    i = _ch_index()
    if i <= n
        @inbounds begin
            updated, updated_ok = _cye_sum(E0[i], -I[i])
            change, change_ok = _cye_sum(E1[i], -E0[i])
            r, residual_ok = _cye_sum(change, I[i])
            load, loaded = _cye_product(dx, midpoint[i])
            field, field_ok = _cye_product(load, change)
            grid, grid_ok = _cye_product(load, I[i])
            if !(updated_ok && change_ok && residual_ok && loaded && field_ok && grid_ok)
                _ch_flag!(status, 5, i, 7)
                return nothing
            end
            prediction[i] = updated
            residual[i] = abs(r)
            grid_work[i] = grid
            field_work[i] = field
        end
    end
    return nothing
end

@inline function _cie_constraint!(status, destination, i, value, slot)
    @inbounds destination[i] = value
    return nothing
end

function _cie_constraints!(status, gauss, continuity, rho0, rho1, E, I, dx, atol, rtol, n)
    i = _ch_index()
    if i <= n
        j = _cye_previous(i, n)
        @inbounds begin
            enclosed, enclosed_ok = _cye_product(dx, rho1[i])
            divergence, divergence_ok = _cye_sum(E[i], -E[j])
            g, g_ok = _cye_sum(divergence, -enclosed)
            change, change_ok = _cye_sum(rho1[i], -rho0[i])
            source, source_ok = _cye_product(dx, change)
            flux, flux_ok = _cye_sum(I[i], -I[j])
            c, c_ok = _cye_sum(source, flux)
            if !(enclosed_ok && divergence_ok && g_ok && change_ok && source_ok && flux_ok && c_ok)
                _ch_flag!(status, 5, i, 8)
                return nothing
            end
            gs = max(1.0, abs(enclosed), abs(divergence))
            cs = max(1.0, abs(source), abs(flux))
            if abs(g) > CUDA.add_rn(atol, CUDA.mul_rn(rtol, gs)) ||
               abs(c) > CUDA.add_rn(atol, CUDA.mul_rn(rtol, cs))
                _ch_flag!(status, 6, i, 1)
                return nothing
            end
            # Both implicit solvers keep the historical rounded maxima.
            # Check the two balances again on the stored operands before
            # a rounded spacing product can erase the whole defect.
            div_e = _ciy_difference(_ciy_exact(E[i]), _ciy_exact(E[j]))
            charge = _ciy_scale(dx, _ciy_exact(rho1[i]))
            delta = _ciy_difference(_ciy_exact(rho1[i]), _ciy_exact(rho0[i]))
            increment = _ciy_scale(dx, delta)
            inflow = _ciy_difference(_ciy_exact(I[j]), _ciy_exact(I[i]))
            _ciy_balance_ok(div_e, charge, atol, rtol) &&
                _ciy_balance_ok(increment, inflow, atol, rtol) || _ch_flag!(status, 6, i, 2)
            _cie_constraint!(status, gauss, i, CUDA.div_rn(abs(g), gs), 4)
            _cie_constraint!(status, continuity, i, CUDA.div_rn(abs(c), cs), 5)
        end
    end
    return nothing
end
