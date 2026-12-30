# Float64 needs a low word too. Adjacent nodes in the same uniformly
# drifting cloud can have different spacings. Rounding each update at
# the magnitude of the absolute coordinate eventually separates them.
@inline function _cx_offset_valid(x::Float64, tail, L::Float64, primed)
    _ch_supported(tail) && (primed || iszero(tail)) || return false
    origin = iszero(x) && tail < 0 ? L : x
    return origin + tail == origin
end

@inline function _cx_compensated_drift(x::Float64, tail, v, h, L::Float64)
    move = CUDA.mul_rn(v, h)
    if !_ch_supported(move) || _CH._deposition_product_lost(v, h, move)
        return NaN, NaN
    end
    low = CUDA.fma_rn(v, h, -move)
    # Reduce each part first, including the FMA remainder on long
    # flights. Centered shifts use exact subtractions at the seam.
    high = _ch_center_shift(abs(move) >= L ? rem(move, L) : move, L)
    low = _ch_center_shift(abs(low) >= L ? rem(low, L) : low, L)
    a, e = _cx_two_sum(_ch_center_shift(x, L), high)
    b, f = _cx_two_sum(_ch_center_shift(a, L), low)
    c, g = _cx_two_sum(_ch_center_shift(b, L), tail)
    z, r = _cx_two_sum(c, CUDA.add_rn(CUDA.add_rn(e, f), g))
    if z < 0
        t, u = _cx_two_sum(L, z)
        z, r = _cx_two_sum(t, CUDA.add_rn(u, r))
    end
    return (iszero(z) || z == L ? 0.0 : z), r
end

# A velocity iterate determines both drift points. Derive both from
# the accepted position, including the same opening remainder.
function _cpem_drift!(status, mid, out, x, v, trial, initial, h, L, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            velocity = ntuple(Val(3)) do d
                initial && (trial[d][p] = v[d][p])
                left, right = Float64(v[d][p]), Float64(trial[d][p])
                total = CUDA.add_rn(left, right)
                # Two finite velocities can have an unrepresentable sum.
                # If the sum overflows, both halves are exact and finite.
                u = isfinite(total) ? total / 2 : CUDA.add_rn(left / 2, right / 2)
                iszero(u) && left != -right && _ch_flag!(status, 8, p, d)
                a = _cpem_store(status, u, typeof(h), p, d)
                mid.v[d][p] = a
                a
            end
            _cex_drift_at!(status, mid.x, x, velocity, mid.offsets, L, h / 2, p)
            _cex_drift_at!(status, out.x, x, velocity, out.offsets, L, h, p)
        end
    end
    return nothing
end

# One reusable signed bin array per scalar component. This order keeps
# charge cancellation independent of the order of the atomic additions.
function _cpem_current!(
    status,
    bins,
    x::NTuple{D},
    v,
    weight,
    q,
    volume,
    dx,
    n,
    shape,
    count,
) where {D}
    p = _ch_index()
    if p <= count
        # Zero current gives no digits on any cell of the cloud.
        # Position and velocity validity are checked by the drift.
        @inbounds iszero(v[p]) && return nothing
        st = _cx_stencil(status, shape, x, p, dx, n)
        stamp = CartesianIndices(ntuple(d -> length(st[d][2]), Val(D)))
        @inbounds for cell in stamp
            o = Tuple(cell)
            factors = ntuple(d -> Float64(st[d][2][o[d]]), Val(D))
            atom, ok = _cesr_product(
                (Float64(q), Float64(weight[p]), Float64(v[p]), factors...),
                Float64(volume),
            )
            idx = _CH._stencil_node_index(st, n, o, Val(:periodic))
            if !(ok && _cex_bin_atom!(bins, prod(n), LinearIndices(n)[idx...], atom, typeof(q)))
                _ch_flag!(status, 5, p, 3)
                return nothing
            end
        end
    end
    return nothing
end

# A rounded prediction can equal the trial even when the represented
# endpoints violate the midpoint equation. Check the actual Lorentz
# balance as well, with the absolute tolerance used by this solver.
@inline function _cpem_lorentz_defect(u, t, mid, e, scaled_b, kick, d)
    j, k = _cye_next(d, 3), _cye_previous(d, 3)
    left = _ciy_rotation(scaled_b[k], mid[j], u[j], t[j], nothing)
    right = _ciy_rotation(scaled_b[j], mid[k], u[k], t[k], nothing)
    electric = _ciy_scale(2 * kick, e[d] isa Float64 ? _ciy_exact(e[d]) : e[d])
    impulse = _ciy_compensated_add(electric, _ciy_difference(left, right))
    change = _ciy_difference(_ciy_exact(t[d]), _ciy_exact(u[d]))
    return _ciy_abs_bound(_ciy_difference(change, impulse))
end

# Recompute the Lorentz balance from both stored endpoints. A one-spacing
# field increment can disappear when the midpoint is stored, then a large
# kick or velocity can amplify the missing half spacing beyond tolerance.
# Apply the represented axis weights separately to enclose products as
# well as the sum, even when the tensor weight alone would underflow.
function _cpem_endpoint_force!(
    status,
    v,
    trial,
    x::NTuple{D},
    opening,
    closing,
    kick,
    dx,
    n,
    shape,
    count,
) where {D}
    p = _ch_index()
    if p <= count
        st = _cx_stencil(status, shape, x, p, dx, n)
        stamp = CartesianIndices(ntuple(d -> length(st[d][2]), Val(D)))
        fields = ntuple(_ -> _ciy_exact(0.0), Val(6))
        @inbounds for cell in stamp
            o = Tuple(cell)
            idx = _CH._stencil_node_index(st, n, o, Val(:periodic))
            prior = fields
            fields = ntuple(Val(6)) do k
                @inbounds a, b = opening[k][idx...], closing[k][idx...]
                term = _ciy_mean(Float64(a), Float64(b))
                for d = 1:D
                    @inbounds term = _ciy_scale(Float64(st[d][2][o[d]]), term)
                end
                _ciy_compensated_add(prior[k], term)
            end
        end
        @inbounds u = ntuple(d -> Float64(v[d][p]), Val(3))
        @inbounds t = ntuple(d -> Float64(trial[d][p]), Val(3))
        mid = map(_ciy_mean, u, t)
        scaled_b = let gathered = fields
            ntuple(d -> _ciy_scale(2 * kick, gathered[d+3]), Val(3))
        end
        for d = 1:3
            defect = _cpem_lorentz_defect(u, t, mid, fields, scaled_b, kick, d)
            _cpem_max!(status, 4, defect, p)
        end
    end
    return nothing
end

function _cpem_predict!(status, next, trial, v, x, E, B, kick, relaxation, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            u = ntuple(d -> Float64(v[d][p]), Val(3))
            charged = !iszero(kick)
            # The next trial alternates between two velocity buffers.
            # A neutral marker keeps its opening velocity. Preserve the
            # old zero-impulse arithmetic when it can change a zero sign.
            if !charged && !any(a -> isequal(a, -0.0), u)
                for d = 1:3
                    next[d][p] = v[d][p]
                end
                return nothing
            end
            e = map(Float64, _cx_force_at(status, E, x, dx, n, shape, p, charged))
            b = map(Float64, _cx_force_at(status, B, x, dx, n, shape, p, charged))
            t = ntuple(d -> Float64(trial[d][p]), Val(3))
            mid = map(_ciy_mean, u, t)
            # Scale B before either velocity product. An unscaled v × B
            # can overflow for parallel motion, even at zero charge.
            scaled_b = map(z -> _ciy_scale(2 * kick, _ciy_exact(z)), b)
            # kick is the rounded q h/(2m), evaluated from the original
            # factors. Passing 2 as the duration preserves that coefficient.
            predicted, parts = _CH._boris_kick_parts(u..., e..., b..., kick, 2.0, _CUDARNOps())
            all(_ch_supported, parts) && parts[9] > 0 || _ch_flag!(status, 4, p, 0)
            for d = 1:3
                _CH._deposition_product_lost(e[d], kick, parts[1+d]) && _ch_flag!(status, 4, p, d)
                _CH._deposition_product_lost(b[d], kick, parts[4+d]) &&
                    _ch_flag!(status, 4, p, 3 + d)
                # With no rotation in this component the whole electric
                # impulse can be rounded once. Two half-kicks can each
                # vanish even if the full impulse spans a spacing.
                axial = iszero(b[_cye_next(d, 3)]) && iszero(b[_cye_previous(d, 3)])
                target = axial ? CUDA.fma_rn(2 * kick, e[d], u[d]) : predicted[d]
                a = _cpem_store(status, target, eltype(v[d]), p, d)
                old = trial[d][p]
                # Always test the undamped Boris residual. Relaxation
                # affects only the direction of a subsequent proposal.
                drift = _cpem_delta(a, t[d])
                defect = _cpem_lorentz_defect(u, t, mid, e, scaled_b, kick, d)
                _cpem_max!(status, 4, max(_ciy_abs_bound(drift), defect), p)
                if relaxation != 1.0 && a != old
                    value = fma(relaxation, target - Float64(old), Float64(old))
                    mixed = eltype(v[d])(value)
                    if _ch_supported(mixed) && mixed != old && (iszero(value) || !iszero(mixed))
                        a = mixed
                    end
                end
                next[d][p] = a
            end
        end
    end
    return nothing
end

# Keep separate sums of signed binary64 terms for kinetic change,
# electric work on particles, raw grid work, corrected grid work and
# Maxwell energy change. Use (x-y)(x+y) to resolve small differences.
@inline function _cpem_receipt!(status, digits, slot, i, values, divisor)
    x, ok = _cesr_product(values, divisor)
    if ok
        _cyp_bin_add!(digits, 5, slot, x)
    else
        _ch_flag!(status, 9, i, slot)
    end
    return nothing
end
function _cpem_particle_work!(
    status,
    tolerance,
    digits,
    x,
    v,
    trial,
    vmid,
    weight,
    m,
    q,
    h,
    E,
    dx,
    n,
    shape,
    count,
)
    p = _ch_index()
    if p <= count && reinterpret(Float64, @inbounds(status[4])) <= tolerance
        e = map(Float64, _cx_force_at(status, E, x, dx, n, shape, p))
        @inbounds for d = 1:3
            a = Float64(v[d][p])
            b = Float64(trial[d][p])
            w = Float64(weight[p])
            if !iszero(w) && b != a
                total = CUDA.add_rn(b, a)
                # Preserve all finite historical factors. The exceptional
                # branch occurs only for Float64 and uses the same mean as drift.
                sum_v, divisor = isfinite(total) ? (total, 2.0) : (Float64(vmid[d][p]), 1.0)
                _cpem_receipt!(status, digits, 1, p, (w, m, b - a, sum_v), divisor)
            end
            _cpem_receipt!(status, digits, 2, p, (h, w, q, Float64(vmid[d][p]), e[d]), 1.0)
        end
    end
    return nothing
end

function _cpem_grid_work!(status, tolerance, digits, e0, b0, E, B, em, raw, J, h, c2, volume, count)
    i = _ch_index()
    if i <= count && reinterpret(Float64, @inbounds(status[4])) <= tolerance
        @inbounds for d = 1:3
            e = Float64(em[d][i])
            _cpem_receipt!(status, digits, 3, i, (h, volume, e, Float64(raw[d][i])), 1.0)
            _cpem_receipt!(status, digits, 4, i, (h, volume, e, Float64(J[d][i])), 1.0)
            u, v = Float64(e0[d][i]), Float64(E[d][i])
            _cpem_receipt!(status, digits, 5, i, (volume, v - u, v + u), 2.0)
            r, s = Float64(b0[d][i]), Float64(B[d][i])
            _cpem_receipt!(status, digits, 5, i, (volume, c2, s - r, s + r), 2.0)
        end
    end
    return nothing
end
