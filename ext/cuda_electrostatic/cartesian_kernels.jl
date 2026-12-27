# Number moments remain unsigned until the per-species reduction.
# The order of multiplication matches the resident Cartesian gather.
function _cex_deposit!(status, raw, x::NTuple{D}, weight, dx, n, shape, count) where {D}
    p = _ch_index()
    if p <= count
        stencil = _cx_stencil(status, shape, x, p, dx, n)
        stamp = CartesianIndices(ntuple(d -> length(stencil[d][2]), Val(D)))
        @inbounds for cell in stamp
            o = Tuple(cell)
            contribution = Float64(weight[p])
            for d = 1:D
                coefficient = Float64(stencil[d][2][o[d]])
                value = CUDA.mul_rn(contribution, coefficient)
                if !_ch_supported(value) ||
                   _CH._deposition_product_lost(contribution, coefficient, value)
                    _ch_flag!(status, 5, p, d)
                    return nothing
                end
                contribution = value
            end
            node = _CH._stencil_node_index(stencil, n, o, Val(:periodic))
            CUDA.atomic_add!(pointer(raw, LinearIndices(n)[node...]), contribution)
        end
    end
    return nothing
end

@inline function _cex_charge(acc, q, raw, volume)
    density = typeof(q)(CUDA.div_rn(raw, Float64(volume)))
    return _CH._charge_moment_parts(acc, q, density, _CUDARNOps()), density
end

function _cex_assemble!(status, rho, raw, q, volume, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            part, density = _cex_charge(rho[i], q, raw[i], volume)
            if !_ch_supported(density) ||
               (!iszero(raw[i]) && iszero(density)) ||
               _CH._deposition_product_lost(q, density, part.increment) ||
               !_ch_supported(part.increment) ||
               !_cht_add_ok(rho[i], part.increment, part.value)
                _ch_flag!(status, 5, i, 1)
            end
            rho[i] = part.value
        end
    end
    return nothing
end

# For a fixed nonnegative scatter the replay order can vary. Apply the
# envelope before rounding to the grid precision and changing charge sign.
function _cex_bounds!(status, lower, upper, raw, q, volume, delta, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            value = raw[i]
            lo = CUDA.mul_rn(min(value, floatmax(Float64)), 1.0 - delta)
            hi = CUDA.mul_rn(value, 1.0 + delta)
            a, b = q < 0 ? (hi, lo) : (lo, hi)
            l, _ = _cex_charge(lower[i], q, a, volume)
            u, _ = _cex_charge(upper[i], q, b, volume)
            lower[i], upper[i] = l.value, u.value
        end
    end
    return nothing
end

# The odd derivative sets a Nyquist wave number to zero on its own
# axis only. A mode with a resolved transverse component still contributes.
function _cex_poisson!(status, out, source, k::NTuple{D}, component, count) where {D}
    i = _ch_index()
    if i <= count
        @inbounds begin
            I = CartesianIndices(size(out))[i]
            v = source[i]
            kd = Float64(k[component][I[component]])
            isfinite(v) || _ch_flag!(status, 8, i, component)
            if iszero(kd)
                out[i] = zero(eltype(out))
            else
                wave = ntuple(d -> Float64(k[d][I[d]]), Val(D))
                m = maximum(abs, wave)
                norm2 = 0.0
                for d in eachindex(wave)
                    a = CUDA.div_rn(wave[d], m)
                    norm2 = CUDA.add_rn(norm2, CUDA.mul_rn(a, a))
                end
                gain = CUDA.div_rn(CUDA.div_rn(CUDA.div_rn(kd, m), norm2), m)
                T = eltype(k[1])
                re = T(CUDA.mul_rn(Float64(imag(v)), gain))
                im = T(CUDA.mul_rn(-Float64(real(v)), gain))
                if !_ch_supported(gain) ||
                   iszero(gain) ||
                   !_ch_supported(re) ||
                   !_ch_supported(im) ||
                   (!iszero(imag(v)) && iszero(re)) ||
                   (!iszero(real(v)) && iszero(im))
                    _ch_flag!(status, 8, i, component)
                end
                out[i] = complex(re, im)
            end
        end
    end
    return nothing
end

function _cex_velocity!(status, out, v, x, E, dx, n, shape, kick, count)
    p = _ch_index()
    if p <= count
        field = _cx_force_at(status, E, x, dx, n, shape, p)
        @inbounds for d = 1:3
            a = v[d][p]
            dv = CUDA.mul_rn(kick, field[d])
            b = CUDA.add_rn(a, dv)
            if !_ch_supported(dv) ||
               _CH._deposition_product_lost(kick, field[d], dv) ||
               !_cht_add_ok(a, dv, b)
                _ch_flag!(status, 4, p, d)
            end
            out[d][p] = iszero(dv) ? a : b
        end
    end
    return nothing
end

function _cex_drift!(status, out, x, v, offsets, L, h, count)
    p = _ch_index()
    if p <= count
        @inbounds for d in eachindex(x)
            if offsets === nothing
                move = CUDA.mul_rn(v[d][p], h)
                point = CUDA.add_rn(x[d][p], move)
                if !_ch_supported(move) ||
                   _CH._deposition_product_lost(v[d][p], h, move) ||
                   !_cht_add_ok(x[d][p], move, point)
                    _ch_flag!(status, 4, p, 3 + d)
                    return nothing
                end
                z = _CH._periodic_coordinate(point, zero(h), L[d], L[d])
            else
                z, tail = _cx_compensated_drift(x[d][p], offsets.accepted[d][p], v[d][p], h, L[d])
                _cx_offset_valid(z, tail, L[d], true) || _ch_flag!(status, 4, p, 3 + d)
                offsets.proposed[d][p] = tail
            end
            _ch_supported(z) && 0 <= z < L[d] || _ch_flag!(status, 4, p, 3 + d)
            out[d][p] = z
        end
    end
    return nothing
end

function _cex_field_values!(status, rho, E, D, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            _ch_supported(rho[i]) || _ch_flag!(status, 8, i, 0)
            for d = 1:3
                v = E[d][i]
                _ch_supported(v) && (d <= D || iszero(v)) || _ch_flag!(status, 8, i, d)
            end
        end
    end
    return nothing
end
