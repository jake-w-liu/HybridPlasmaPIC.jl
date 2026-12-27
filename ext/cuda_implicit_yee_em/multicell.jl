# A monotone lifted PCS orbit is two cut cells and zero or more whole
# cells. Keep only the cuts and an integer interval. The memory per
# particle is independent of the maximum number of crossings.
const _CIYCut = @NamedTuple{nodes::NTuple{4,Float64}, faces::NTuple{3,Float64}}
const _CIYLongData = @NamedTuple{
    cell::Int,
    shift::Int,
    span::Int,
    left::_CIYCut,
    right::_CIYCut,
    inverse::Float64,
    load::NTuple{3,Float64},
    path::Float64,
}
const _CIYLongBuffer = CUDA.CuArray{_CIYLongData,1,CUDA.DeviceMemory}

@inline function _ciy_cut(a, b, weight)
    n, f, ok = _dyee_pcs_path_means(a, b, _cye_sum, _cye_product)
    s = map(x -> _cye_product(x, weight), n)
    t = map(x -> _cye_product(x, weight), f)
    return (nodes = map(first, s), faces = map(first, t)), ok && all(last, s) && all(last, t)
end

@inline function _ciy_long_path(crossed, a, b)
    # Integrate in increasing order, reserving the sign for the
    # longitudinal impulse and the signed work distance.
    lo, hi = crossed < 0 ? (b, a) : (a, b)
    if iszero(crossed)
        left, valid = _ciy_cut(lo, hi, 1.0)
        right = (nodes = (0.0, 0.0, 0.0, 0.0), faces = (0.0, 0.0, 0.0))
        sweep, swept = _cye_sum(b, -a)
        return left, right, 0.0, sweep, valid && swept
    end
    edge = CUDA.sub_rn(1.0, lo)
    travel = CUDA.add_rn(CUDA.add_rn(edge, hi), Float64(abs(crossed) - 1))
    inverse = CUDA.div_rn(1.0, travel)
    l, r = CUDA.div_rn(edge, travel), CUDA.div_rn(hi, travel)
    left, lok = _ciy_cut(lo, 1.0, l)
    right, rok = _ciy_cut(0.0, hi, r)
    valid =
        lok &&
        rok &&
        _ch_supported(travel) &&
        travel > 0 &&
        _ch_supported(l) &&
        _ch_supported(r) &&
        (_ch_zero(edge) || !_ch_zero(l)) &&
        (_ch_zero(hi) || !_ch_zero(r)) &&
        _ch_supported(inverse) &&
        inverse > 0
    return left, right, inverse, crossed < 0 ? -travel : travel, valid
end

# Reduce the flight before adding the starting coordinate. Use the
# nearest turn so that both signs of a small remainder retain precision.
# The fused subtraction also resolves flights just beyond the last turn
# even when division rounded the quotient to the integer limit.
@inline function _ciy_wrap_flight(x, distance, L, limit, n)
    magnitude = abs(distance)
    if magnitude < L
        endpoint = CUDA.add_rn(x, distance)
        wrapped, winding = _cye_wrap(endpoint, L)
        return wrapped, winding, _ch_supported(endpoint)
    elseif magnitude == L
        return x, distance > 0 ? 1 : -1, true
    end
    limit > n || return 0.0, 0, false
    budget = limit ÷ n
    quotient = CUDA.div_rn(magnitude, L)
    quotient <= budget || return 0.0, 0, false
    turns = round(Int, quotient)
    tail = fma(-Float64(turns), L, magnitude)
    _ch_supported(tail) && (turns < budget || tail <= 0) || return 0.0, 0, false
    signed = distance < 0 ? -turns : turns
    iszero(tail) && return x, signed, true
    endpoint = CUDA.add_rn(x, distance < 0 ? -tail : tail)
    wrapped, winding = _cye_wrap(endpoint, L)
    return wrapped, signed + winding, _ch_supported(endpoint)
end

function _ciy_long_orbits!(status, data, x1, x0, v0, v1, weights, q, h, L, dx, n, rel, limit, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            v, kinematics = _ciy_kinematics(v0, v1, p, rel)
            distance, drifted = _cye_product(h, v[1])
            wrapped, winding, within = _ciy_wrap_flight(x0[p], distance, L, limit, n)
            if !(
                kinematics &&
                drifted &&
                all(_ch_supported, v) &&
                within &&
                _ch_supported(wrapped) &&
                0 <= wrapped < L
            )
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            c0, a, first_ok = _cye_location(_CH.PCS(), x0[p], L, dx, n)
            c1, b, last_ok = _cye_location(_CH.PCS(), wrapped, L, dx, n)
            crossed = c1 + winding * n - c0
            directed =
                crossed == 0 ? _cye_crossing(_CH.PCS(), 0, a, b, distance) :
                crossed > 0 ? distance > 0 : distance < 0
            if !(first_ok && last_ok && directed && abs(crossed) <= limit)
                _ch_flag!(status, 4, p, 1)
                return nothing
            end
            left, right, inverse, sweep, valid = _ciy_long_path(crossed, a, b)
            charge, density, loaded = _cye_charge_density(q, weights[p], dx)
            sy, y_ok = _cye_product(h, v[2])
            sz, z_ok = _cye_product(h, v[3])
            ix, ix_ok = _cye_product(charge, sweep)
            iy, iy_ok = _cye_product(density, sy)
            iz, iz_ok = _cye_product(density, sz)
            path, path_ok = _cye_product(dx, sweep)
            if !(valid && loaded && y_ok && z_ok && ix_ok && iy_ok && iz_ok && path_ok)
                _ch_flag!(status, 5, p, 2)
                return nothing
            end
            x1[p] = wrapped
            data[p] = (;
                cell = c0,
                shift = min(crossed, 0),
                span = abs(crossed),
                left,
                right,
                inverse,
                load = (ix, iy, iz),
                path,
            )
        end
    end
    return nothing
end

# The integral over a complete chart is (1,11,11,1)/24 at the
# nodes and (1,4,1)/6 on the faces. A fixed offset sees at most
# four charts, even on an orbit which winds through the entire mesh.
@inline function _ciy_long_weights(a, offset, shift = a.shift, span = a.span)
    j = offset - shift + 2
    k = j - span
    @inbounds begin
        s = 1 <= j <= 4 ? a.left.nodes[j] : 0.0
        f = 1 <= j <= 3 ? a.left.faces[j] : 0.0
        s += 1 <= k <= 4 ? a.right.nodes[k] : 0.0
        f += 1 <= k <= 3 ? a.right.faces[k] : 0.0
    end
    if span > 1
        # For component t of the PCS stencil the chart is j-t.
        # Include only the interior 0 < j-t < span.
        first, second = k < 1 < j, k < 2 < j
        third, fourth = k < 3 < j, k < 4 < j
        m = first + 11second + 11third + fourth
        w = first + 4second + third
        s = fma(Float64(m) / 24, a.inverse, s)
        f = fma(Float64(w) / 6, a.inverse, f)
    end
    return s, f
end

# Each group of n consecutive whole charts contributes exactly one
# node and one face integral at every periodic index. Strip these groups
# without disturbing either end cut. The remainder has support no wider
# than n + 4, so at most two of its terms can hit any one grid location.
@inline function _ciy_fold_weights(a, j, n)
    turns = (a.span - 1) ÷ n
    span = a.span - turns * n
    shift = a.shift < 0 ? -span : 0
    first = shift - 1
    last = shift + span + 2
    k = first + _cie_cell(j - first, n) - 1
    uniform = CUDA.mul_rn(Float64(turns), a.inverse)
    s = f = uniform
    if k <= last
        t, u = _ciy_long_weights(a, k, shift, span)
        s += t
        f += u
        if k + n <= last
            t, u = _ciy_long_weights(a, k + n, shift, span)
            s += t
            f += u
        end
    end
    return s, f
end

function _ciy_long_impulse!(status, I, data, keys, offsets, limit, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            ix, iy, iz = I[1][i], I[2][i], I[3][i]
            radius = min(limit, n)
            for j = (-radius-1):(radius+2)
                bin = _cie_cell(i - 1 - j, n)
                for row = offsets[bin]:(offsets[bin+1]-1)
                    a = data[_cie_row(keys[row])]
                    if a.span > n
                        0 <= j < n || continue
                        s, f = _ciy_fold_weights(a, j, n)
                    else
                        a.shift - 1 <= j <= a.shift + a.span + 2 || continue
                        s, f = _ciy_long_weights(a, j)
                    end
                    ix, ox = _ciy_add_product(ix, a.load[1], f)
                    iy, oy = _ciy_add_product(iy, a.load[2], s)
                    iz, oz = _ciy_add_product(iz, a.load[3], s)
                    if !(ox && oy && oz)
                        _ch_flag!(status, 5, i, 3)
                        return nothing
                    end
                end
            end
            I[1][i], I[2][i], I[3][i] = ix, iy, iz
        end
    end
    return nothing
end

@inline function _ciy_gather(E, B, a::_CIYLongData, n)
    ex = ey = ez = by = bz = 0.0
    valid = true
    @inbounds begin
        bx = B[1][_cie_cell(a.cell, n)]
        offsets = a.span > n ? (0:n-1) : ((a.shift-1):(a.shift+a.span+2))
        for j in offsets
            i = _cie_cell(a.cell + j, n)
            s, f = a.span > n ? _ciy_fold_weights(a, j, n) : _ciy_long_weights(a, j)
            ex, ok1 = _ciy_add_product(ex, E[1][i], f)
            ey, ok2 = _ciy_add_product(ey, E[2][i], s)
            ez, ok3 = _ciy_add_product(ez, E[3][i], s)
            by, ok4 = _ciy_add_product(by, B[2][i], f)
            bz, ok5 = _ciy_add_product(bz, B[3][i], f)
            valid &= ok1 && ok2 && ok3 && ok4 && ok5
        end
    end
    return (ex, ey, ez), (bx, by, bz), valid
end
