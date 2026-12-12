@inline _cst_interval(x) = (x, x)
@inline _cst_iadd(a, b) = (CUDA.add_rm(a[1], b[1]), CUDA.add_rp(a[2], b[2]))
@inline _cst_isub(a, b) = (CUDA.sub_rm(a[1], b[2]), CUDA.sub_rp(a[2], b[1]))
@inline function _cst_imul(a, b)
    return (
        min(
            CUDA.mul_rm(a[1], b[1]),
            CUDA.mul_rm(a[1], b[2]),
            CUDA.mul_rm(a[2], b[1]),
            CUDA.mul_rm(a[2], b[2]),
        ),
        max(
            CUDA.mul_rp(a[1], b[1]),
            CUDA.mul_rp(a[1], b[2]),
            CUDA.mul_rp(a[2], b[1]),
            CUDA.mul_rp(a[2], b[2]),
        ),
    )
end
@inline function _cst_idiv_positive(a, b)
    return _cst_imul(a, (CUDA.div_rm(1.0, b[2]), CUDA.div_rp(1.0, b[1])))
end
@inline function _cst_isquare(a)
    low = a[1] <= 0 <= a[2] ? 0.0 : min(CUDA.mul_rm(a[1], a[1]), CUDA.mul_rm(a[2], a[2]))
    high = max(CUDA.mul_rp(a[1], a[1]), CUDA.mul_rp(a[2], a[2]))
    return (low, high)
end
@inline _cst_valid_interval(a) = isfinite(a[1]) && isfinite(a[2]) && a[1] <= a[2]

@inline function _cst_iorient(a, b, x, z)
    dx = _cst_isub(_cst_interval(b[1]), _cst_interval(a[1]))
    dz = _cst_isub(_cst_interval(b[2]), _cst_interval(a[2]))
    return _cst_isub(
        _cst_imul(dx, _cst_isub(z, _cst_interval(a[2]))),
        _cst_imul(dz, _cst_isub(x, _cst_interval(a[1]))),
    )
end

@inline function _cst_determinants(a, b, point)
    (point == a || point == b) && return (0.0, 0.0), 0.0
    interval = _cst_iorient(a, b, _cst_interval(point[1]), _cst_interval(point[2]))
    dx, dz = CUDA.sub_rn(b[1], a[1]), CUDA.sub_rn(b[2], a[2])
    x, z = CUDA.sub_rn(point[1], a[1]), CUDA.sub_rn(point[2], a[2])
    value = CUDA.sub_rn(CUDA.mul_rn(dx, z), CUDA.mul_rn(dz, x))
    return interval, value
end

@inline function _cst_triangle(point, points, triangle)
    a, b, c =
        @inbounds (points[triangle.nodes[1]], points[triangle.nodes[2]], points[triangle.nodes[3]])
    ia, da = _cst_determinants(b, c, point)
    ib, db = _cst_determinants(c, a, point)
    ic, dc = _cst_determinants(a, b, point)
    zero_shape = (0.0, 0.0, 0.0)
    if ia[2] < 0 || ib[2] < 0 || ic[2] < 0
        return 0, zero_shape
    end
    if !(_cst_valid_interval(ia) && _cst_valid_interval(ib) && _cst_valid_interval(ic)) ||
       min(ia[1], ib[1], ic[1]) < 0
        return -1, zero_shape
    end
    sum_d = CUDA.add_rn(CUDA.add_rn(da, db), dc)
    w = (CUDA.div_rn(da, sum_d), CUDA.div_rn(db, sum_d), CUDA.div_rn(dc, sum_d))
    if !(
        _ch_supported(sum_d) &&
        sum_d > 0 &&
        _ch_supported(w[1]) &&
        _ch_supported(w[2]) &&
        _ch_supported(w[3]) &&
        min(w[1], w[2], w[3]) >= 0 &&
        max(w[1], w[2], w[3]) <= 1 &&
        (ia[2] == 0 || w[1] > 0) &&
        (ib[2] == 0 || w[2] > 0) &&
        (ic[2] == 0 || w[3] > 0)
    )
        return -1, zero_shape
    end
    return min(ia[1], ib[1], ic[1]) > 0 ? 2 : 1, w
end

@inline function _cst_locate(point, points, triangles, boxes, order)
    i, owner, ambiguous = 1, typemax(Int), typemax(Int)
    weights = (0.0, 0.0, 0.0)
    while i <= length(boxes)
        @inbounds tile = boxes[i]
        a, b, c, d = tile.bounds
        if !(a <= point[1] <= b && c <= point[2] <= d)
            i = Int(tile.escape)
        elseif iszero(tile.start)
            i += 1
        else
            @inbounds for j = Int(tile.start):Int(tile.stop)
                k = Int(order[j])
                flag, w = _cst_triangle(point, points, triangles[k])
                flag == 2 && return k, w, true
                if flag == 1 && k < owner
                    owner, weights = k, w
                elseif flag < 0
                    ambiguous = min(ambiguous, k)
                end
            end
            i = Int(tile.escape)
        end
    end
    return owner < ambiguous ? (owner, weights, false) : (0, weights, false)
end

function _cst_wall_point(points, free, x, z)
    n = length(points) - free
    @inbounds for j = 1:n
        a, b = points[free+j], points[free+(j == n ? 1 : j + 1)]
        orientation = _cst_iorient(a, b, _cst_interval(x), _cst_interval(z))
        _cst_valid_interval(orientation) && orientation[1] > 0 || return false
    end
    return true
end

function _cst_locate_particles!(
    status,
    owners,
    shape,
    keys,
    positions,
    points,
    triangles,
    boxes,
    order,
    free,
    count,
)
    i = _ch_index()
    if i <= count
        @inbounds x, z, turn = positions[1][i], positions[2][i], positions[3][i]
        if !(_ch_supported(x) && _ch_supported(z) && _ch_supported(turn) && 0 <= turn < 1)
            _ch_flag!(status, 4, i, 1)
            return nothing
        end
        owner, w, interior = _cst_locate((x, z), points, triangles, boxes, order)
        if iszero(owner) || !(interior || _cst_wall_point(points, free, x, z))
            _ch_flag!(status, 4, i, 2)
            return nothing
        end
        @inbounds begin
            owners[i] = owner
            shape[1][i], shape[2][i], shape[3][i] = w
            keys[i] = (UInt64(owner) << 32) | UInt64(i)
        end
    end
    return nothing
end

@inline function _cst_key_begin(keys, value)
    lo, hi = 1, length(keys) + 1
    while lo < hi
        mid = (lo + hi) >>> 1
        if @inbounds(keys[mid]) < value
            lo = mid + 1
        else
            hi = mid
        end
    end
    return lo
end

@inline _cst_add_valid(a, b, c) = _ch_supported(c) && (!iszero(c) || a == -b)

function _cst_cell_load!(status, load, keys, shape, weight, q, count)
    e = _ch_index()
    if e <= count
        lo = _cst_key_begin(keys, UInt64(e) << 32)
        hi = _cst_key_begin(keys, UInt64(e + 1) << 32)
        @inbounds begin
            a, b, c = load[1][e], load[2][e], load[3][e]
            for index = lo:(hi-1)
                i = Int(keys[index] % UInt32)
                marker, ok = _cye_product(q, weight[i])
                x, ok_x = _cye_product(marker, shape[1][i])
                y, ok_y = _cye_product(marker, shape[2][i])
                z, ok_z = _cye_product(marker, shape[3][i])
                aa, bb, cc = CUDA.add_rn(a, x), CUDA.add_rn(b, y), CUDA.add_rn(c, z)
                if !(
                    ok &&
                    ok_x &&
                    ok_y &&
                    ok_z &&
                    _cst_add_valid(a, x, aa) &&
                    _cst_add_valid(b, y, bb) &&
                    _cst_add_valid(c, z, cc)
                )
                    _ch_flag!(status, 5, i, 1)
                    return nothing
                end
                a, b, c = aa, bb, cc
            end
            load[1][e], load[2][e], load[3][e] = a, b, c
        end
    end
    return nothing
end

function _cst_node_load!(status, charge, load, offsets, adjacency, count)
    i = _ch_index()
    if i <= count
        accumulated = 0.0
        @inbounds for p = Int(offsets[i]):(Int(offsets[i+1])-1)
            edge = Int(adjacency[p]) - 1
            local_charge = load[mod(edge, 3)+1][edge÷3+1]
            next = CUDA.add_rn(accumulated, local_charge)
            _cst_add_valid(accumulated, local_charge, next) || _ch_flag!(status, 5, i, 2)
            accumulated = next
        end
        @inbounds charge[i] = accumulated
    end
    return nothing
end

function _cst_poisson!(status, potential, charge, inverse, free, count)
    i = _ch_index()
    if i <= count
        value = 0.0
        if i <= free
            @inbounds for j = 1:free
                term, valid = _cye_product(inverse[i, j], charge[j])
                next = CUDA.add_rn(value, term)
                valid && _cst_add_valid(value, term, next) || _ch_flag!(status, 8, i, 1)
                value = next
            end
        end
        @inbounds potential[i] = value
    end
    return nothing
end

function _cst_free_load!(status, magnitude, charge, count)
    i = _ch_index()
    if i <= count
        @inbounds magnitude[i] = abs(charge[i])
    end
    return nothing
end

function _cst_poisson_residual!(status, residual, potential, charge, low, high, tolerance, count)
    i = _ch_index()
    if i <= count
        action = (0.0, 0.0)
        @inbounds for j = 1:count
            p = potential[j]
            a, b = p >= 0 ? (low[i, j], high[i, j]) : (high[i, j], low[i, j])
            action = _cst_iadd(action, (CUDA.mul_rm(a, p), CUDA.mul_rp(b, p)))
        end
        r = @inbounds _cst_isub(action, _cst_interval(charge[i]))
        bound = max(abs(r[1]), abs(r[2]))
        _cst_valid_interval(r) && bound <= tolerance || _ch_flag!(status, 8, i, 2)
        @inbounds residual[i] = bound
    end
    return nothing
end

@inline function _cst_gradient(potential, triangle)
    a, b, c = triangle.nodes
    u, v =
        @inbounds (CUDA.sub_rn(potential[b], potential[a]), CUDA.sub_rn(potential[c], potential[a]))
    return ntuple(2) do d
        x, ok_x = _cye_product(u, triangle.g2[d])
        y, ok_y = _cye_product(v, triangle.g3[d])
        value = CUDA.add_rn(x, y)
        (value, _ch_supported(u) && _ch_supported(v) && ok_x && ok_y && _cst_add_valid(x, y, value))
    end
end

function _cst_axis_gradient!(status, gradient, potential, axis, count)
    if _ch_index() == 1
        radial = axial = 0.0
        @inbounds for (node, r, z) in axis
            relative = CUDA.sub_rn(potential[node], potential[1])
            u, oku = _cye_product(relative, r)
            v, okv = _cye_product(relative, z)
            next_r, next_z = CUDA.add_rn(radial, u), CUDA.add_rn(axial, v)
            _ch_supported(relative) &&
                oku &&
                okv &&
                _cst_add_valid(radial, u, next_r) &&
                _cst_add_valid(axial, v, next_z) || _ch_flag!(status, 8, 1, 3)
            radial, axial = next_r, next_z
        end
        @inbounds gradient[1], gradient[2] = radial, axial
    end
    return nothing
end

@inline function _cst_kick(positions, potential, owner, triangles, axis, v, hq, i)
    @inbounds r, z = positions[1][i], positions[2][i]
    gradient = if iszero(r) && iszero(z)
        @inbounds ((axis[1], true), (axis[2], true))
    else
        @inbounds _cst_gradient(potential, triangles[owner[i]])
    end
    u, valid_r = _cye_product(-hq, gradient[1][1])
    w, valid_z = _cye_product(-hq, gradient[2][1])
    radial, axial = CUDA.add_rn(v[1], u), CUDA.add_rn(v[2], w)
    valid =
        valid_r &&
        valid_z &&
        gradient[1][2] &&
        gradient[2][2] &&
        _cst_add_valid(v[1], u, radial) &&
        _cst_add_valid(v[2], w, axial)
    return radial, axial, valid
end

@inline function _cst_flight_contained(points, free, axis, x, z, vr, vz, ell, h)
    xi, zi = _cst_interval(x), _cst_interval(z)
    origin = _cst_iadd(_cst_interval(axis), xi)
    origin[1] > 0 || return false
    tangent = _cst_iadd(xi, _cst_imul(_cst_interval(h), _cst_interval(vr)))
    close_z = _cst_iadd(zi, _cst_imul(_cst_interval(h), _cst_interval(vz)))
    X = _cst_iadd(_cst_interval(axis), tangent)
    X[1] > 0 || return false
    Y = _cst_imul(_cst_interval(h), _cst_idiv_positive(_cst_interval(ell), origin))
    radius2 = _cst_iadd(_cst_isquare(X), _cst_isquare(Y))
    _cst_valid_interval(radius2) || return false
    n = length(points) - free
    @inbounds for j = 1:n
        a = points[free+j]
        b = points[free+(j == n ? 1 : j + 1)]
        start = _cst_iorient(a, b, xi, zi)
        _cst_valid_interval(start) && start[1] > 0 || return false
        if b[2] <= a[2]
            # The affine tangent is a lower radial bound for the
            # whole flight. An inner facet is monotone in that bound.
            close = _cst_iorient(a, b, tangent, close_z)
            _cst_valid_interval(close) && close[1] > 0 || return false
        else
            # On outer facets the wall expression is convex in time.
            # Certify its true closing radius using squared bounds.
            nr = _cst_isub(_cst_interval(b[2]), _cst_interval(a[2]))
            dr = _cst_isub(_cst_interval(b[1]), _cst_interval(a[1]))
            rhs = _cst_iadd(
                _cst_imul(nr, _cst_iadd(_cst_interval(axis), _cst_interval(a[1]))),
                _cst_imul(dr, _cst_isub(close_z, _cst_interval(a[2]))),
            )
            bound = _cst_imul(_cst_isquare(nr), radius2)
            _cst_valid_interval(rhs) &&
                rhs[1] > 0 &&
                _cst_valid_interval(bound) &&
                CUDA.mul_rm(rhs[1], rhs[1]) > bound[2] || return false
        end
    end
    return true
end

@inline function _cst_ballistic(x, z, turn, vr, vz, ell, axis, h)
    R = CUDA.add_rn(axis, x)
    azimuthal = CUDA.div_rn(ell, R)
    dr, ok_r = _cye_product(h, vr)
    dy, ok_y = _cye_product(h, azimuthal)
    dz, ok_z = _cye_product(h, vz)
    tangent, znew = CUDA.add_rn(x, dr), CUDA.add_rn(z, dz)
    X = CUDA.add_rn(axis, tangent)
    valid =
        _ch_supported(R) &&
        R > 0 &&
        _ch_supported(X) &&
        X > 0 &&
        _ch_supported(azimuthal) &&
        (_ch_zero(ell) || !_ch_zero(azimuthal)) &&
        ok_r &&
        ok_y &&
        ok_z &&
        _cst_add_valid(x, dr, tangent) &&
        _cst_add_valid(z, dz, znew)
    valid || return (x, z, turn), vr, false
    iszero(dy) && return (tangent, znew, turn), vr, true

    xx, ok_xx = _cye_product(X, X)
    yy, ok_yy = _cye_product(dy, dy)
    major = sqrt(CUDA.add_rn(xx, yy))
    # Recover the minor offset without subtracting two nearly equal
    # major radii. It is (|X,Y|^2-R0^2)/(|X,Y|+R0).
    d, ok_d = _cye_product(tangent, CUDA.add_rn(CUDA.mul_rn(2.0, axis), tangent))
    numerator = CUDA.add_rn(d, yy)
    radius_sum = CUDA.add_rn(major, axis)
    xnew = CUDA.div_rn(numerator, radius_sum)
    u, ok_u = _cye_product(X, vr)
    w, ok_w = _cye_product(dy, azimuthal)
    radial_numerator = CUDA.add_rn(u, w)
    radial = CUDA.div_rn(radial_numerator, major)
    turn_delta = CUDA.div_rn(atan(dy, X), 0x1.921fb54442d18p+2)
    raw_turn = CUDA.add_rn(turn, turn_delta)
    wrapped = CUDA.sub_rn(raw_turn, floor(raw_turn))
    isone(wrapped) && (wrapped = 0.0)
    valid =
        ok_xx &&
        ok_yy &&
        ok_d &&
        ok_u &&
        ok_w &&
        _ch_supported(major) &&
        major > 0 &&
        _ch_supported(radius_sum) &&
        _cst_add_valid(d, yy, numerator) &&
        _cst_add_valid(u, w, radial_numerator) &&
        _ch_supported(xnew) &&
        (iszero(numerator) || !iszero(xnew)) &&
        _ch_supported(radial) &&
        (iszero(radial_numerator) || !iszero(radial)) &&
        _ch_supported(turn_delta) &&
        !iszero(turn_delta) &&
        _ch_supported(wrapped) &&
        0 <= wrapped < 1
    return (xnew, znew, wrapped), radial, valid
end

function _cst_open_drift!(
    status,
    next_positions,
    kicked,
    drifted,
    positions,
    velocities,
    ell,
    owner,
    potential,
    axis_gradient,
    points,
    triangles,
    free,
    axis,
    h,
    half_kick,
    count,
)
    i = _ch_index()
    if i <= count
        @inbounds v = (velocities[1][i], velocities[2][i])
        vr, vz, ok =
            _cst_kick(positions, potential, owner, triangles, axis_gradient, v, half_kick, i)
        @inbounds x, z, turn = positions[1][i], positions[2][i], positions[3][i]
        @inbounds momentum = ell[i]
        if !(ok && _cst_flight_contained(points, free, axis, x, z, vr, vz, momentum, h))
            _ch_flag!(status, 4, i, 3)
            return nothing
        end
        end_point, radial, valid = _cst_ballistic(x, z, turn, vr, vz, momentum, axis, h)
        if !valid
            _ch_flag!(status, 4, i, 4)
            return nothing
        end
        @inbounds begin
            next_positions[1][i], next_positions[2][i], next_positions[3][i] = end_point
            kicked[1][i], kicked[2][i] = vr, vz
            drifted[1][i], drifted[2][i] = radial, vz
        end
    end
    return nothing
end

function _cst_close!(
    status,
    velocity,
    drifted,
    positions,
    owner,
    potential,
    triangles,
    axis,
    hq,
    count,
)
    i = _ch_index()
    if i <= count
        @inbounds v = (drifted[1][i], drifted[2][i])
        u, w, ok = _cst_kick(positions, potential, owner, triangles, axis, v, hq, i)
        ok || _ch_flag!(status, 4, i, 5)
        @inbounds velocity[1][i], velocity[2][i] = u, w
    end
    return nothing
end
