@inline _mes_bits(x::Float32) = reinterpret(UInt32, x) & 0x7fffffff
@inline _mes_zero(x::Float32) = _mes_bits(x) == 0
@inline _mes_supported(x::Float32) = _mes_zero(x) || 0x00800000 <= _mes_bits(x) < 0x7f800000

@inline _mes_index() = Int(Metal.thread_position_in_grid().x)
@inline _mes_failed(flag) = !iszero(Metal.atomic_load_explicit(pointer(flag, 1)))
@inline _mes_mark!(flag) = (Metal.atomic_fetch_or_explicit(pointer(flag, 1), UInt32(1)); nothing)
@inline _mes_next(i, n) = i == n ? 1 : i + 1
@inline _mes_previous(i, n) = i == 1 ? n : i - 1

@inline function _mes_add(a, b)
    value = a + b
    return value, _mes_supported(value) && (!_mes_zero(value) || a == -b)
end

@inline function _mes_mul(a, b)
    value = a * b
    return value, _mes_supported(value) && (!_mes_zero(value) || _mes_zero(a) || _mes_zero(b))
end

@inline function _mes_div(a, b)
    value = a / b
    return value, _mes_supported(value) && (!_mes_zero(value) || _mes_zero(a))
end

@inline function _mes_location(x, dx, n)
    coordinate, resolved = _mes_div(x, dx)
    if !resolved || !(0 <= coordinate < Float32(n + 1))
        return 0, 0.0f0, false
    end
    base = _floor_int32(coordinate)
    fraction, ok = _mes_add(coordinate, -Float32(base))
    return Int(base), fraction, ok && 0 <= fraction < 1
end

@inline function _mes_tsc_location(x, dx, n)
    base, fraction, valid = _mes_location(x, dx, n)
    valid || return (0, 0.0f0, false)
    # A half-node tie selects the next chart. Its only active face weight
    # is identical to the preceding chart's limiting weight.
    if fraction >= 0.5f0
        delta, resolved = _mes_add(fraction, -1.0f0)
        return (base + 1, delta, resolved)
    end
    return (base, fraction, true)
end

struct _MetalESTSCOps{F} <: HybridPlasmaPIC._ScalarOps
    flag::F
end

@inline function _mes_tsc_checked(ops::_MetalESTSCOps, result)
    value, valid = result
    valid || _mes_mark!(ops.flag)
    return value
end

@inline HybridPlasmaPIC._scalar_mul(ops::_MetalESTSCOps, a, b) =
    _mes_tsc_checked(ops, _mes_mul(a, b))
@inline HybridPlasmaPIC._scalar_add(ops::_MetalESTSCOps, a, b) =
    _mes_tsc_checked(ops, _mes_add(a, b))
@inline HybridPlasmaPIC._scalar_sub(ops::_MetalESTSCOps, a, b) =
    _mes_tsc_checked(ops, _mes_add(a, -Float32(b)))

@inline _mes_tsc_nodal_weights(flag, delta) =
    HybridPlasmaPIC._tsc_weights(delta, 0, _MetalESTSCOps(flag))

@inline function _mes_scatter!(flag, out, i, value)
    if !_mes_zero(value)
        previous = Metal.atomic_fetch_add_explicit(pointer(out, i), value)
        _, resolved = _mes_add(previous, value)
        _mes_supported(previous) && resolved || _mes_mark!(flag)
    end
    return nothing
end

function _mes_validate_particles!(flag, count, x, v, weight, L)
    i = _mes_index()
    if i <= count
        @inbounds begin
            valid =
                _mes_supported(x[i]) && 0 <= x[i] < L && _mes_supported(weight[i]) && weight[i] >= 0
            for c = 1:3
                valid &= _mes_supported(v[c][i])
            end
            valid || _mes_mark!(flag)
        end
    end
    return nothing
end

function _mes_validate_fields!(flag, count, arrays)
    i = _mes_index()
    if i <= count
        @inbounds for a in arrays
            _mes_supported(a[i]) || _mes_mark!(flag)
        end
    end
    return nothing
end

function _mes_check_field_phase!(flag, count, stored, replayed)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds equal = reinterpret(UInt32, stored[i]) == reinterpret(UInt32, replayed[i])
        equal || _mes_mark!(flag)
    end
    return nothing
end

function _mes_charge!(flag, count, rho, x, weight, q, dx, n, shape = HybridPlasmaPIC.CIC())
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds _mes_charge_shape!(shape, flag, rho, x[p], weight[p], q, dx, n)
    end
    return nothing
end

function _mes_tsc_charge!(flag, count, rho, x, weight, q, dx, n)
    return _mes_charge!(flag, count, rho, x, weight, q, dx, n, HybridPlasmaPIC.TSC())
end

@inline function _mes_charge_shape!(::HybridPlasmaPIC.CIC, flag, rho, x, weight, q, dx, n)
    base, fraction, located = _mes_location(x, dx, n)
    amplitude, charged = _mes_mul(q, weight)
    density, divided = _mes_div(amplitude, dx)
    left, okleft = _mes_mul(density, 1.0f0 - fraction)
    right, okright = _mes_mul(density, fraction)
    if !(located && charged && divided && okleft && okright)
        _mes_mark!(flag)
        return nothing
    end
    i = HybridPlasmaPIC._wrapped_cell(base, n)
    _mes_scatter!(flag, rho, i, left)
    _mes_scatter!(flag, rho, _mes_next(i, n), right)
    return nothing
end

@inline function _mes_charge_shape!(::HybridPlasmaPIC.TSC, flag, rho, x, weight, q, dx, n)
    center, delta, located = _mes_tsc_location(x, dx, n)
    amplitude, charged = _mes_mul(q, weight)
    density, divided = _mes_div(amplitude, dx)
    if !(located && charged && divided)
        _mes_mark!(flag)
        return nothing
    end
    _mes_zero(amplitude) && return nothing
    weights = _mes_tsc_nodal_weights(flag, delta)
    _mes_failed(flag) && return nothing
    for o in eachindex(weights)
        value, valid = _mes_mul(density, weights[o])
        if !valid
            _mes_mark!(flag)
            return nothing
        end
        _mes_scatter!(flag, rho, HybridPlasmaPIC._wrapped_cell(center + o - 2, n), value)
    end
    return nothing
end

@inline function _mes_face_field(::HybridPlasmaPIC.CIC, E, x, dx, n)
    base, _, located = _mes_location(x, dx, n)
    located || return (0.0f0, false)
    @inbounds field = E[HybridPlasmaPIC._wrapped_cell(base, n)]
    return (field, true)
end

@inline function _mes_tsc_face_weights(delta)
    left, okleft = _mes_add(0.5f0, -delta)
    right, okright = _mes_add(0.5f0, delta)
    return (left, right, okleft && okright)
end

@inline function _mes_tsc_face_value(E, i, j, left, right)
    @inbounds a, b = E[i], E[j]
    va, oka = _mes_mul(left, a)
    vb, okb = _mes_mul(right, b)
    value, added = _mes_add(va, vb)
    return (value, oka && okb && added)
end

@inline function _mes_face_field(::HybridPlasmaPIC.TSC, E, x, dx, n)
    center, delta, located = _mes_tsc_location(x, dx, n)
    located || return (0.0f0, false)
    left, right, supported = _mes_tsc_face_weights(delta)
    i = HybridPlasmaPIC._wrapped_cell(center - 1, n)
    j = HybridPlasmaPIC._wrapped_cell(center, n)
    value, gathered = _mes_tsc_face_value(E, i, j, left, right)
    return (value, supported && gathered)
end

@inline function _mes_kick(v, E, x, coefficient, dx, n, shape)
    _mes_zero(coefficient) && return (v, true)
    field, located = _mes_face_field(shape, E, x, dx, n)
    located || return (0.0f0, false)
    _mes_zero(field) && return (v, true)
    delta, resolved = _mes_mul(coefficient, field)
    value, added = _mes_add(v, delta)
    return value, resolved && added
end

@inline function _mes_wrap(endpoint, L)
    if endpoint < 0
        wrapped, resolved = _mes_add(L, endpoint)
        return wrapped >= L ? (0.0f0, 0, resolved) : (wrapped, -1, resolved)
    elseif endpoint >= L
        wrapped, resolved = _mes_add(endpoint, -L)
        return wrapped, 1, resolved
    end
    return endpoint, 0, true
end

@inline function _mes_current_piece!(flag, I, cell, old, new, amplitude, n)
    swept, resolved = _mes_add(new, -old)
    value, multiplied = _mes_mul(amplitude, swept)
    if resolved && multiplied
        _mes_scatter!(flag, I, HybridPlasmaPIC._wrapped_cell(cell, n), value)
    else
        _mes_mark!(flag)
    end
    return nothing
end

@inline function _mes_current_path!(
    ::HybridPlasmaPIC.CIC,
    flag,
    I,
    old,
    wrapped,
    winding,
    displacement,
    amplitude,
    dx,
    n,
)
    left, f0, ok0 = _mes_location(old, dx, n)
    right, f1, ok1 = _mes_location(wrapped, dx, n)
    right += winding * n
    crossing = right - left
    if !(ok0 && ok1 && -1 <= crossing <= 1)
        _mes_mark!(flag)
    elseif crossing == 0
        _mes_current_piece!(flag, I, left, f0, f1, amplitude, n)
    else
        edge0, edge1 = crossing > 0 ? (1.0f0, 0.0f0) : (0.0f0, 1.0f0)
        _mes_current_piece!(flag, I, left, f0, edge0, amplitude, n)
        _mes_current_piece!(flag, I, right, edge1, f1, amplitude, n)
    end
    return nothing
end

@inline function _mes_tsc_current_leg(a, b, amplitude)
    a == b && return (0.0f0, 0.0f0, true)
    distance, swept = _mes_add(b, -a)
    charge_path, scaled = _mes_mul(amplitude, distance)
    left_a, right_a, valid_a = _mes_tsc_face_weights(a)
    left_b, right_b, valid_b = _mes_tsc_face_weights(b)
    left_sum, added_l = _mes_add(left_a, left_b)
    right_sum, added_r = _mes_add(right_a, right_b)
    left_mean, averaged_l = _mes_mul(left_sum, 0.5f0)
    right_mean, averaged_r = _mes_mul(right_sum, 0.5f0)
    left, stored_l = _mes_mul(charge_path, left_mean)
    right, stored_r = _mes_mul(charge_path, right_mean)
    return (
        left,
        right,
        swept &&
        scaled &&
        valid_a &&
        valid_b &&
        added_l &&
        added_r &&
        averaged_l &&
        averaged_r &&
        stored_l &&
        stored_r,
    )
end

@inline _mes_tsc_scatter!(flag, I, face, value, n) =
    _mes_scatter!(flag, I, HybridPlasmaPIC._wrapped_cell(face, n), value)

@inline function _mes_tsc_path_chart(old, wrapped, winding, displacement, dx, n)
    opening, a, ok0 = _mes_tsc_location(old, dx, n)
    closing, b, ok1 = _mes_tsc_location(wrapped, dx, n)
    closing += winding * n
    crossing = closing - opening
    # Compare fractions instead of adding nearly cancelling global coordinates.
    # For different charts, these strict inequalities impose |s1-s0| < 1.
    # Also require the represented flight to preserve the drift orientation.
    admitted = if crossing == 0
        a == b || (b > a ? displacement > 0 : displacement < 0)
    elseif crossing == 1
        b < a && displacement > 0
    else
        crossing == -1 && b > a && displacement < 0
    end
    return opening, closing, a, b, crossing, ok0 && ok1 && admitted
end

@inline function _mes_current_path!(
    ::HybridPlasmaPIC.TSC,
    flag,
    I,
    old,
    wrapped,
    winding,
    displacement,
    amplitude,
    dx,
    n,
)
    opening, closing, a, b, crossing, admitted =
        _mes_tsc_path_chart(old, wrapped, winding, displacement, dx, n)
    if !admitted
        _mes_mark!(flag)
        return nothing
    end
    if crossing == 0
        left, right, valid = _mes_tsc_current_leg(a, b, amplitude)
        if !valid
            _mes_mark!(flag)
            return nothing
        end
        _mes_tsc_scatter!(flag, I, opening - 1, left, n)
        _mes_tsc_scatter!(flag, I, opening, right, n)
    else
        edge = crossing > 0 ? 0.5f0 : -0.5f0
        aleft, aright, first_ok = _mes_tsc_current_leg(a, edge, amplitude)
        bleft, bright, last_ok = _mes_tsc_current_leg(-edge, b, amplitude)
        left, right, shared, middle, added = if crossing > 0
            joint, resolved = _mes_add(aright, bleft)
            aleft, bright, joint, opening, resolved
        else
            joint, resolved = _mes_add(aleft, bright)
            bleft, aright, joint, closing, resolved
        end
        if !(first_ok && last_ok && added)
            _mes_mark!(flag)
            return nothing
        end
        _mes_tsc_scatter!(flag, I, middle - 1, left, n)
        _mes_tsc_scatter!(flag, I, middle, shared, n)
        _mes_tsc_scatter!(flag, I, middle + 1, right, n)
    end
    return nothing
end

@inline function _mes_drift_row(vx, Ex, old, coefficient, dt, L, dx, n, shape)
    half, kicked = _mes_kick(vx, Ex, old, coefficient, dx, n, shape)
    displacement, multiplied = _mes_mul(dt, half)
    endpoint, resolved = _mes_add(old, displacement)
    if !(kicked && multiplied && resolved && abs(displacement) < dx / 2.0f0)
        return old, half, displacement, 0, false
    end
    wrapped, winding, periodic = _mes_wrap(endpoint, L)
    valid = periodic && _mes_supported(wrapped) && 0 <= wrapped < L
    return wrapped, half, displacement, winding, valid
end

function _mes_drift!(
    flag,
    count,
    xnew,
    vxnew,
    I,
    x,
    vx,
    Ex,
    weight,
    q,
    coefficient,
    dt,
    L,
    dx,
    n,
    shape = HybridPlasmaPIC.CIC(),
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            old = x[p]
            wrapped, half, displacement, winding, resolved =
                _mes_drift_row(vx[p], Ex, old, coefficient, dt, L, dx, n, shape)
            if !resolved
                _mes_mark!(flag)
                return nothing
            end
            xnew[p], vxnew[p] = wrapped, half
            amplitude, charged = _mes_mul(q, weight[p])
            if !charged
                _mes_mark!(flag)
                return nothing
            end
        end
        _mes_zero(amplitude) && return nothing
        _mes_current_path!(shape, flag, I, old, wrapped, winding, displacement, amplitude, dx, n)
    end
    return nothing
end

function _mes_tsc_drift!(
    flag,
    count,
    xnew,
    vxnew,
    I,
    x,
    vx,
    Ex,
    weight,
    q,
    coefficient,
    dt,
    L,
    dx,
    n,
)
    return _mes_drift!(
        flag,
        count,
        xnew,
        vxnew,
        I,
        x,
        vx,
        Ex,
        weight,
        q,
        coefficient,
        dt,
        L,
        dx,
        n,
        HybridPlasmaPIC.TSC(),
    )
end

function _mes_finish!(flag, count, vx, x, Ex, coefficient, dx, n, shape = HybridPlasmaPIC.CIC())
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds value, resolved = _mes_kick(vx[p], Ex, x[p], coefficient, dx, n, shape)
        if resolved
            @inbounds vx[p] = value
        else
            _mes_mark!(flag)
        end
    end
    return nothing
end

function _mes_tsc_finish!(flag, count, vx, x, Ex, coefficient, dx, n)
    return _mes_finish!(flag, count, vx, x, Ex, coefficient, dx, n, HybridPlasmaPIC.TSC())
end

function _mes_load_mean!(flag, count, work, input, n)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        if i <= n
            @inbounds value, resolved = _mes_div(input[i], Float32(n))
            resolved || _mes_mark!(flag)
            @inbounds work[i] = value
        else
            @inbounds work[i] = 0.0f0
        end
    end
    return nothing
end

function _mes_load_prefix!(flag, count, work, increment, rho, controls, n, dx)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        if i <= n
            @inbounds delta, added = _mes_add(rho[i], -controls[1])
            value, multiplied = _mes_mul(dx, delta)
            added && multiplied || _mes_mark!(flag)
            @inbounds work[i] = increment[i] = value
        else
            @inbounds work[i] = 0.0f0
        end
    end
    return nothing
end

# Blelloch reduction and exclusive scan. Each stride owns disjoint pairs.
# The exclusive root is set to zero before reversing the complete tree.
function _mes_tree_up!(flag, count, work, stride)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        right = 2 * stride * i
        @inbounds value, resolved = _mes_add(work[right-stride], work[right])
        resolved || _mes_mark!(flag)
        @inbounds work[right] = value
    end
    return nothing
end

function _mes_tree_down!(flag, count, work, stride)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        right = 2 * stride * i
        left = right - stride
        @inbounds begin
            ancestor = work[right]
            value, resolved = _mes_add(ancestor, work[left])
            resolved || _mes_mark!(flag)
            work[left], work[right] = ancestor, value
        end
    end
    return nothing
end

function _mes_tree_root!(flag, count, work, controls, padded, slot)
    if _mes_index() == 1 && !_mes_failed(flag)
        @inbounds if slot == 0
            work[padded] = 0.0f0
        else
            controls[slot] = work[padded]
        end
    end
    return nothing
end

function _mes_prefix_field!(flag, count, Ex, work, increment)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds value, resolved = _mes_add(work[i], increment[i])
        resolved || _mes_mark!(flag)
        @inbounds Ex[i] = value
    end
    return nothing
end

function _mes_close_prefix!(flag, count, Ex, controls)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds tail = controls[1]
        if !_mes_zero(tail)
            fraction, divided = _mes_div(Float32(i), Float32(count))
            correction, multiplied = _mes_mul(tail, fraction)
            @inbounds value, resolved = _mes_add(Ex[i], -correction)
            divided && multiplied && resolved || _mes_mark!(flag)
            @inbounds Ex[i] = value
        end
    end
    return nothing
end

function _mes_center_field!(flag, count, Ex, controls)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds value, resolved = _mes_add(Ex[i], -controls[2])
        resolved || _mes_mark!(flag)
        @inbounds Ex[i] = value
    end
    return nothing
end
