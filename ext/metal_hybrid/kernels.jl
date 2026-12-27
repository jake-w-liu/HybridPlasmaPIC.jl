@inline function _mhy_stencil(::_MES.CIC, flag, x, dx, n)
    cell, fraction, valid = _mes_location(x, dx, n)
    left = _MES._wrapped_cell(cell, n)
    return (left, _mes_next(left, n)), (1.0f0 - fraction, fraction), valid
end

@inline function _mhy_stencil(::_MES.TSC, flag, x, dx, n)
    center, delta, located = _mes_tsc_location(x, dx, n)
    nodes = ntuple(o -> _MES._wrapped_cell(center + o - 2, n), Val(3))
    located || return nodes, (0.0f0, 0.0f0, 0.0f0), false
    weights = _mes_tsc_nodal_weights(flag, delta)
    return nodes, weights, !_mes_failed(flag)
end

@inline function _mhy_gather_component(ops, field, nodes, weights)
    @inbounds value = _MES._scalar_mul(ops, field[nodes[1]], weights[1])
    @inbounds for o = 2:length(nodes)
        term = _MES._scalar_mul(ops, field[nodes[o]], weights[o])
        value = _MES._scalar_add(ops, value, term)
    end
    return value
end

@inline function _mhy_gather(flag, field, nodes, weights)
    ops = _MetalYeeBorisOps(flag)
    return ntuple(c -> _mhy_gather_component(ops, field[c], nodes, weights), Val(3))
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
    shape,
    ::Val{prime},
) where {prime}
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            position = x[p]
            nodes, weights, valid = _mhy_stencil(shape, flag, position, dx, n)
            if !valid
                _mes_mark!(flag)
                return nothing
            end
            E = _mhy_gather(flag, fields_E, nodes, weights)
            B = _mhy_gather(flag, fields_B, nodes, weights)
            velocity = (v[1][p], v[2][p], v[3][p])
            ops = _MetalYeeBorisOps(flag)
            if prime
                velocity = first(
                    _MES._euler_kick_parts(velocity..., E..., B..., half_kick, Val(:prime), ops),
                )
            end
            # Setting the DAG's duration to 2 leaves the already rounded q*h/(2m).
            velocity = first(_MES._boris_kick_parts(velocity..., E..., B..., half_kick, 2.0f0, ops))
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

function _mhy_predict!(flag, count, out, v, x, fields_E, fields_B, half_kick, dx, n, shape)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            nodes, weights, valid = _mhy_stencil(shape, flag, x[p], dx, n)
            if !valid
                _mes_mark!(flag)
                return nothing
            end
            E = _mhy_gather(flag, fields_E, nodes, weights)
            B = _mhy_gather(flag, fields_B, nodes, weights)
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

function _mhy_deposit!(flag, count, raw, x, v, weight, dx, n, shape)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            nodes, weights, valid = _mhy_stencil(shape, flag, x[p], dx, n)
            if !valid
                _mes_mark!(flag)
                return nothing
            end
            amplitude = weight[p]
            ops = _MetalYeeBorisOps(flag)
            factors = (amplitude, ntuple(c -> _MES._scalar_mul(ops, amplitude, v[c][p]), Val(3))...)
            for c = 1:4, o in eachindex(weights)
                value = _MES._scalar_mul(ops, factors[c], weights[o])
                _mes_scatter!(flag, raw[c], nodes[o], value)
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

# Resolve f/d - g/r from the stored moments. At close velocities the
# two quotients can round to the same number even when the drift is
# nonzero. The mantissas keep both products in range. Their relative
# exponent is at most two here. The second FMA restores the low part
# lost when rounding the product u*y.
@inline function _mhy_close_drift(ops, f, d, g, r)
    _mes_zero(f) && _mes_zero(g) && return 0.0f0
    x, xe = _mhy_pressure_fraction(f)
    y, ye = _mhy_pressure_fraction(d)
    u, ue = _mhy_pressure_fraction(g)
    v, ve = _mhy_pressure_fraction(r)
    shift = ue - ve
    scale = reinterpret(Float32, ((xe - ye - shift + Int32(127)) % UInt32) << 23)
    p = u * y
    det = fma(x * scale, v, -p) + fma(-u, y, p)
    _mes_zero(det) && return 0.0f0
    magnitude = _mye_checked(ops, _mhy_scale_pressure(abs(det) / (y * v), shift))
    return signbit(f) == signbit(det) ? magnitude : -magnitude
end

@inline function _mhy_nearby(v, u)
    _mes_zero(v) || _mes_zero(u) ? _mes_zero(v) && _mes_zero(u) :
    signbit(v) == signbit(u) && abs(v - u) <= (4.0f0 * eps(Float32)) * abs(u)
end

# The largest occupied species supplies a local velocity origin. Store
# the running charge-weighted mean relative to that origin so a small
# second stream survives either species order. A nonfinite scratch
# shift selects the ordinary moment calculation for separated streams.
@inline function _mhy_center(ops, d, f, r, g, w, mean)
    _mes_zero(r) && return f, 0.0f0
    isfinite(mean) || return g, mean
    v = _MES._scalar_div(ops, f, d)
    u = _MES._scalar_div(ops, g, r)
    _mhy_nearby(v, u) || return g, Inf32
    delta = _mhy_close_drift(ops, f, d, g, r)
    new_origin = d > r
    change = new_origin ? _MES._scalar_sub(ops, mean, delta) : _MES._scalar_sub(ops, delta, mean)
    base = new_origin ? 0.0f0 : mean
    if !_mes_zero(change)
        fraction = _MES._scalar_div(ops, new_origin ? w : d, _MES._scalar_add(ops, w, d))
        base = _MES._scalar_add(ops, base, _MES._scalar_mul(ops, fraction, change))
    end
    return new_origin ? f : g, base
end

@inline function _mhy_drift(ops, f, d, g, r, mean, current, n, ui)
    v = _MES._scalar_div(ops, f, d)
    isfinite(mean) && return _MES._scalar_sub(ops, _mhy_close_drift(ops, f, d, g, r), mean)
    _mhy_nearby(v, ui) && return _mhy_close_drift(ops, f, d, current, n)
    return _MES._scalar_sub(ops, v, ui)
end

# The densities of charge q n_s and of its flux for one species, and the sum of ratio q n_s.
function _mhy_species_moments!(flag, count, density, flux, total, raw, q, ratio, dx, ref)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        ops = _MetalYeeBorisOps(flag)
        @inbounds begin
            charge = _MES._scalar_mul(ops, q, _MES._scalar_div(ops, raw[1][i], dx))
            density[i] = charge
            first = _mes_zero(total[i])
            w = first ? 0.0f0 : ref.weight[i]
            r = first ? 0.0f0 : ref.density[i]
            for c = 1:3
                f = _MES._scalar_mul(ops, q, _MES._scalar_div(ops, raw[c+1][i], dx))
                flux[c][i] = f
                charge > 0 || continue
                g = first ? 0.0f0 : ref.flux[c][i]
                mean = first ? 0.0f0 : ref.shift[c][i]
                ref.flux[c][i], ref.shift[c][i] = _mhy_center(ops, charge, f, r, g, w, mean)
            end
            ref.density[i] = max(r, charge)
            ref.weight[i] = _MES._scalar_add(ops, w, charge)
            total[i] = _MES._scalar_add(ops, total[i], _MES._scalar_mul(ops, ratio, charge))
        end
    end
    return nothing
end

# Replace these densities by the part a = ratio n/total and the vector w = a n (u_s - u_i), and
# add q n_s w/n to the field of the friction. A cell without ions of the species has w = 0.
function _mhy_mix_friction!(flag, count, part, slip, field, n, ui, total, ratio, ref, current)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        ops = _MetalYeeBorisOps(flag)
        @inbounds begin
            charge = part[i]
            share = _MES._scalar_div(ops, _MES._scalar_mul(ops, ratio, n[i]), total[i])
            part[i] = share
            for c = 1:3
                value = 0.0f0
                if charge > 0.0f0
                    value = _mhy_drift(
                        ops,
                        slip[c][i],
                        charge,
                        ref.flux[c][i],
                        ref.density[i],
                        ref.shift[c][i],
                        current[c][i],
                        n[i],
                        ui[c][i],
                    )
                    value = _MES._scalar_mul(ops, share, value)
                    added = _MES._scalar_mul(ops, charge, value)
                    field[c][i] = _MES._scalar_add(ops, field[c][i], added)
                    value = _MES._scalar_mul(ops, n[i], value)
                end
                slip[c][i] = value
            end
        end
    end
    return nothing
end

function _mhy_normalize!(flag, count, n, ui, nfloor, current)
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
            current === nothing || (current[c][i] = ui[c][i])
            ui[c][i] = _MES._ion_moment_value(ui[c][i], inverse, ops)
        end
    end
    return nothing
end

struct _MHYQuadraticPressure
    amplitude::Float32
    reference::Float32
    power_offset::Int32
end

@inline function _mhy_pressure_fraction(x::Float32)
    bits = _mes_bits(x)
    fraction = reinterpret(Float32, (bits & 0x007fffff) | 0x3f000000)
    power = ((bits >> 23) % Int32) - Int32(126)
    return fraction, power
end

function _mhy_pressure_law(cfg)
    pressure = get(cfg, :pressure, nothing)
    pressure === nothing && return cfg.Te
    _mes_zero(pressure.pe0) && return _MHYQuadraticPressure(pressure.pe0, 1.0f0, Int32(0))
    amplitude, amplitude_power = _mhy_pressure_fraction(pressure.pe0)
    reference, reference_power = _mhy_pressure_fraction(pressure.n0)
    return _MHYQuadraticPressure(amplitude, reference, amplitude_power - Int32(2) * reference_power)
end

@inline function _mhy_scale_pressure(x::Float32, shift::Int32)
    _mes_supported(x) && x > 0.0f0 || return 0.0f0, false
    bits = reinterpret(UInt32, x)
    fraction = bits & 0x007fffff
    exponent = ((bits >> 23) % Int32) + shift
    if Int32(1) <= exponent <= Int32(254)
        return reinterpret(Float32, fraction | (UInt32(exponent) << 23)), true
    end
    if exponent == Int32(0) && fraction == 0x007fffff
        # This exact dyadic is the midpoint just below the smallest normal.
        # Round to the even significand without materializing a subnormal.
        return reinterpret(Float32, 0x00800000), true
    end
    return 0.0f0, false
end

@inline _mhy_pressure_value(Te::Float32, n, ops) = _MES._isothermal_pressure_value(Te, n, ops)

@inline function _mhy_pressure_value(law::_MHYQuadraticPressure, n, ops)
    _mes_zero(law.amplitude) && return law.amplitude
    density, density_power = _mhy_pressure_fraction(n)
    reference = law.reference
    ratio = _MES._scalar_div(ops, density, reference)
    residual = fma(-ratio, reference, density)
    relative = _MES._scalar_div(ops, _MES._scalar_div(ops, residual, reference), ratio)
    square = _MES._scalar_mul(ops, ratio, ratio)
    adjusted = fma(square, _MES._scalar_mul(ops, 2.0f0, relative), square)
    scaled = _MES._scalar_mul(ops, law.amplitude, adjusted)
    return _mye_checked(
        ops,
        _mhy_scale_pressure(scaled, law.power_offset + Int32(2) * density_power),
    )
end

function _mhy_pressure!(flag, count, pe, ninv, n, law, nfloor)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds density = n[i]
        if !(_mes_supported(density) && density >= nfloor)
            _mes_mark!(flag)
            return nothing
        end
        ops = _MetalYeeBorisOps(flag)
        @inbounds pe[i] = _mhy_pressure_value(law, density, ops)
        @inbounds ninv[i] = _MES._hybrid_density_inverse(density, Float32, ops)
    end
    return nothing
end

# `lap` is `nothing` when ηH is zero. The zero hyper operand then reproduces the
# ideal kernel's constant-zero arithmetic exactly; with η = 0 the Ohmic product
# is likewise the former zero operand times the current. `friction` is `nothing` or the field of
# the friction between species.
function _mhy_ohm!(flag, count, E, ui, B, J, gradp, ninv, eta, etaH, lap, friction)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds begin
            u = (ui[1][i], ui[2][i], ui[3][i])
            b = (B[1][i], B[2][i], B[3][i])
            j = (J[1][i], J[2][i], J[3][i])
            inverse, pressure = ninv[i], gradp[i]
            z = 0.0f0
            hyper = lap === nothing ? (z, z, z) : (lap[1][i], lap[2][i], lap[3][i])
            ops = _MetalYeeBorisOps(flag)
            drag =
                friction === nothing ? j :
                ntuple(c -> _MES._scalar_add(ops, j[c], friction[c][i]), Val(3))
            ex = _MES._ohm_scalar_native(
                u[2],
                u[3],
                b[2],
                b[3],
                j[2],
                j[3],
                inverse,
                eta,
                drag[1],
                etaH,
                hyper[1],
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
                eta,
                drag[2],
                etaH,
                hyper[2],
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
                eta,
                drag[3],
                etaH,
                hyper[3],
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

# E - (eta*(part*J + slip) - etaH*lap(J)). `lap` is `nothing` when ηH is zero, and `part` and `slip`
# are `nothing` for ions that move together, which have part = 1 and slip = 0.
function _mhy_remove_resistance!(flag, count, out, E, J, eta, etaH, lap, part, slip)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        ops = _MetalYeeBorisOps(flag)
        @inbounds for c = 1:3
            drag = J[c][i]
            if part !== nothing
                drag = _MES._scalar_add(ops, _MES._scalar_mul(ops, part[i], drag), slip[c][i])
            end
            resistive = _MES._scalar_mul(ops, eta, drag)
            if lap !== nothing
                hyper = _MES._scalar_mul(ops, etaH, lap[c][i])
                resistive = _MES._scalar_sub(ops, resistive, hyper)
            end
            value = _MES._scalar_sub(ops, E[c][i], resistive)
            _mes_supported(value) || _mes_mark!(flag)
            out[c][i] = value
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
