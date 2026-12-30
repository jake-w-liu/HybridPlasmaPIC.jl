struct _CUDARNOps <: _CH._ScalarOps end
@inline _CH._scalar_add(::_CUDARNOps, a::Float64, b::Float64) = CUDA.add_rn(a, b)
@inline _CH._scalar_sub(::_CUDARNOps, a::Float64, b::Float64) = CUDA.sub_rn(a, b)
@inline _CH._scalar_mul(::_CUDARNOps, a::Float64, b::Float64) = CUDA.mul_rn(a, b)
@inline _CH._scalar_div(::_CUDARNOps, a::Float64, b::Float64) = CUDA.div_rn(a, b)
for op in (:_scalar_add, :_scalar_sub, :_scalar_mul, :_scalar_div)
    @eval begin
        @inline _CH.$op(o::_CUDARNOps, a::Float64, b::Int) = _CH.$op(o, a, Float64(b))
        @inline _CH.$op(o::_CUDARNOps, a::Int, b::Float64) = _CH.$op(o, Float64(a), b)
    end
end

@inline _CH._scalar_add(::_CUDARNOps, a::Float32, b::Float32) = CUDA.add_rn(a, b)
@inline _CH._scalar_sub(::_CUDARNOps, a::Float32, b::Float32) = CUDA.sub_rn(a, b)
@inline _CH._scalar_mul(::_CUDARNOps, a::Float32, b::Float32) = CUDA.mul_rn(a, b)
@inline _CH._scalar_div(::_CUDARNOps, a::Float32, b::Float32) = CUDA.div_rn(a, b)
for op in (:_scalar_add, :_scalar_sub, :_scalar_mul, :_scalar_div)
    @eval begin
        @inline _CH.$op(o::_CUDARNOps, a::Float32, b::Int) = _CH.$op(o, a, Float32(b))
        @inline _CH.$op(o::_CUDARNOps, a::Int, b::Float32) = _CH.$op(o, Float32(a), b)
    end
end

@inline _ch_index() =
    (Int(CUDA.blockIdx().x) - 1) * Int(CUDA.blockDim().x) + Int(CUDA.threadIdx().x)

@inline function _ch_flag!(status, category::Int, index::Int, component::Int)
    if CUDA.atomic_cas!(pointer(status, 1), Int64(0), Int64(category)) == 0
        @inbounds status[2] = index
        @inbounds status[3] = component
    end
    return nothing
end

function _ch_particle_values!(status, x, v, weight, L, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            _ch_supported(x[p]) && 0 <= x[p] < L || _ch_flag!(status, 1, p, 1)
            _ch_supported(weight[p]) && weight[p] >= 0 || _ch_flag!(status, 1, p, 5)
            for c = 1:3
                _ch_supported(v[c][p]) || _ch_flag!(status, 1, p, c + 1)
            end
        end
    end
    return nothing
end

function _ch_field_values!(status, arrays, density, pressure, inverse, nfloor, check_density, count)
    i = _ch_index()
    if i <= count
        @inbounds for c in eachindex(arrays)
            _ch_supported(arrays[c][i]) || _ch_flag!(status, 2, i, c)
        end
        @inbounds if check_density
            density[i] >= nfloor || _ch_flag!(status, 2, i, 1)
            pressure[i] >= 0 || _ch_flag!(status, 2, i, 14)
            inverse[i] > 0 || _ch_flag!(status, 2, i, 16)
        end
    end
    return nothing
end

function _ch_vector_values!(status, vector, count)
    i = _ch_index()
    if i <= count
        @inbounds for c in eachindex(vector)
            _ch_supported(vector[c][i]) || _ch_flag!(status, 2, i, c)
        end
    end
    return nothing
end

@inline function _ch_stencil(x, L, dx, n)
    s = _CH._periodic_cell_position(x, L, dx)
    base = floor(s)
    if !(isfinite(s) && isfinite(base) && 0 <= base <= n)
        return ((0, (0.0, 0.0)),), false
    end
    integer_base = unsafe_trunc(Int, base)
    return ((integer_base, _CH._cic_weights(s, integer_base, _CUDARNOps())),), true
end

# In the first cell the right CIC weight is x/dx. A nonzero coordinate
# lost in that quotient can still deposit a normal weighted charge.
@inline function _ch_stencil(::_CH.CIC, x, L, dx, n)
    stencil, valid = _ch_stencil(x, L, dx, n)
    base, weights = first(stencil)
    return stencil, valid && (base != 0 || !_ch_zero(weights[2]) || _ch_zero(x))
end

@inline function _ch_tsc_chart(x, L, dx, n)
    s = _CH._periodic_cell_position(x, L, dx)
    lower = floor(s)
    isfinite(s) && 0 <= lower <= n || return (0.0, 0, false)
    base = unsafe_trunc(Int, lower)
    fraction = CUDA.sub_rn(s, lower)
    # Match CPU TSC's nearest-even center without rounding s+0.5 into a tie.
    center = (fraction > 0.5 || (fraction == 0.5 && isodd(base))) ? base + 1 : base
    return s, center, center <= n
end

@inline function _ch_stencil(::_CH.TSC, x, L, dx, n)
    s, center, valid = _ch_tsc_chart(x, L, dx, n)
    valid || return (((0, (0.0, 0.0, 0.0)),), false)
    return ((center - 1, _CH._tsc_weights(s, center, _CUDARNOps())),), true
end

function _ch_gather!(status, out, field, x, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds st, valid = _ch_stencil(shape, x[p], L, dx, n)
        if !valid
            _ch_flag!(status, 3, p, 0)
            return nothing
        end
        value, lost = _CH._gather_vector_stencil(
            st,
            (n,),
            CartesianIndices((length(st[1][2]),)),
            Float64,
            Val(:periodic),
            Val(:loss_flags),
            _CUDARNOps(),
        ) do idx
            @inbounds (field[1][idx[1]], field[2][idx[1]], field[3][idx[1]])
        end
        @inbounds for c = 1:3
            !lost[c] && _ch_supported(value[c]) || _ch_flag!(status, 3, p, c)
            out[c][p] = value[c]
        end
    end
    return nothing
end

function _ch_scales!(status, out, v, E, B, coefficient, mode, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            u = (v[1][p], v[2][p], v[3][p])
            e = (E[1][p], E[2][p], E[3][p])
            b = (B[1][p], B[2][p], B[3][p])
            r =
                mode isa Val{:boris} ? _CH._boris_scale_record(u, e, b, coefficient, _CUDARNOps()) :
                _CH._euler_scale_record(u, e, b, coefficient, _CUDARNOps())
            all(isfinite, (r.vmax, r.emax, r.bmax, r.scale)) || _ch_flag!(status, 4, p, 0)
            out[1][p], out[2][p], out[3][p] = r.vmax, r.emax, r.bmax
            out[4][p] = _CH._batch_nonzero_min(oftype(coefficient, Inf), r.scale)
        end
    end
    return nothing
end

function _ch_euler!(status, out, v, E, B, hq, mode, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            u = (v[1][p], v[2][p], v[3][p])
            e = (E[1][p], E[2][p], E[3][p])
            b = (B[1][p], B[2][p], B[3][p])
            value = first(_CH._euler_kick_parts(u..., e..., b..., hq, mode, _CUDARNOps()))
            for c = 1:3
                _ch_supported(value[c]) || _ch_flag!(status, 4, p, c)
                out[c][p] = value[c]
            end
        end
    end
    return nothing
end

# Reduce a resolved long flight before adding the particle position. Even
# an integral number of periods can absorb every bit of the opening x.
# Centering each remainder by an exact subtraction bounds each partial
# sum by L. Keep its rounding error across a possible seam cancellation.
@inline function _ch_center_shift(a, L)
    return abs(a) > L / 2 ? CUDA.sub_rn(a, copysign(L, a)) : a
end

@inline function _ch_long_drift(x, move, low, L)
    first = _ch_center_shift(rem(move, L), L)
    second = _ch_center_shift(abs(low) >= L ? rem(low, L) : low, L)
    a, e = _CH._eft_two_sum(_ch_center_shift(x, L), first)
    b, f = _CH._eft_two_sum(_ch_center_shift(a, L), second)
    return CUDA.add_rn(b, CUDA.add_rn(e, f))
end

# Return a periodic representative. The caller still applies the common
# half-open wrap. Short steps retain the original two rounded operations.
@inline function _ch_drift_position(x, v, h, L, move = CUDA.mul_rn(v, h))
    if isfinite(move) && abs(move) >= L
        point = _ch_long_drift(x, move, CUDA.fma_rn(v, h, -move), L)
        # The signed distance below L can be subnormal even for a normal
        # wrapped endpoint. Restore its chart before the range check.
        return point < 0 ? CUDA.add_rn(point, L) : point
    end
    return CUDA.add_rn(x, move)
end

# The Boris rotation spans the leapfrog kick interval `kick`; the drift spans
# the step interval h, with the frozen-moment midpoint at h/2.
function _ch_boris_drift!(status, xnew, vnew, xmid, x, v, E, B, qm, kick, h, L, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            value = first(
                _CH._boris_kick_parts(
                    v[1][p],
                    v[2][p],
                    v[3][p],
                    E[1][p],
                    E[2][p],
                    E[3][p],
                    B[1][p],
                    B[2][p],
                    B[3][p],
                    qm,
                    kick,
                    _CUDARNOps(),
                ),
            )
            for c = 1:3
                _ch_supported(value[c]) || _ch_flag!(status, 4, p, c)
                vnew[c][p] = value[c]
            end
            endpoint = _ch_drift_position(x[p], value[1], h, L)
            midpoint = _ch_drift_position(x[p], value[1], h / 2, L)
            if !(isfinite(endpoint) && isfinite(midpoint))
                _ch_flag!(status, 4, p, 4)
                return nothing
            end
            endpoint = _CH._periodic_coordinate(endpoint, 0.0, L, L)
            midpoint = _CH._periodic_coordinate(midpoint, 0.0, L, L)
            _ch_supported(endpoint) && 0 <= endpoint < L || _ch_flag!(status, 4, p, 4)
            _ch_supported(midpoint) && 0 <= midpoint < L || _ch_flag!(status, 4, p, 5)
            xnew[p], xmid[p] = endpoint, midpoint
        end
    end
    return nothing
end

@inline function _ch_particle_moments(status, st, p, weight, v)
    factors = ((weight,), (weight, v[1]), (weight, v[2]), (weight, v[3]))
    values = map(f -> _CH._moment_factor_product_ops(f, p, _CUDARNOps()), factors)
    # A tensor product of small weights alone may underflow. On multiple
    # axes, test the smallest nonzero contribution in exactly the order
    # used by the deposit, starting with the physical moment.
    T = eltype(weight)
    minima = map(axis -> minimum(x -> iszero(x) ? one(T) : x, axis[2]), st)
    smin = length(st) == 1 ? first(minima) : one(T)
    # The density has one factor and the fluxes have two. Dynamic indexing
    # of that heterogeneous tuple calls the Julia runtime on the device.
    replay = map(values, factors) do value, f
        _CH._moment_particle_replay(
            value,
            _CH._moment_factors_exact(f, p),
            _CH._moment_factors_nonzero(f, p),
            smin,
            _CUDARNOps(),
        )
    end
    for k = 1:4
        lost_tail =
            length(st) > 1 &&
            !iszero(values[k]) &&
            _CH._moment_stencil_value(abs(values[k]), minima, _CUDARNOps()) < floatmin(T)
        if !replay[k].eligible || replay[k].lost || lost_tail
            _ch_flag!(status, 5, p, k)
            return values, false
        end
    end
    return values, true
end

# The ordinary scatter has four channels. Unprimed replay also sums
# the absolute fluxes. In Float64 a pair of opposite finite terms can
# overflow their unsigned sum. Reserve 40 bits for at most 2^31 rows
# and 4^3 stencil visits per row, keeping the original signed sum for
# its full resolution. The second scaled sum is used only if another
# order overflows before cancellation.
@inline function _ch_deposit_term!(raw, k, node, value)
    CUDA.atomic_add!(pointer(raw[k], node), value)
    if length(raw) > 4 && k > 1
        scaled = length(raw) == 10 ? CUDA.mul_rn(value, 0x1p-40) : value
        CUDA.atomic_add!(pointer(raw[k+3], node), abs(scaled))
        if length(raw) == 10
            CUDA.atomic_add!(pointer(raw[k+6], node), scaled)
        end
    end
    return nothing
end

function _ch_deposit!(status, raw, x, v, weight, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds st, valid = _ch_stencil(shape, x[p], L, dx, n)
        if !valid
            _ch_flag!(status, 3, p, 0)
            return nothing
        end
        values, valid = _ch_particle_moments(status, st, p, weight, v)
        valid || return nothing
        @inbounds for o in eachindex(st[1][2])
            sfactors = (st[1][2][o],)
            if !all(_CH._deposition_exact_operand, sfactors)
                _ch_flag!(status, 5, p, 0)
                return nothing
            end
            node = _CH._wrapped_cell(st[1][1] + o - 1, n)
            for k = 1:4
                value = _CH._moment_stencil_value(values[k], sfactors, _CUDARNOps())
                _ch_deposit_term!(raw, k, node, value)
            end
        end
    end
    return nothing
end

function _ch_accumulate!(status, out, raw, q, dx, count)
    i = _ch_index()
    if i <= count
        @inbounds for k = 1:4
            value, lost =
                _CH._moment_candidate(raw[k][i], one(q), dx, Val(:postscale), _CUDARNOps())
            part = _CH._charge_moment_parts(out[k][i], q, value, _CUDARNOps())
            if lost ||
               _CH._deposition_product_lost(q, value, part.increment) ||
               !_ch_supported(part.value)
                _ch_flag!(status, 5, i, k)
            end
            out[k][i] = part.value
        end
    end
    return nothing
end

# While the magnetic and pressure arrays are scratch, keep the moments
# of the largest species and a charge-weighted mean relative to it.
_ch_friction_reference(w, shift = w.E) =
    (density = w.ninv, flux = w.trial, weight = w.gradp[1], shift = shift, common = w.J[1])

# Positive for a single charge state, negative after the first mismatch.
# A species absent from this node cannot break the local identity G = 0.
@inline _ch_common_charge(previous, q) = previous == q ? q : -one(q)

# A small physical drift may vanish when Γ and n are added separately.
# For nearby velocities accumulate mean(u) - u_ref directly. If the new
# population is larger than the reference, use its velocity as the new
# origin. The minor population then retains its weight in either order.
# NaN selects the ordinary solver for well separated velocities.
@inline function _ch_center!(ref, i, c, d, f, first, uncertain = false)
    @inbounds begin
        r = first ? zero(d) : ref.density[i]
        w = first ? zero(d) : ref.weight[i]
        n = CUDA.add_rn(w, d)
        if uncertain || (!first && isinf(ref.flux[c][i]))
            # The unprimed reader has a nontrivial scatter interval.
            ref.flux[c][i] = oftype(d, Inf)
        elseif first
            ref.flux[c][i] = f
            ref.shift[c][i] = zero(d)
        else
            g, mean = ref.flux[c][i], ref.shift[c][i]
            if !isnan(mean) && !(iszero(f) && iszero(g))
                v, u = CUDA.div_rn(f, d), CUDA.div_rn(g, r)
                if iszero(f) ||
                   iszero(g) ||
                   !_ch_supported(v) ||
                   !_ch_supported(u) ||
                   iszero(v) ||
                   iszero(u) ||
                   abs(CUDA.sub_rn(v, u)) > _ch_drift_radius(u)
                    mean = oftype(d, NaN)
                else
                    delta, valid = _ch_close_drift(f, d, g, r)
                    change = d > r ? CUDA.sub_rn(mean, delta) : CUDA.sub_rn(delta, mean)
                    weight = CUDA.div_rn(d > r ? w : d, n)
                    base = d > r ? zero(d) : mean
                    mean = CUDA.fma_rn(weight, change, base)
                    if !valid || (
                        !iszero(change) && (
                            !_ch_supported(weight) ||
                            iszero(weight) ||
                            (iszero(base) && iszero(mean))
                        )
                    )
                        mean = oftype(d, Inf)
                    end
                end
            end
            ref.shift[c][i] = mean
            d > r && (ref.flux[c][i] = f)
        end
        if c == 3
            ref.weight[i] = n
            ref.density[i] = max(d, r)
        end
    end
    return nothing
end

# The densities of charge q n_s and of its flux for one species, and the sum of ratio q n_s.
function _ch_species_moments!(status, density, flux, total, raw, q, ratio, dx, ref, count)
    i = _ch_index()
    if i <= count
        ops = _CUDARNOps()
        @inbounds begin
            # The raw sum is Float64 on both precisions. Match the total
            # moment path by rounding the normalized density before q.
            T = typeof(q)
            charge = _CH._scalar_mul(ops, q, T(_CH._scalar_div(ops, raw[1][i], Float64(dx))))
            density[i] = charge
            previous = total[i]
            if charge > 0
                ref.common[i] = iszero(previous) ? q : _ch_common_charge(ref.common[i], q)
            end
            for c = 1:3
                moved = _CH._scalar_mul(ops, q, T(_CH._scalar_div(ops, raw[c+1][i], Float64(dx))))
                _ch_supported(moved) || _ch_flag!(status, 5, i, c + 1)
                flux[c][i] = moved
                charge > 0 && _ch_center!(ref, i, c, charge, moved, iszero(previous))
            end
            contribution = _CH._scalar_mul(ops, ratio, charge)
            # Ratios and charges are positive. Keep the unsigned sum in
            # the magnitude. A negative sign marks two or more occupied
            # species, including when the smaller term rounds out of it.
            mixed = previous < 0 || (previous > 0 && charge > 0)
            updated = _CH._scalar_add(ops, abs(previous), contribution)
            total[i] = mixed ? -updated : updated
            _ch_supported(charge) &&
                !_CH._deposition_product_lost(ratio, charge, contribution) &&
                _ch_supported(total[i]) || _ch_flag!(status, 5, i, 1)
        end
    end
    return nothing
end

# The numerator is positive even in a cell without this species. A rounded
# subnormal numerator can give a normal but inaccurate share after division.
@inline function _ch_friction_share(ratio, n, total, ops)
    numerator = _CH._scalar_mul(ops, ratio, n)
    share = _CH._scalar_div(ops, numerator, total)
    return share, _ch_supported(numerator) && _ch_supported(share) && share > 0
end

# In a co-moving mixture, f / ρ and Γ * inv(n) can differ even when
# n*f == ρ*Γ. Resolve close velocities from their stored fluxes, without
# suppressing small physical differences. Every Float32 product is exact
# in Float64. For Float64 scale the two quotients to the same binade
# before forming the determinant with the low part of the second product.
@inline function _ch_close_drift(f::Float32, ρ, Γ, n)
    det = CUDA.sub_rn(CUDA.mul_rn(Float64(n), Float64(f)), CUDA.mul_rn(Float64(ρ), Float64(Γ)))
    delta = Float32(CUDA.div_rn(det, CUDA.mul_rn(Float64(n), Float64(ρ))))
    return delta, iszero(det) || !iszero(delta)
end

@inline function _ch_close_drift(f::Float64, ρ, Γ, n)
    x, xe = _ch_pressure_fraction(abs(f))
    y, ye = _ch_pressure_fraction(ρ)
    u, ue = _ch_pressure_fraction(abs(Γ))
    v, ve = _ch_pressure_fraction(n)
    exponent = ue - ve
    scaled = ldexp(x, xe - ye - exponent)
    p = CUDA.mul_rn(u, y)
    det = CUDA.add_rn(CUDA.fma_rn(scaled, v, -p), CUDA.fma_rn(-u, y, p))
    delta = ldexp(CUDA.div_rn(det, CUDA.mul_rn(y, v)), exponent)
    return signbit(f) ? -delta : delta, iszero(det) || !iszero(delta)
end

@inline _ch_drift_radius(u::T) where {T} = CUDA.mul_rn(4eps(T), abs(u))

@inline function _ch_relative_velocity(f, ρ, Γ, n, v, u)
    d = CUDA.sub_rn(v, u)
    if !iszero(f) && !iszero(Γ) && abs(d) <= _ch_drift_radius(u)
        return _ch_close_drift(f, ρ, Γ, n)
    end
    return d, true
end

@inline function _ch_mixed_velocity(ref, i, c, f, d, Γ, n, v, u)
    @inbounds mean = ref.shift[c][i]
    isnan(mean) && return _ch_relative_velocity(f, d, Γ, n, v, u)
    @inbounds g, r = ref.flux[c][i], ref.density[i]
    iszero(f) && iszero(g) && return zero(f), true
    delta, valid = _ch_close_drift(f, d, g, r)
    return CUDA.sub_rn(delta, mean), valid && isfinite(mean)
end

# Replace these densities by the part a = ratio n/total and the vector w = a n (u_s - u_i), and
# add q n_s w/n to the field of the friction. A cell without ions of the species has w = 0.
function _ch_mix_friction!(
    status,
    part,
    slip,
    field,
    n,
    ui,
    current,
    reference,
    total,
    ratio,
    direct_charge,
    finish,
    count,
)
    i = _ch_index()
    if i <= count
        ops = _CUDARNOps()
        @inbounds begin
            charge = part[i]
            mixed = total[i] < 0
            share, valid = _ch_friction_share(ratio, n[i], abs(total[i]), ops)
            valid || _ch_flag!(status, 5, i, 1)
            # A different, absent species can set the charge scale.
            # Rounding its ratio times each density separately can make
            # a = q*n/P differ from one even when P = q*n exactly.
            if mixed && reference.common[i] == direct_charge
                share = one(share)
            end
            part[i] = share
            for c = 1:3
                value = zero(charge)
                if mixed && charge > 0
                    flux = slip[c][i]
                    velocity = _CH._scalar_div(ops, flux, charge)
                    Γ = typeof(charge)(current[c][i])
                    delta, resolved = _ch_mixed_velocity(
                        reference,
                        i,
                        c,
                        flux,
                        charge,
                        Γ,
                        n[i],
                        velocity,
                        ui[c][i],
                    )
                    # A lost intermediate can hide a normal force after
                    # multiplication by density and resistivity.
                    speed = _CH._scalar_mul(ops, share, delta)
                    added = _CH._scalar_mul(ops, charge, speed)
                    value = _CH._scalar_mul(ops, n[i], speed)
                    if !resolved ||
                       !_ch_supported(velocity) ||
                       (!_ch_zero(flux) && _ch_zero(velocity)) ||
                       !_ch_supported(delta) ||
                       !_ch_supported(speed) ||
                       _CH._deposition_product_lost(share, delta, speed) ||
                       !_ch_supported(added) ||
                       _CH._deposition_product_lost(charge, speed, added) ||
                       _CH._deposition_product_lost(n[i], speed, value)
                        _ch_flag!(status, 5, i, c + 1)
                    end
                    field[c][i] = _CH._scalar_add(ops, field[c][i], added)
                end
                _ch_supported(value) && _ch_supported(field[c][i]) || _ch_flag!(status, 5, i, c + 1)
                # For a common q, P = q*n and the two terms of G cancel
                # exactly. Keep the individual drifts and range checks.
                if finish && mixed && reference.common[i] > 0
                    field[c][i] = zero(charge)
                end
                slip[c][i] = value
            end
        end
    end
    return nothing
end

function _ch_normalize!(status, n, u, nfloor, current, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            if !(_ch_supported(n[i]) && n[i] >= nfloor)
                _ch_flag!(status, 5, i, 1)
                return nothing
            end
            inv = _CH._hybrid_density_inverse(n[i], eltype(n), _CUDARNOps())
            _ch_supported(inv) && inv > 0 || _ch_flag!(status, 5, i, 5)
            for c = 1:3
                # Reuse the raw scatter buffers for the total flux Γ
                # once the last population has been accumulated.
                current === nothing || (current[c][i] = Float64(u[c][i]))
                value = _CH._ion_moment_value(u[c][i], inv, _CUDARNOps())
                _CH._deposition_product_lost(u[c][i], inv, value) && _ch_flag!(status, 5, i, c + 1)
                _ch_supported(value) || _ch_flag!(status, 5, i, c + 1)
                u[c][i] = value
            end
        end
    end
    return nothing
end

struct _CHQuadraticPressure
    amplitude::Float64
    reference::Float64
    power_offset::Int32
end

@inline function _ch_pressure_fraction(value::Float64)
    # For a positive normal Float64 this is the exact decomposition x = f*2^e,
    # with f in [1/2, 1). Both the CPU mirror and the device use these bits.
    bits = reinterpret(UInt64, value)
    fraction = reinterpret(Float64, (bits & 0x000fffffffffffff) | 0x3fe0000000000000)
    power = ((bits >> 52) % Int32) - Int32(1022)
    return fraction, power
end

_ch_pressure_law(closure::_CH.IsothermalElectrons{Float64}) = closure.Te

_ch_pressure_law(closure::_CH.PolytropicElectrons{Float64}) =
    _ch_quadratic_law(closure.pe0, closure.n0)

function _ch_quadratic_law(pe0, n0)
    _ch_zero(pe0) && return _CHQuadraticPressure(pe0, 1.0, Int32(0))
    amplitude, amplitude_power = _ch_pressure_fraction(pe0)
    reference, reference_power = _ch_pressure_fraction(n0)
    return _CHQuadraticPressure(amplitude, reference, amplitude_power - Int32(2) * reference_power)
end

@inline _ch_pressure_fma(::_CH._DefaultScalarOps, a, b, c) = fma(a, b, c)
@inline _ch_pressure_fma(::_CUDARNOps, a, b, c) = CUDA.fma_rn(a, b, c)

@inline function _ch_pressure_result(Te::Union{Float32,Float64}, n, ops)
    value = _CH._isothermal_pressure_value(Te, n, ops)
    return value, _ch_supported(value) && !_CH._deposition_product_lost(Te, n, value)
end

# A positive normal density n and reference n0 give n/n0 = r*2^e
# with 1/2 < r < 2. Split gamma*e into an integer and its FMA
# remainder. Computing a single exp2(gamma*log2(n/n0)) instead loses
# the fractional contribution when the binary powers are far apart.
struct _CXScaledPressure
    amplitude::Float64
    amplitude_power::Int32
    reference::Float64
    reference_power::Int32
    gamma::Float64
end

function _cx_power_law(p)
    a, ae = iszero(p.pe0) ? (Float64(p.pe0), Int32(0)) : _ch_pressure_fraction(Float64(p.pe0))
    b, be = _ch_pressure_fraction(Float64(p.n0))
    return _CXScaledPressure(a, ae, b, be, Float64(p.gamma))
end

@inline function _ch_pressure_result(law::_CXScaledPressure, n::Float64, ops)
    _ch_zero(law.amplitude) && return law.amplitude, true
    a, ae = _ch_pressure_fraction(n)
    r = _CH._scalar_div(ops, a, law.reference)
    residual = _ch_pressure_fma(ops, -r, law.reference, a)
    relative = _CH._scalar_div(ops, residual, a)
    e = Float64(ae - law.reference_power)
    # |e| <= 2045 and 1 < gamma <= 3, including Float32 inputs.
    k = unsafe_trunc(Int32, _CH._scalar_mul(ops, e, law.gamma))
    frac = _ch_pressure_fma(ops, e, law.gamma, -Float64(k))
    power = r^law.gamma
    corrected = _ch_pressure_fma(ops, power, _CH._scalar_mul(ops, law.gamma, relative), power)
    scaled = _CH._scalar_mul(ops, corrected, _CH._scalar_mul(ops, law.amplitude, exp2(frac)))
    value = ldexp(scaled, law.amplitude_power + k)
    return value, _ch_supported(value) && value > 0.0
end

# The intermediate ratio can overflow or underflow Float32 while the
# resulting pressure is normal. Round only the final physical value.
@inline function _ch_pressure_result(
    law::Union{_CHQuadraticPressure,_CXScaledPressure},
    n::Float32,
    ops,
)
    wide, valid = _ch_pressure_result(law, Float64(n), ops)
    value = Float32(wide)
    return value, valid && _ch_supported(value) && (_ch_zero(wide) || !_ch_zero(value))
end

@inline function _ch_pressure_result(law::_CHQuadraticPressure, n::Float64, ops)
    _ch_zero(law.amplitude) && return law.amplitude, true
    density, density_power = _ch_pressure_fraction(n)
    reference = law.reference
    ratio = _CH._scalar_div(ops, density, reference)
    # Mirror the host's first-order ratio correction on bounded mantissas.
    # Only the final binary rescaling materializes the physical pressure.
    residual = _ch_pressure_fma(ops, -ratio, reference, density)
    relative = _CH._scalar_div(ops, _CH._scalar_div(ops, residual, reference), ratio)
    square = _CH._scalar_mul(ops, ratio, ratio)
    adjusted = _ch_pressure_fma(ops, square, _CH._scalar_mul(ops, 2.0, relative), square)
    scaled = _CH._scalar_mul(ops, law.amplitude, adjusted)
    value = ldexp(scaled, law.power_offset + Int32(2) * density_power)
    return value, _ch_supported(value) && value > 0.0
end

function _ch_pressure!(status, pe, ninv, n, law, nfloor, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            if !(_ch_supported(n[i]) && n[i] >= nfloor)
                _ch_flag!(status, 6, i, 1)
                return nothing
            end
            ops = _CUDARNOps()
            pressure, valid = _ch_pressure_result(law, n[i], ops)
            inv = _CH._hybrid_density_inverse(n[i], eltype(n), ops)
            if !valid || !_ch_supported(inv) || inv <= 0
                _ch_flag!(status, 6, i, 1)
                return nothing
            end
            pe[i], ninv[i] = pressure, inv
        end
    end
    return nothing
end

# `friction` is `nothing` or the field of the friction between species.
@inline _ch_lap_components(::Nothing, eta, i) = (zero(eta), zero(eta), zero(eta))
@inline function _ch_lap_components(lap, eta, i)
    @inbounds return length(lap) == 2 ? (zero(eta), lap[1][i], lap[2][i]) :
                     (lap[1][i], lap[2][i], lap[3][i])
end

@inline function _ch_ohm!(status, E, u, B, J, gp, ninv, eta, etaH, lap, friction, count)
    return _ch_ohm!(
        status,
        E,
        u,
        B,
        J,
        gp,
        ninv,
        eta,
        etaH,
        lap,
        friction,
        nothing,
        Val(false),
        count,
    )
end

# A weak Hall or Ohmic term can disappear before two larger terms
# cancel. Sum the rounded products once more as an expansion when
# either the force or the total field loses at least three bits.
@inline function _cx_sum_terms(::Type{T}, terms) where {T}
    total = 0.0
    for term in terms
        total = CUDA.add_rn(total, term)
    end
    return T(total)
end

@inline function _cx_ohm_sums(v::T, v1, v2, b1, b2, j1, j2, q, grad, ohmic, hyper, extra) where {T}
    m1, m2 = CUDA.mul_rn(v1, b2), CUDA.mul_rn(v2, b1)
    h1, h2 = CUDA.mul_rn(j1, b2), CUDA.mul_rn(j2, b1)
    cross, cross_tail = _cx_two_sum(h1, -h2)
    hall = CUDA.mul_rn(cross, q)
    pressure = CUDA.mul_rn(grad, q)
    e = CUDA.sub_rn(CUDA.add_rn(v, ohmic), hyper)
    peak = max(abs(m1), abs(m2), abs(hall), abs(pressure))
    force_lost = abs(v) < CUDA.mul_rn(T(0.125), peak)
    full_peak = max(peak, abs(ohmic), abs(hyper))
    if extra !== nothing
        e = CUDA.add_rn(e, extra)
        full_peak = max(full_peak, abs(extra))
    end
    total_lost = abs(e) < CUDA.mul_rn(T(0.125), full_peak)
    force_lost || total_lost || return v, e
    pair = _cx_expand((-Float64(m1),), Float64(m2))
    # Keep both products of J × B on the same footing as those of u × B.
    # For n = 1, u = J and zero pressure the ideal field vanishes.
    hall_pair = _cx_expand(_cx_expand(pair, Float64(hall)), Float64(CUDA.mul_rn(cross_tail, q)))
    ideal = _cx_expand(hall_pair, -Float64(pressure))
    force = force_lost ? _cx_sum_terms(T, ideal) : v
    full = _cx_expand(_cx_expand(ideal, Float64(ohmic)), -Float64(hyper))
    extra === nothing && return force, _cx_sum_terms(T, full)
    return force, _cx_sum_terms(T, _cx_expand(full, Float64(extra)))
end

# The split field carries the full electric field for Faraday and a
# separate ideal field for the ion push. Earlier policies keep their
# original order of operations, including the species-specific drag.
function _ch_ohm!(
    status,
    E,
    u,
    B,
    J,
    gp,
    ninv,
    eta,
    etaH,
    lap,
    friction,
    force,
    ::Val{Split},
    count,
) where {Split}
    coefficient = Split ? zero(eta) : eta
    hyper_coefficient = Split ? zero(etaH) : etaH
    i = _ch_index()
    if i <= count
        @inbounds begin
            b = (B[1][i], B[2][i], B[3][i])
            v = (u[1][i], u[2][i], u[3][i])
            j = (J[1][i], J[2][i], J[3][i])
            drag =
                Split || friction === nothing ? j :
                ntuple(c -> _CH._scalar_add(_CUDARNOps(), j[c], friction[c][i]), Val(3))
            inv = ninv[i]
            lap_x, lap_y, lap_z = _ch_lap_components(lap, eta, i)
            r1 = _CH._ohm_scalar_native(
                v[2],
                v[3],
                b[2],
                b[3],
                j[2],
                j[3],
                inv,
                coefficient,
                drag[1],
                hyper_coefficient,
                Split ? zero(etaH) : lap_x,
                gp[1][i],
                _CUDARNOps(),
            )
            r2 = _CH._ohm_scalar_native(
                v[3],
                v[1],
                b[3],
                b[1],
                j[3],
                j[1],
                inv,
                coefficient,
                drag[2],
                hyper_coefficient,
                Split ? zero(etaH) : lap_y,
                length(gp) >= 2 ? gp[2][i] : nothing,
                _CUDARNOps(),
            )
            r3 = _CH._ohm_scalar_native(
                v[1],
                v[2],
                b[1],
                b[2],
                j[1],
                j[2],
                inv,
                coefficient,
                drag[3],
                hyper_coefficient,
                Split ? zero(etaH) : lap_z,
                length(gp) == 3 ? gp[3][i] : nothing,
                _CUDARNOps(),
            )
            for (c, r) in enumerate((r1, r2, r3))
                r.needs_completion && _ch_flag!(status, 6, i, c)
                value = r.value
                if Split
                    a, d = c == 3 ? 1 : c + 1, c == 1 ? 3 : c - 1
                    grad = c <= length(gp) ? gp[c][i] : zero(inv)
                    l = (lap_x, lap_y, lap_z)[c]
                    ohmic, hyper = CUDA.mul_rn(eta, j[c]), CUDA.mul_rn(etaH, l)
                    extra = friction === nothing ? nothing : CUDA.mul_rn(eta, friction[c][i])
                    if friction !== nothing &&
                       _CH._ohm_product_needs_completion(eta, friction[c][i], extra)
                        _ch_flag!(status, 6, i, c)
                    end
                    ideal, value = _cx_ohm_sums(
                        value,
                        v[a],
                        v[d],
                        b[a],
                        b[d],
                        j[a],
                        j[d],
                        inv,
                        grad,
                        ohmic,
                        hyper,
                        extra,
                    )
                    !_CH._ohm_product_needs_completion(eta, j[c], ohmic) &&
                        !_CH._ohm_product_needs_completion(etaH, l, hyper) &&
                        _ch_supported(ideal) || _ch_flag!(status, 6, i, c)
                    force === nothing || (force[c][i] = ideal)
                end
                _ch_supported(value) || _ch_flag!(status, 6, i, c)
                E[c][i] = value
            end
        end
    end
    return nothing
end

# A species can cancel nearly all of the ideal field. In that case even
# one rounding of the ideal sum can erase the remaining pressure or Hall
# force. Keep its five products and up to two words per drag term.
@noinline function _ch_cancelled_species_force(source, i, c, eta, drag, base)
    ideal = _cx_ideal_terms(x -> (@inbounds x[i]), source, c)
    # The largest drag product alone could exceed the Float64 range
    # even though the ordinary fused sum is finite.
    scale = abs(base) > floatmax(Float64) / 2 ? 0.5 : 1.0
    factor = CUDA.mul_rn(Float64(eta), scale)
    words = ntuple(_ -> 0.0, Val(15))
    n = 0
    @inbounds for k = 1:5
        product = CUDA.mul_rn(factor, drag[k])
        tail = CUDA.fma_rn(factor, drag[k], -product)
        for term in (CUDA.mul_rn(Float64(ideal[k]), scale), product, tail)
            iszero(term) && continue
            for j = 1:n
                term, low = _cx_two_sum(words[j], term)
                words = Base.setindex(words, low, j)
            end
            n += 1
            words = Base.setindex(words, term, n)
        end
    end
    return CUDA.div_rn(_cx_sum_terms(Float64, words), scale)
end

# Form J - a*J + G - w as an expansion. A near-unit share requires
# the product residual. A tiny share matters if the ideal field cancels
# eta*J. Apply eta to the largest word with the ideal field first.
function _ch_species_force!(status, out, ideal, source, eta, field, part, slip, count)
    i = _ch_index()
    J = source[3]
    if i <= count
        @inbounds for c = 1:3
            j, a = J[c][i], part[i]
            g, w = field[c][i], slip[c][i]
            weighted = CUDA.mul_rn(Float64(a), Float64(j))
            tail = CUDA.fma_rn(-Float64(a), Float64(j), weighted)
            pair = _cx_expand((Float64(j),), -weighted)
            current = _cx_expand(pair, tail)
            terms = _cx_expand(_cx_expand(current, Float64(g)), -Float64(w))
            base = Float64(ideal[c][i])
            total = base
            for k = 5:-1:1
                total = CUDA.fma_rn(Float64(eta), terms[k], total)
            end
            if abs(total) < CUDA.mul_rn(0.125, abs(base))
                total = _ch_cancelled_species_force(source, i, c, eta, terms, base)
            end
            T = typeof(eta)
            value, aj = T(total), T(weighted)
            !_CH._ohm_product_needs_completion(a, j, aj) &&
                !_CH._ohm_product_needs_completion(eta, aj, CUDA.mul_rn(eta, aj)) &&
                !_CH._ohm_product_needs_completion(eta, w, CUDA.mul_rn(eta, w)) &&
                (iszero(total) || !iszero(value)) &&
                _ch_supported(value) || _ch_flag!(status, 6, i, c)
            out[c][i] = value
        end
    end
    return nothing
end

# E - (eta*(part*J + slip) - etaH*lap(J)); an ideal model has no such kernel and Jx is zero in D1.
# `part` and `slip` are `nothing` for ions that move together, which have part = 1 and slip = 0.
function _ch_remove_resistance!(status, out, E, J, eta, etaH, lap, part, slip, count)
    i = _ch_index()
    if i <= count
        ops = _CUDARNOps()
        @inbounds begin
            hyper = _ch_lap_components(lap, eta, i)
            for c = 1:3
                drag = J[c][i]
                if part !== nothing
                    weighted = _CH._scalar_mul(ops, part[i], drag)
                    _ch_supported(weighted) &&
                        !_CH._deposition_product_lost(part[i], drag, weighted) ||
                        _ch_flag!(status, 6, i, c)
                    drag = _CH._scalar_add(ops, weighted, slip[c][i])
                    _ch_supported(drag) || _ch_flag!(status, 6, i, c)
                end
                ohmic = _CH._scalar_mul(ops, eta, drag)
                hyperdrag = _CH._scalar_mul(ops, etaH, hyper[c])
                _ch_supported(ohmic) &&
                    !_CH._deposition_product_lost(eta, drag, ohmic) &&
                    _ch_supported(hyperdrag) &&
                    !_CH._deposition_product_lost(etaH, hyper[c], hyperdrag) ||
                    _ch_flag!(status, 6, i, c)
                resistive = _CH._scalar_sub(ops, ohmic, hyperdrag)
                value = _CH._scalar_sub(ops, E[c][i], resistive)
                _ch_supported(value) || _ch_flag!(status, 6, i, c)
                out[c][i] = value
            end
        end
    end
    return nothing
end

function _ch_negate!(status, vector, count)
    i = _ch_index()
    if i <= count
        @inbounds for c = 1:3
            vector[c][i] = -vector[c][i] # Exact unary sign of canonical _faraday_negate!.
        end
    end
    return nothing
end

# A cancellation between nonzero RK rates can make the native sum
# inconclusive, including for a nominally stationary field component.
# Reuse the host error-free combination without its arbitrary-precision
# fallback. A doubtful final rounding must still reject the whole step.
@inline function _ch_affine_candidate(op, start, rates)
    r = _CH._rk4_affine_native(op, start, rates..., _CUDARNOps())
    r.resolved && return r
    weights = length(rates) == 1 ? (1,) : (1, 2, 2, 1)
    value, resolved = _CH._rk4_affine_certified(op, start, rates, weights)
    return (; value, resolved)
end

function _ch_affine!(status, out, initial, rates, op, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            axial = ndims(initial[1]) == 1
            axial && (out[1][i] = initial[1][i]) # Preserve constant Bx bits in D1.
            for c = (axial ? 2 : 1):3
                values = map(a -> a[c][i], rates)
                r = _ch_affine_candidate(op, initial[c][i], values)
                r.resolved && _ch_supported(r.value) || _ch_flag!(status, 7, i, c)
                out[c][i] = r.value
            end
        end
    end
    return nothing
end

function _ch_fft_copy!(status, out, field, scale, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            value = field[i]
            scaled = isone(scale) ? value : CUDA.div_rn(value, scale)
            if !isfinite(value) || _CH.SpectralOperators._fft_input_loses_nonzero(value, scaled)
                _ch_flag!(status, 8, i, 1)
            end
            out[i] = complex(scaled)
        end
    end
    return nothing
end

# Check the symbol before adding signed curl or divergence terms. A
# legitimate cancellation (including an inactive axis) may produce zero,
# but losing a nonzero derivative can suppress a normal pressure rate.
@inline function _ch_derivative(status, hat, ik, i, component)
    term = _CH.SpectralOperators._ik_store_value(hat, ik)
    k = imag(ik)
    if !_ch_supported(real(term)) ||
       !_ch_supported(imag(term)) ||
       _CH._deposition_product_lost(imag(hat), k, real(term)) ||
       _CH._deposition_product_lost(real(hat), k, imag(term))
        _ch_flag!(status, 8, i, component)
    end
    return term
end

function _ch_fft_mode!(status, out, hat, ik, sign, accumulate, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            input = accumulate ? sign * hat[i] : hat[i]
            term = _ch_derivative(status, input, ik[i], i, 2)
            value = accumulate ? out[i] + term : term
            isfinite(value) || _ch_flag!(status, 8, i, 2)
            out[i] = value
        end
    end
    return nothing
end

@inline function _ch_laplacian_component(status, x, k, i, component)
    once = CUDA.mul_rn(x, k)
    twice = CUDA.mul_rn(once, k)
    lost = !_ch_zero(x) && !_ch_zero(k) && (_ch_zero(once) || _ch_zero(twice))
    if !_ch_supported(x) || !_ch_supported(once) || !_ch_supported(twice) || lost
        _ch_flag!(status, 8, i, component)
    end
    return CUDA.sub_rn(zero(twice), twice)
end

function _ch_fft_laplacian_modes!(status, out, hat, full, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            value, k = hat[i], full[i]
            # Match the serial ordered multiplication without forming k².
            re = _ch_laplacian_component(status, real(value), k, i, 1)
            im = _ch_laplacian_component(status, imag(value), k, i, 2)
            out[i] = ComplexF64(re, im)
        end
    end
    return nothing
end

function _ch_same_ohm_fields!(status, actual_E, actual_J, saved_E, saved_J, count)
    i = _ch_index()
    if i <= count
        @inbounds for c = 1:3
            if !isequal(actual_E[c][i], saved_E[c][i]) || !isequal(actual_J[c][i], saved_J[c][i])
                _ch_flag!(status, 6, i, c)
            end
        end
    end
    return nothing
end

function _ch_fft_store!(status, out, transformed, normalization, scale, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            # Match ScaledPlan: normalize the complex inverse first, then take real.
            isfinite(transformed[i]) || _ch_flag!(status, 8, i, 3)
            value = real(transformed[i] * normalization)
            if !_ch_supported(value) ||
               _CH.SpectralOperators._fft_input_loses_nonzero(real(transformed[i]), value)
                _ch_flag!(status, 8, i, 3)
            end
            restored = isone(scale) ? value : CUDA.mul_rn(value, scale)
            _ch_supported(restored) || _ch_flag!(status, 8, i, 3)
            out[i] = restored
        end
    end
    return nothing
end
