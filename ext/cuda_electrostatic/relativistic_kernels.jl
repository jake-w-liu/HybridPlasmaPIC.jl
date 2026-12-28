const _CESR_METRICS = 6

@inline _cesr_exponent(x) = Int32((_ch_bits(x) >> 52) & UInt64(0x7ff)) - Int32(1023)
@inline function _cesr_square_words(x)
    square = CUDA.mul_rn(x, x)
    return square, CUDA.fma_rn(x, x, -square)
end

# Signed product with one positive divisor. Normal factors are scaled
# by powers of two before multiplication so only the result needs to
# fit the admitted Float64 range.
@inline function _cesr_product(values, divisor)
    all(_ch_supported, values) && _ch_supported(divisor) && divisor > 0 || return (0.0, false)
    any(_ch_zero, values) && return (0.0, true)
    power = -_cesr_exponent(divisor)
    mantissa = CUDA.div_rn(1.0, ldexp(divisor, power))
    for x in values
        e = _cesr_exponent(x)
        power += e
        mantissa = CUDA.mul_rn(mantissa, ldexp(x, -e))
    end
    value = ldexp(mantissa, power)
    return value, _ch_supported(value) && !_ch_zero(value)
end

@inline function _cesr_gap(v, c)
    all(_ch_supported, v) && max(abs(v[1]), abs(v[2]), abs(v[3])) < c || return (0.0, 0.0, false)
    e = _cesr_exponent(c)
    light = ldexp(c, -e)
    scaled = map(x -> ldexp(x, -e), v)
    # Above this cutoff all retained squares and their FMA tails have
    # representable exponent room. For smaller components, subtract an
    # outward upper bound from the certified expansion sum.
    keep = map(x -> abs(x) >= 0x1p-450, scaled)
    x, y, z = ntuple(i -> keep[i] ? _cesr_square_words(scaled[i]) : (0.0, 0.0), 3)
    light2 = _cesr_square_words(light)
    terms = (light2..., -x[1], -x[2], -y[1], -y[2], -z[1], -z[2])
    expansion = _CH._eft_expansion(terms)
    gap, lower = 0.0, 0.0
    for word in expansion
        gap = CUDA.add_rn(gap, word)
        lower = CUDA.add_rm(lower, word)
    end
    if any(i -> !keep[i] && !_ch_zero(v[i]), 1:3)
        lower = CUDA.sub_rm(lower, 3 * 0x1p-900)
    end
    return light, gap, lower > 0 && _ch_supported(gap) && gap > 0
end

@inline function _cesr_subluminal(v, c)
    all(_ch_supported, v) && max(abs(v[1]), abs(v[2]), abs(v[3])) < c || return false
    x, y, z = map(t -> CUDA.div_rp(abs(t), c), v)
    upper = CUDA.fma_rp(x, x, CUDA.fma_rp(y, y, CUDA.mul_rp(z, z)))
    return upper < 1.0 || last(_cesr_gap(v, c))
end

@inline function _cesr_scaled_shell(u, c, scale)
    x, y, z = map(t -> CUDA.div_rn(t, scale), u)
    d = CUDA.div_rn(c, scale)
    return sqrt(CUDA.fma_rn(x, x, CUDA.fma_rn(y, y, CUDA.fma_rn(z, z, CUDA.mul_rn(d, d)))))
end

@inline function _cesr_velocity(u, c)
    all(_ch_supported, u) || return ((0.0, 0.0, 0.0), false)
    scale = max(c, abs(u[1]), abs(u[2]), abs(u[3]))
    shell = _cesr_scaled_shell(u, c, scale)
    ratio = CUDA.div_rn(c, shell)
    results = map(u) do a
        if iszero(a)
            return (a, true)
        elseif scale == c
            v = CUDA.div_rn(a, shell)
            return v, _ch_supported(v) && !_ch_zero(v)
        end
        if _ch_supported(ratio) && !_ch_zero(ratio)
            return _cesr_product((a, ratio), scale)
        end
        mantissa = CUDA.div_rn(ldexp(c, -_cesr_exponent(c)), shell)
        a_mantissa = ldexp(a, -_cesr_exponent(a))
        den = ldexp(scale, -_cesr_exponent(scale))
        v = ldexp(
            CUDA.div_rn(CUDA.mul_rn(a_mantissa, mantissa), den),
            _cesr_exponent(a) + _cesr_exponent(c) - _cesr_exponent(scale),
        )
        return v, _ch_supported(v) && !_ch_zero(v)
    end
    # Keep the tuple distinct from each scalar v local to the map above.
    # Sharing that binding would capture a Core.Box in the CUDA kernel.
    velocity = map(first, results)
    return velocity, all(last, results) && _cesr_subluminal(velocity, c)
end

@inline function _cesr_kinetic(u, weight, mass, c)
    peak = max(abs(u[1]), abs(u[2]), abs(u[3]))
    iszero(peak) && return (0.0, true)
    scale = max(c, peak)
    shell = _cesr_scaled_shell(u, c, scale)
    x, y, z = map(t -> CUDA.div_rn(t, peak), u)
    direction2 = CUDA.fma_rn(x, x, CUDA.fma_rn(y, y, CUDA.mul_rn(z, z)))
    # Rationalize the mass shell instead of subtracting nearly equal
    # rest and total energies.
    factor = CUDA.div_rn(direction2, CUDA.add_rn(shell, CUDA.div_rn(c, scale)))
    return _cesr_product((mass, weight, c, peak, peak, factor), scale)
end

@inline function _cesr_particle_work(before, after, y, z, weight, mass, c)
    before == after && return (0.0, true)
    # ΔK = m w c (u₁ - u₀) (u₁ + u₀) / (R₁ + R₀), for
    # R = sqrt(c² + |u|²) and the same transverse proper momentum.
    axial = max(abs(before), abs(after))
    scale = max(c, axial, abs(y), abs(z))
    r0, r1 =
        _cesr_scaled_shell((before, y, z), c, scale), _cesr_scaled_shell((after, y, z), c, scale)
    sum_axial = CUDA.add_rn(CUDA.div_rn(before, axial), CUDA.div_rn(after, axial))
    if abs(sum_axial) <= sqrt(eps(Float64))
        # Near reversal, dividing first can lose over half the bits
        # of the work. The opposite velocities are within a factor of
        # two, so adding them before scaling is exact by Sterbenz.
        sum_axial = CUDA.div_rn(CUDA.add_rn(before, after), axial)
    end
    factor = CUDA.div_rn(sum_axial, CUDA.add_rn(r0, r1))
    difference = CUDA.sub_rn(after, before)
    return _cesr_product((mass, weight, difference, c, axial, factor), scale)
end

@inline function _cesr_particle_metrics!(bins, u, weight, mass, c)
    kinetic, valid = _cesr_kinetic(u, weight, mass, c)
    valid || return false
    _cyp_bin_add!(bins, _CESR_METRICS, 1, kinetic)
    for d = 1:3
        momentum, resolved = _cesr_product((mass, weight, u[d]), 1.0)
        resolved || return false
        _cyp_bin_add!(bins, _CESR_METRICS, 3 + d, momentum)
    end
    return true
end

function _cesr_seed!(status, proper, physical, input, weight, mass, c, bins, count)
    p = _ch_index()
    if p <= count
        @inbounds v = (input[1][p], input[2][p], input[3][p])
        light, gap, subluminal = _cesr_gap(v, c)
        if !subluminal
            _ch_flag!(status, 4, p, 1)
            return nothing
        end
        gamma = max(1.0, CUDA.div_rn(light, sqrt(gap)))
        u = map(x -> CUDA.mul_rn(x, gamma), v)
        velocity, valid = _cesr_velocity(u, c)
        @inbounds w = weight[p]
        if !(valid && _cesr_particle_metrics!(bins, u, w, mass, c))
            _ch_flag!(status, 4, p, 2)
            return nothing
        end
        @inbounds for d = 1:3
            proper[d][p], physical[d][p] = u[d], velocity[d]
        end
    end
    return nothing
end

function _cesr_phase_values!(status, proper, physical, c, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            u = (proper[1][p], proper[2][p], proper[3][p])
            v = (physical[1][p], physical[2][p], physical[3][p])
        end
        expected, valid = _cesr_velocity(u, c)
        valid && isequal(v, expected) || _ch_flag!(status, 4, p, 3)
    end
    return nothing
end

function _cesr_drift!(
    status,
    next_x,
    next_u,
    x,
    u,
    weight,
    E,
    shape,
    cfg,
    kick,
    mass,
    c,
    bins,
    count,
)
    p = _ch_index()
    if p <= count
        L, dx, n, h = cfg
        @inbounds x0, first, y, z, w = x[p], u[1][p], u[2][p], u[3][p], weight[p]
        mid, resolved = _ces_velocity(first, E, x0, kick, L, dx, n, shape)
        velocity, valid = _cesr_velocity((mid, y, z), c)
        displacement, step_ok = _cesr_product((h, velocity[1]), 1.0)
        endpoint = _ch_drift_position(x0, velocity[1], h, L, displacement)
        if isinf(endpoint) && displacement > 0.0
            endpoint = CUDA.sub_rn(x0, CUDA.sub_rn(L, displacement))
        end
        work, work_ok = _cesr_particle_work(first, mid, y, z, w, mass, c)
        if !(resolved && valid && step_ok && _ch_supported(endpoint) && work_ok)
            _ch_flag!(status, 4, p, 4)
            return nothing
        end
        wrapped = _CH._periodic_coordinate(endpoint, 0.0, L, L)
        if !(_ch_supported(wrapped) && 0 <= wrapped < L)
            _ch_flag!(status, 4, p, 5)
            return nothing
        end
        @inbounds begin
            next_x[p] = wrapped
            next_u[1][p], next_u[2][p], next_u[3][p] = mid, y, z
        end
        _cyp_bin_add!(bins, _CESR_METRICS, 3, work)
    end
    return nothing
end

function _cesr_finish!(status, v, u, x, weight, E, shape, grid, kick, mass, c, bins, count)
    p = _ch_index()
    if p <= count
        L, dx, n = grid
        @inbounds x1, mid, y, z, w = x[p], u[1][p], u[2][p], u[3][p], weight[p]
        closing, resolved = _ces_velocity(mid, E, x1, kick, L, dx, n, shape)
        final = (closing, y, z)
        velocity, valid = _cesr_velocity(final, c)
        work, work_ok = _cesr_particle_work(mid, closing, y, z, w, mass, c)
        if !(resolved && valid && work_ok && _cesr_particle_metrics!(bins, final, w, mass, c))
            _ch_flag!(status, 4, p, 6)
            return nothing
        end
        @inbounds begin
            u[1][p] = closing
            v[1][p], v[2][p], v[3][p] = velocity
        end
        _cyp_bin_add!(bins, _CESR_METRICS, 3, work)
    end
    return nothing
end

function _cesr_field_metrics!(status, bins, E, dx, count)
    i = _ch_index()
    if i <= count
        @inbounds e = E[i]
        value, valid = _cesr_product((0.5, dx, e, e), 1.0)
        if valid
            _cyp_bin_add!(bins, _CESR_METRICS, 2, value)
        else
            _ch_flag!(status, 4, i, 7)
        end
    end
    return nothing
end

function _cesr_opening_metrics!(status, bins, u, weight, mass, c, count)
    p = _ch_index()
    if p <= count
        @inbounds values, w = (u[1][p], u[2][p], u[3][p]), weight[p]
        _cesr_particle_metrics!(bins, values, w, mass, c) || _ch_flag!(status, 4, p, 8)
    end
    return nothing
end

function _cesr_background!(status, bins, background, count)
    i = _ch_index()
    if i <= count
        _cyp_bin_add!(bins, count, i, background)
    end
    return nothing
end

function _cesr_charge!(status, bins, x, weight, q, L, dx, n, shape, count)
    p = _ch_index()
    if p <= count
        @inbounds stencil, valid = _ces_stencil(shape, x[p], L, dx, n)
        @inbounds w = weight[p]
        density, resolved = _cesr_product((q, w), dx)
        if !(valid && resolved)
            _ch_flag!(status, 5, p, 1)
            return nothing
        end
        base, weights = stencil
        for k in eachindex(weights)
            coefficient = weights[k]
            value = CUDA.mul_rn(density, coefficient)
            if !(
                _ch_supported(coefficient) &&
                _ch_supported(value) &&
                !_CH._deposition_product_lost(density, coefficient, value)
            )
                _ch_flag!(status, 5, p, 2)
                return nothing
            end
            _cyp_bin_add!(bins, n, _CH._wrapped_cell(base + k - 1, n), value)
        end
    end
    return nothing
end
