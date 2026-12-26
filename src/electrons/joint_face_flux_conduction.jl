function _face_conduction_decay(
    c::JointFaceFluxLimitedConductingElectrons,
    nmin,
    g::FourierGrid{D,T},
) where {D,T}
    # At either warm endpoint m <= 2Θ and each normalized gradient is
    # bounded by 2/dx. A cell touches four half samples per active axis.
    inverse_length = sum(dx -> inv(_exact_rational(dx)), g.dx)
    return 8 *
           _face_conduction_gamma_minus_one(c, T) *
           _exact_rational(c.κ_parallel) *
           inverse_length^2 / _exact_rational(nmin)
end

@inline function _joint_face_neighbor(I, axis, orientation, n)
    position = I[axis] + orientation
    wrapped = position < 1 ? n[axis] : position > n[axis] ? 1 : position
    return CartesianIndex(Base.setindex(Tuple(I), wrapped, axis))
end

@inline _joint_temperature_scale(temperature, ::Nothing, ::Type{T}) where {T} = one(_HeatFluxQ)
function _joint_temperature_scale(temperature, reference, ::Type{T}) where {T}
    temperature >= reference && return one(_HeatFluxQ)
    iszero(temperature) && return zero(_HeatFluxQ)
    ratio = temperature / reference
    return _face_short(ratio^2 * _scaled_positive_rational_root(T, ratio, RoundDown))
end

function _joint_sample!(
    samples,
    outgoing,
    temperature,
    magnetic,
    inverse_spacing,
    parallel,
    contrast,
    field_scale_squared,
    reference,
    ::Type{T},
) where {T}
    count = size(temperature)
    dimensions = Val(length(count))
    Q = _exact_rational
    z = zero(_HeatFluxQ)
    for I in CartesianIndices(temperature)
        center = temperature[I]
        factor = _joint_temperature_scale(center, reference, T)
        field = iszero(contrast) ? (z, z, z) : map(a -> Q(a[I]), magnetic)
        norm_squared = sum(abs2, field)
        # In a strong transverse field the two terms in the isotropic part
        # can agree to more than 128 bits. Round only after subtracting.
        ratio = iszero(norm_squared) ? z : contrast / (norm_squared + field_scale_squared)
        base = _face_short(parallel - ratio * norm_squared)
        anisotropy = _face_short(ratio)
        for (sample, orientation) in zip(samples, (-1, 1))
            nodes = ntuple(d -> _joint_face_neighbor(I, d, orientation, count), dimensions)
            neighbors = map(J -> temperature[J], nodes)
            weights = map(neighbors) do other
                iszero(center) || iszero(other) ? z : _face_short(2 * center * other / (center + other))
            end
            gradient = ntuple(dimensions) do d
                other = neighbors[d]
                iszero(weights[d]) || count[d] == 1 ? z :
                _face_short(
                    (2 * orientation) * (other - center) * inverse_spacing[d] / (center + other),
                )
            end
            projection = iszero(anisotropy) ? z : sum(d -> field[d] * gradient[d], 1:length(count))
            for d in eachindex(sample)
                J = nodes[d]
                other = neighbors[d]
                flux = if count[d] == 1
                    z
                elseif iszero(weights[d])
                    # A zero-temperature endpoint cannot define -1/Θ.
                    # Its separate diagonal pair transports heat into the cold cell.
                    conductivity = base + anisotropy * field[d]^2
                    hot_factor = _joint_temperature_scale(max(center, other), reference, T)
                    hot_factor * conductivity * inverse_spacing[d] * (other - center) / 2
                else
                    factor *
                    orientation *
                    weights[d] *
                    (base * gradient[d] + anisotropy * field[d] * projection) / 2
                end
                flux = _face_short(flux)
                sample[d][I] = flux
                if !iszero(flux)
                    donor = flux > 0 ? J : I
                    outgoing[d][donor] += abs(flux)
                end
            end
        end
    end
    return nothing
end

function _joint_limit_samples!(
    limiter,
    outgoing,
    pressure,
    temperature,
    inverse_spacing,
    cap_coefficient,
    scale,
    ::Type{T},
) where {T}
    for I in CartesianIndices(pressure)
        demand_squared = sum(a -> abs2(a[I]), outgoing)
        if iszero(demand_squared)
            limiter[I] = one(_HeatFluxQ)
            continue
        end
        p = _face_exact(pressure[I])
        p > 0 || error("a cold cell cannot donate joint conductive flux")
        cap_squared = cap_coefficient * p^2 * temperature[I]
        cap = _scaled_positive_rational_root(T, cap_squared, RoundDown)
        demand = _scaled_positive_rational_root(T, demand_squared, RoundUp)
        drain = scale * sum(d -> outgoing[d][I] * inverse_spacing[d], eachindex(outgoing))
        # The caps have few digits. A drain sums many fluxes, so its quotient is shortened.
        share, room = cap / (cap + demand), p / (2 * drain)
        limiter[I] = share <= room ? share : _face_short(room)
    end
    return nothing
end

function _joint_apply_samples!(out, samples, limiter, outgoing, inverse_spacing, scale)
    count = size(out)
    for (sample, orientation) in zip(samples, (-1, 1)), I in CartesianIndices(out)
        factor = one(_HeatFluxQ)
        for d in eachindex(sample)
            flux = sample[d][I]
            iszero(flux) && continue
            donor = flux > 0 ? _joint_face_neighbor(I, d, orientation, count) : I
            factor = min(factor, limiter[donor])
        end
        for d in eachindex(sample)
            flux = factor * sample[d][I]
            iszero(flux) && continue
            J = _joint_face_neighbor(I, d, orientation, count)
            donor = flux > 0 ? J : I
            # The diagnosed ratio stays exact. The transferred flux is this one rounded down.
            outgoing[d][donor] += abs(flux)
            transfer = scale * inverse_spacing[d] * _face_short(flux)
            out[I] += transfer
            out[J] -= transfer
        end
    end
    return nothing
end

function _joint_entropy_balance!(out, input, density)
    all(p -> !iszero(p), input) || return one(_HeatFluxQ)
    linear = quadratic = magnitude = zero(_HeatFluxQ)
    for i in eachindex(out, input, density)
        p = _face_exact(input[i])
        relative = _face_short((out[i] - p) / p)
        n = _exact_rational(density[i])
        linear += n * relative
        quadratic += n * relative^2
        magnitude += n * abs(relative)
    end
    # Far above the rounding to 128 bits and far below the entropy of any stored difference.
    slack = _exact_binary_scale(magnitude, -110)
    linear >= -slack || error("joint conduction instantaneous entropy is negative")
    linear - slack >= quadratic + slack && return one(_HeatFluxQ)
    # For r >= -1/2, log(1+r) >= r-r². Applying the same factor to all
    # transfers preserves conservation and reduces the realized donor cap.
    factor = _face_short(max(linear - slack, zero(slack)) / (quadratic + slack))
    for i in eachindex(out, input)
        p = _face_exact(input[i])
        out[i] = p + factor * (out[i] - p)
    end
    return factor
end

function _face_conduction_euler!(
    out,
    input,
    density,
    work,
    spacing,
    c::JointFaceFluxLimitedConductingElectrons,
    magnetic,
    cap_coefficient,
    scale,
    ::Type{T},
) where {T}
    Q = _exact_rational
    w = work.joint
    temperature = work.temperature
    for i in eachindex(out, input, density)
        p = _face_exact(input[i])
        out[i] = p
        temperature[i] = _face_short(p / Q(density[i]))
    end
    inverse_spacing = map(inv, spacing)
    parallel = Q(c.κ_parallel)
    reference = c.reference_temperature === nothing ? nothing : Q(c.reference_temperature)
    z = zero(_HeatFluxQ)
    foreach(a -> fill!(a, z), w.outgoing)
    _joint_sample!(
        w.samples,
        w.outgoing,
        temperature,
        magnetic,
        inverse_spacing,
        parallel,
        parallel - Q(c.κ_perpendicular),
        Q(c.magnetic_scale)^2,
        reference,
        T,
    )
    _joint_limit_samples!(
        w.limiter,
        w.outgoing,
        input,
        temperature,
        inverse_spacing,
        cap_coefficient,
        scale,
        T,
    )
    foreach(a -> fill!(a, z), w.outgoing)
    _joint_apply_samples!(out, w.samples, w.limiter, w.outgoing, inverse_spacing, scale)
    peak = z
    for I in CartesianIndices(input)
        p = _face_exact(input[I])
        2 * out[I] >= p || error("joint conduction exceeded its available pressure")
        outgoing_squared = sum(a -> abs2(a[I]), w.outgoing)
        iszero(outgoing_squared) && continue
        fraction = outgoing_squared / (cap_coefficient * p^2 * temperature[I])
        fraction < 1 || error("joint conductive flux exceeded its donor cap")
        peak = max(peak, fraction)
    end
    entropy_factor = _joint_entropy_balance!(out, input, density)
    return peak * entropy_factor^2
end
