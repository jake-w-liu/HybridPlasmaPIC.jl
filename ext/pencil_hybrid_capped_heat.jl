# The thermal symbol uses the same odd and real Nyquist operators as the
# serial closure. A dyadic normalization preserves their stored wave numbers.
const _PENCIL_CAPPED_HEAT_POLICY = :staged_odd_nyquist_harmonic_cap_prepared_global_mean_v1

struct _PencilCappedHeat{T,A}
    wave_scale::_PencilPressureQ
    bound::_PencilPressureQ
    odd::NTuple{3,Vector{Complex{T}}}
    nyquist::NTuple{3,T}
    channels::NTuple{6,Bool}
    quotient::A
    flux::NTuple{6,A}
    remaining::A
    source::A
end

function _pencil_heat_dyadic_scale(value::_PencilPressureQ)
    iszero(value) && return one(_PencilPressureQ)
    exponent = ndigits(numerator(value); base = 2) - ndigits(denominator(value); base = 2)
    return HybridPlasmaPIC._exact_binary_scale(one(_PencilPressureQ), exponent)
end

function _pencil_capped_heat(g::DistributedFourierGrid{T}, closure) where {T}
    κ = HybridPlasmaPIC._electron_conductivity(closure, T)
    iszero(κ) && return nothing
    Q = HybridPlasmaPIC._exact_rational
    wave_scale = _pencil_heat_dyadic_scale(Q(maximum(axis -> maximum(abs, axis), g.kfull)))
    function multiplier(k)
        value = _pencil_aligned_store(T, Q(k) / wave_scale)
        Q(value) * wave_scale == Q(k) ||
            throw(ArgumentError("distributed capped conduction cannot preserve a Fourier symbol"))
        return value
    end
    odd = map(axis -> map(k -> complex(zero(T), multiplier(k)), axis), g.kvec)
    nyquist = ntuple(Val(3)) do d
        iseven(g.n[d]) ? multiplier(abs(g.kfull[d][g.n[d]÷2+1])) : zero(T)
    end
    channels = (map(axis -> any(!iszero, axis), odd)..., map(!iszero, nyquist)...)
    gain = sum(d -> max(Q(maximum(abs ∘ imag, odd[d]))^2, Q(nyquist[d])^2), 1:3)
    bound = Q(κ) * wave_scale^2 * gain
    owned() = similar(parent(g.staging), _PencilPressureQ)
    return _PencilCappedHeat(
        wave_scale,
        bound,
        odd,
        nyquist,
        channels,
        owned(),
        ntuple(_ -> owned(), Val(6)),
        owned(),
        owned(),
    )
end

function _pencil_capped_channel!(
    scratch,
    modes,
    heat,
    c,
    g::DistributedFourierGrid{T},
    context,
) where {T}
    if c <= 3
        dst, src = map(PencilArrays.global_view, (g.spectral, modes))
        _pencil_aligned_odd_modes!(dst, src, c, heat.odd[c], g, context)
    else
        d = c - 3
        _pencil_aligned_nyquist_modes!(
            g.spectral,
            modes,
            d,
            g.n[d] ÷ 2 + 1,
            heat.nyquist[d],
            g,
            context,
        )
    end
    return _inverse_field!(scratch, g.spectral, g, one(T), context)
end

function _pencil_capped_temperature!(heat, scratch, pressure, density, B, closure, g, context)
    Q = HybridPlasmaPIC._exact_rational
    T = eltype(pressure)
    comm = g.fft.comm
    identity = (Q(floatmax(T)) / Q(nextfloat(zero(T))), zero(_PencilPressureQ))
    quotient = heat.quotient
    extrema = HybridPlasmaPIC._mpi_collective_stage(comm, context, "capped heat state") do
        HybridPlasmaPIC._validate_field_aligned_direction(closure, map(parent, B), T)
        local_low, local_high = identity
        for I in eachindex(pressure, density)
            θ = Q(pressure[I]) / Q(density[I])
            quotient[I] = θ
            local_low, local_high = min(local_low, θ), max(local_high, θ)
        end
        local_low, local_high
    end
    lo, hi = _pencil_exact_sum(
        comm,
        context,
        "capped temperature extrema",
        "capped temperature domain",
        identity,
        (a, b) -> (min(a[1], b[1]), max(a[2], b[2])),
    ) do
        extrema
    end
    lo == hi && return nothing
    return HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "normalized capped heat temperature",
    ) do
        lo > 0 ||
            throw(ArgumentError("active capped conduction requires all warm or all cold pressure"))
        scale = _pencil_heat_dyadic_scale(hi - lo)
        center = (hi + lo) / 2
        values = parent(scratch)
        magnitude = zero(T)
        for I in eachindex(values, quotient)
            sample = _pencil_aligned_store(T, (quotient[I] - center) / scale)
            values[I] = sample
            magnitude = max(magnitude, abs(sample))
        end
        scale, magnitude
    end
end

function _pencil_capped_gradient!(channels, scratch, heat, temperature_scale, magnitude, g, context)
    T = eltype(scratch)
    Q = HybridPlasmaPIC._exact_rational
    scale = _agreed_scale(g, magnitude, one(T))
    modes = g.spectral_work[2]
    _forward_field!(modes, scratch, g, scale, context)
    channel_factor = temperature_scale * Q(scale) * heat.wave_scale
    values = parent(scratch)
    for c in eachindex(heat.channels)
        if !heat.channels[c]
            fill!(channels[c], zero(_PencilPressureQ))
            continue
        end
        _pencil_capped_channel!(scratch, modes, heat, c, g, context)
        HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "capped heat gradient") do
            for I in eachindex(values, channels[c])
                channels[c][I] = Q(values[I]) * channel_factor
            end
        end
    end
    return nothing
end

function _pencil_harmonic_flux!(channels, remaining, quotient, pressure, B, closure, g, context)
    return HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "harmonic heat flux") do
        Q = HybridPlasmaPIC._exact_rational
        T = eltype(pressure)
        oneQ, zeroQ = one(_PencilPressureQ), zero(_PencilPressureQ)
        unit_roundoff = oneQ / (BigInt(1) << precision(T))
        perpendicular = Q(closure.κ_perpendicular)
        difference = Q(closure.κ_parallel) - perpendicular
        cap_coefficient = Q(closure.α)^2 / Q(closure.electron_mass)
        magnetic = map(parent, B)
        largest = fill(zeroQ, length(channels))
        for I in eachindex(quotient, pressure)
            gradients = ntuple(c -> channels[c][I], Val(6))
            classical = if iszero(difference)
                map(gradient -> perpendicular * gradient, gradients)
            else
                direction = ntuple(d -> Q(magnetic[d][I]), Val(3))
                norm2 = sum(abs2, direction)
                projection = difference * sum(d -> direction[d] * gradients[d], 1:3) / norm2
                odd = ntuple(Val(3)) do d
                    perpendicular * gradients[d] + direction[d] * projection
                end
                nyquist = ntuple(Val(3)) do d
                    coefficient = HybridPlasmaPIC._field_aligned_diagonal(
                        direction[d],
                        norm2,
                        perpendicular,
                        difference,
                    )
                    coefficient * gradients[d+3]
                end
                (odd..., nyquist...)
            end
            cap2 = HybridPlasmaPIC._flux_cap_square(cap_coefficient, pressure[I], quotient[I])
            classical2 = sum(abs2, classical)
            factor = if iszero(classical2)
                zeroQ
            else
                HybridPlasmaPIC._flux_mobility(T, oneQ, oneQ, classical2, cap2, false, unit_roundoff)
            end
            remaining[I] = cap2
            for c in eachindex(channels)
                flux = -factor * classical[c]
                channels[c][I] = flux
                largest[c] = max(largest[c], abs(flux))
            end
        end
        ntuple(c -> largest[c], Val(6))
    end
end

function _pencil_capped_flux_channel!(
    out,
    remaining,
    scratch,
    flux,
    flux_scale,
    heat,
    c,
    g,
    context,
)
    values = parent(scratch)
    T = eltype(values)
    Q = HybridPlasmaPIC._exact_rational
    comm = g.fft.comm
    peak = HybridPlasmaPIC._mpi_collective_stage(comm, context, "normalized capped flux") do
        magnitude = zero(T)
        for I in eachindex(flux, values)
            sample = _pencil_aligned_store(T, flux[I] / flux_scale)
            values[I] = sample
            magnitude = max(magnitude, abs(sample))
        end
        magnitude
    end
    safety_scale = _agreed_scale(g, peak, one(T))
    input_scale = flux_scale * Q(safety_scale)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "prepared capped flux certification") do
        prepared = parent(g.physical)
        SpectralOperators._copy_fft_input!(prepared, values, safety_scale)
        for I in eachindex(prepared, remaining)
            left = remaining[I] - (Q(real(prepared[I])) * input_scale)^2
            left >= 0 ||
                throw(ArgumentError("prepared distributed heat flux exceeds its vector cap"))
            remaining[I] = left
        end
    end
    modes = g.spectral_work[1]
    HybridPlasmaPIC.distributed_fft_forward!(modes, g.fft, g.physical)
    _pencil_capped_channel!(scratch, modes, heat, c, g, context)
    factor = (c <= 3 ? -input_scale : input_scale) * heat.wave_scale
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "capped heat divergence") do
        for I in eachindex(values, out)
            out[I] += factor * Q(values[I])
        end
    end
end

function _pencil_prepare_capped_conduction(model, p, B, scratch, heat::_PencilCappedHeat, context)
    f, g = model._candidate, model.g
    comm = g.fft.comm
    closure = model.physics.closure
    pressure, density = parent(p), parent(f.n)
    thermal = _pencil_capped_temperature!(heat, scratch, pressure, density, B, closure, g, context)
    thermal === nothing && return nothing
    temperature_scale, magnitude = thermal
    quotient, channels, remaining, source = heat.quotient, heat.flux, heat.remaining, heat.source
    zeroQ = zero(_PencilPressureQ)
    _pencil_capped_gradient!(channels, scratch, heat, temperature_scale, magnitude, g, context)
    local_largest =
        _pencil_harmonic_flux!(channels, remaining, quotient, pressure, B, closure, g, context)
    largest = _pencil_exact_sum(
        comm,
        context,
        "capped flux scales",
        "capped flux maxima",
        ntuple(_ -> zeroQ, Val(6)),
        (a, b) -> map(max, a, b),
    ) do
        local_largest
    end
    all(iszero, largest) && return nothing
    fill!(source, zeroQ)
    for c in eachindex(heat.channels)
        iszero(largest[c]) && continue
        # An absent odd derivative can still carry a physical tensor flux
        # component. It participates in the cap even though it has no divergence.
        if heat.channels[c]
            flux_scale = _pencil_heat_dyadic_scale(largest[c])
            _pencil_capped_flux_channel!(
                source,
                remaining,
                scratch,
                channels[c],
                flux_scale,
                heat,
                c,
                g,
                context,
            )
        else
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "zero-symbol capped flux") do
                for I in eachindex(remaining, channels[c])
                    left = remaining[I] - channels[c][I]^2
                    left >= 0 ||
                        throw(ArgumentError("distributed heat flux exceeds its vector cap"))
                    remaining[I] = left
                end
            end
        end
    end
    local_sum = HybridPlasmaPIC._mpi_collective_stage(comm, context, "capped heat sum") do
        sum(source; init = zeroQ)
    end
    global_sum =
        _pencil_exact_scalar_sum(comm, context, "capped heat mean", "capped heat reduction") do
            local_sum
        end
    mean = global_sum / g.count
    entropy = HybridPlasmaPIC._mpi_collective_stage(comm, context, "capped heat entropy") do
        # Unrounded quotients would make the sum grow with the grid and every step. The terms
        # cancel to second order in the temperature contrast, so keep 256 bits of each.
        sum(eachindex(quotient); init = zeroQ) do I
            HybridPlasmaPIC._round_significant((source[I] - mean) / quotient[I], 256)
        end
    end
    total_entropy = _pencil_exact_scalar_sum(
        comm,
        context,
        "capped entropy preparation",
        "capped entropy reduction",
    ) do
        entropy
    end
    return HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "capped thermal source admission",
    ) do
        total_entropy >= 0 ||
            throw(ArgumentError("projected distributed heat source decreases entropy"))
        (
            laplacian = source,
            mean = mean,
            pressure_scale = HybridPlasmaPIC._exact_rational(closure.γ) - 1,
            projected = local_sum - length(source) * mean,
            removed = local_sum,
            entropy = entropy,
        )
    end
end

function _pencil_validate_capped_endpoint(model, stored, context)
    work = model._pressure
    work isa _PencilHybridPressure && work.directional isa _PencilCappedHeat || return nothing
    comm = model.g.fft.comm
    local_domain = HybridPlasmaPIC._mpi_collective_stage(comm, context, "capped endpoint") do
        domain = UInt8(0)
        for pressure in stored
            isfinite(pressure) && pressure >= 0 || throw(
                ArgumentError("distributed capped pressure must be finite and nonnegative"),
            )
            domain |= iszero(pressure) ? 0x01 : 0x02
        end
        domain
    end
    MPI.Allreduce(local_domain, MPI.BOR, comm) == 0x03 &&
        throw(ArgumentError("active capped conduction requires all warm or all cold pressure"))
    return nothing
end
