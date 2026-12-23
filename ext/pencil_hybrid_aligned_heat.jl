# All Fourier channels here use wavenumbers divided by one positive scale.
# Physical units are restored after the accepted divergence is assembled.
mutable struct _PencilAlignedHeat{T,R,S}
    const perpendicular::_PencilPressureQ
    const difference::_PencilPressureQ
    const gain::_PencilPressureQ
    const bound::_PencilPressureQ
    const odd::NTuple{3,Vector{Complex{T}}}
    const nyquist::NTuple{3,T}
    const flux::NTuple{3,R}
    const channel::R
    const temperature_modes::S
end

function _pencil_aligned_heat(g::DistributedFourierGrid{T}, closure) where {T}
    parallel, perpendicular = HybridPlasmaPIC._field_aligned_conductivities(closure, T)
    parallel == perpendicular && return nothing
    Q = HybridPlasmaPIC._exact_rational
    wave_scale = Q(maximum(axis -> maximum(abs, axis), g.kfull))
    iszero(wave_scale) && return nothing
    conductivity_scale = max(Q(parallel), Q(perpendicular))
    function multiplier(k)
        value = HybridPlasmaPIC._from_exact(T, Q(k) / wave_scale)
        iszero(k) ||
            !iszero(value) ||
            throw(ArgumentError("distributed field-aligned heat lost a normalized wavenumber"))
        return value
    end
    odd = map(axis -> map(k -> complex(zero(T), multiplier(k)), axis), g.kvec)
    nyquist = ntuple(Val(3)) do d
        iseven(g.n[d]) ? multiplier(abs(g.kfull[d][g.n[d]÷2+1])) : zero(T)
    end
    gain = conductivity_scale * wave_scale^2
    bound = gain * sum(d -> max(Q(maximum(abs ∘ imag, odd[d]))^2, Q(nyquist[d])^2), 1:3)
    flux = ntuple(_ -> HybridPlasmaPIC.distributed_field(g), Val(3))
    channel = HybridPlasmaPIC.distributed_field(g)
    temperature_modes = similar(g.spectral)
    return _PencilAlignedHeat(
        Q(perpendicular) / conductivity_scale,
        (Q(parallel) - Q(perpendicular)) / conductivity_scale,
        gain,
        bound,
        odd,
        nyquist,
        flux,
        channel,
        temperature_modes,
    )
end

const _PENCIL_ALIGNED_RANGE = "distributed field-aligned heat flux or rate exceeds grid range"
function _pencil_aligned_store(::Type{T}, value) where {T}
    rounded = HybridPlasmaPIC._from_exact(T, value)
    isfinite(rounded) && (iszero(value) || !iszero(rounded)) ||
        throw(ArgumentError(_PENCIL_ALIGNED_RANGE))
    return rounded
end

function _pencil_aligned_odd_modes!(dst, src, axis, symbol, g, context; accumulate = false)
    return HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "odd heat modes") do
        for I in CartesianIndices(dst)
            coefficient, sample = symbol[I[axis]], src[I]
            value = coefficient * sample
            if !iszero(coefficient)
                (
                    (!iszero(real(sample)) && iszero(imag(value))) ||
                    (!iszero(imag(sample)) && iszero(real(value)))
                ) && throw(ArgumentError("distributed field-aligned heat lost an odd mode"))
            end
            result = accumulate ? dst[I] + value : value
            isfinite(result) ||
                throw(ArgumentError("distributed field-aligned heat produced a nonfinite mode"))
            dst[I] = result
        end
    end
end

function _pencil_aligned_nyquist_modes!(output, input, d, n, factor, g, context)
    return HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "heat Nyquist modes") do
        dst, src = map(PencilArrays.global_view, (output, input))
        for I in CartesianIndices(dst)
            if I[d] == n
                sample = src[I]
                stored = factor * sample
                isfinite(stored) &&
                    (iszero(real(sample)) || !iszero(real(stored))) &&
                    (iszero(imag(sample)) || !iszero(imag(stored))) ||
                    throw(ArgumentError("distributed field-aligned heat lost a Nyquist mode"))
                dst[I] = stored
            else
                dst[I] = zero(eltype(dst))
            end
        end
    end
end

function _pencil_aligned_flux!(heat::_PencilAlignedHeat, B, g, context)
    return HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "heat tensor flux") do
        _pencil_aligned_flux_cells!(map(parent, heat.flux), map(parent, B), heat)
    end
end

function _pencil_aligned_flux_cells!(flux, magnetic, heat)
    T, nearest = eltype(first(flux)), HybridPlasmaPIC._boris_accuracy_mode()
    across = HybridPlasmaPIC._PreparedRational(heat.perpendicular)
    difference = HybridPlasmaPIC._PreparedRational(heat.difference)
    for I in eachindex(first(flux))
        direction = ntuple(d -> magnetic[d][I], Val(3))
        all(iszero, direction) &&
            throw(ArgumentError("field-aligned conduction requires nonzero B"))
        gradient = ntuple(d -> flux[d][I], Val(3))
        for d = 1:3
            flux[d][I] = _pencil_represented(T, nearest, _PENCIL_ALIGNED_RANGE) do number
                along = HybridPlasmaPIC._formula_dot(number, direction, gradient) /
                    HybridPlasmaPIC._formula_dot(number, direction, direction)
                number(across) * number(gradient[d]) +
                number(direction[d]) * number(difference) * along
            end
        end
    end
    return nothing
end

function _pencil_aligned_divergence!(out, heat, g::DistributedFourierGrid{T}, context) where {T}
    magnitude = HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "heat flux scale") do
        _finite_vector_magnitude(heat.flux)
    end
    scale = _agreed_scale(g, magnitude, T(3))
    modes = PencilArrays.global_view(g.spectral_work[1])
    result = PencilArrays.global_view(g.spectral)
    fill!(parent(g.spectral), zero(Complex{T}))
    for d = 1:3
        iszero(g.gain[d]) && continue
        _forward_field!(g.spectral_work[1], heat.flux[d], g, scale, context)
        _pencil_aligned_odd_modes!(result, modes, d, heat.odd[d], g, context; accumulate = true)
    end
    _inverse_field!(g.staging, g.spectral, g, scale, context)
    copyto!(parent(out), parent(g.staging))
    return nothing
end

function _pencil_aligned_nyquist!(out, heat, B, d, temperature_scale, g, context)
    factor = heat.nyquist[d]
    iszero(factor) && return nothing
    k = g.n[d] ÷ 2 + 1
    _pencil_aligned_nyquist_modes!(g.spectral, heat.temperature_modes, d, k, factor, g, context)
    _inverse_field!(heat.channel, g.spectral, g, temperature_scale, context)
    magnitude = HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "Nyquist heat flux") do
        _pencil_aligned_nyquist_cells!(parent(heat.channel), map(parent, B), heat, d)
        _finite_magnitude(heat.channel)
    end
    scale = _agreed_scale(g, magnitude, one(factor))
    _forward_field!(g.spectral_work[1], heat.channel, g, scale, context)
    _pencil_aligned_nyquist_modes!(g.spectral, g.spectral_work[1], d, k, factor, g, context)
    _inverse_field!(g.staging, g.spectral, g, scale, context)
    return HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "Nyquist heat reduction") do
        result, contribution = parent(out), parent(g.staging)
        for I in eachindex(result, contribution)
            # One rounding, which can only give zero for equal numbers. Adding zero makes it +0.
            result[I] = (result[I] - contribution[I]) + zero(eltype(result))
            isfinite(result[I]) || throw(ArgumentError(_PENCIL_ALIGNED_RANGE))
        end
    end
end

function _pencil_aligned_nyquist_cells!(channel, magnetic, heat, d)
    T, nearest = eltype(channel), HybridPlasmaPIC._boris_accuracy_mode()
    across = HybridPlasmaPIC._PreparedRational(heat.perpendicular)
    difference = HybridPlasmaPIC._PreparedRational(heat.difference)
    for I in eachindex(channel)
        direction, sample = ntuple(j -> magnetic[j][I], Val(3)), channel[I]
        channel[I] = _pencil_represented(T, nearest, _PENCIL_ALIGNED_RANGE) do number
            coefficient = HybridPlasmaPIC._field_aligned_diagonal(
                number(direction[d]),
                HybridPlasmaPIC._formula_dot(number, direction, direction),
                number(across),
                number(difference),
            )
            coefficient * number(sample)
        end
    end
    return nothing
end

function _pencil_aligned_heat!(
    temperature,
    heat,
    B,
    g::DistributedFourierGrid{T},
    context,
) where {T}
    magnitude =
        HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "heat temperature scale") do
            _finite_magnitude(temperature)
        end
    scale = _agreed_scale(g, magnitude, one(T))
    _forward_field!(heat.temperature_modes, temperature, g, scale, context)
    input, output = map(PencilArrays.global_view, (heat.temperature_modes, g.spectral))
    for d = 1:3
        if iszero(g.gain[d])
            fill!(parent(heat.flux[d]), zero(T))
            continue
        end
        _pencil_aligned_odd_modes!(output, input, d, heat.odd[d], g, context)
        _inverse_field!(heat.flux[d], g.spectral, g, scale, context)
    end
    _pencil_aligned_flux!(heat, B, g, context)
    _pencil_aligned_divergence!(temperature, heat, g, context)
    for d = 1:3
        _pencil_aligned_nyquist!(temperature, heat, B, d, scale, g, context)
    end
    return nothing
end
