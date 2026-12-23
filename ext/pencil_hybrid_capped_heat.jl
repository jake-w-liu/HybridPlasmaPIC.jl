# The thermal symbol uses the same odd and real Nyquist operators as the
# serial closure. A dyadic normalization preserves their stored wave numbers.
const _PENCIL_CAPPED_HEAT_POLICY = :staged_odd_nyquist_harmonic_cap_prepared_global_mean_v1

mutable struct _PencilCappedHeat{T,A}
    const wave_scale::_PencilPressureQ
    const bound::_PencilPressureQ
    const odd::NTuple{3,Vector{Complex{T}}}
    const nyquist::NTuple{3,T}
    const channels::NTuple{6,Bool}
    const flux::NTuple{6,A}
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
    return _PencilCappedHeat(
        wave_scale,
        bound,
        odd,
        nyquist,
        channels,
        ntuple(_ -> similar(parent(g.staging)), Val(6)),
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

# Store the temperature in `scratch` relative to its middle in units of a power of two. The
# result is `nothing` for a uniform temperature.
function _pencil_capped_temperature!(scratch, pressure, density, B, closure, g, context)
    T = eltype(pressure)
    comm = g.fft.comm
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "capped heat state") do
        HybridPlasmaPIC._validate_field_aligned_direction(closure, map(parent, B), T)
    end
    lo, hi = _pencil_exact_sum(
        comm,
        context,
        "capped temperature extrema",
        "capped temperature domain",
        _pencil_temperature_identity(T),
        (a, b) -> (min(a[1], b[1]), max(a[2], b[2])),
    ) do
        _pencil_temperature_extrema(pressure, density)
    end
    lo == hi && return nothing
    return HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "normalized capped heat temperature",
    ) do
        lo > 0 ||
            throw(ArgumentError("active capped conduction requires all warm or all cold pressure"))
        unit, middle = _pencil_heat_dyadic_scale(hi - lo), (hi + lo) / 2
        _pencil_normalize_temperature!(parent(scratch), pressure, density, middle, unit)
        (; unit, middle, magnitude = _finite_magnitude(scratch))
    end
end

# Store the derivatives of the temperature in `flux` and return their unit.
function _pencil_capped_gradient!(flux, scratch, heat, temperature, g, context)
    T = eltype(scratch)
    scale = _agreed_scale(g, temperature.magnitude, one(T))
    modes = g.spectral_work[2]
    _forward_field!(modes, scratch, g, scale, context)
    for (c, active) in enumerate(heat.channels)
        if active
            _pencil_capped_channel!(scratch, modes, heat, c, g, context)
            copyto!(flux[c], parent(scratch))
        else
            fill!(flux[c], zero(T))
        end
    end
    return temperature.unit * HybridPlasmaPIC._exact_rational(scale) * heat.wave_scale
end

# Replace the gradients by the limited flux and return the largest value of each component.
function _pencil_limited_fluxes!(flux::NTuple{6,<:AbstractArray{T}}, p, n, magnetic, law) where {T}
    nearest = HybridPlasmaPIC._boris_accuracy_mode()
    largest = ntuple(_ -> zero(T), Val(6))
    for I in eachindex(p, n)
        gradient = HybridPlasmaPIC._cell_values(flux, I)
        direction = HybridPlasmaPIC._cell_values(magnetic, I)
        values = HybridPlasmaPIC._heat_flux(T, gradient, direction, p[I], n[I], law, nearest)
        foreach((row, value) -> row[I] = value, flux, values)
        largest = map((a, value) -> max(a, abs(value)), largest, values)
    end
    return largest
end

# Replace the flux component c by its contribution to the divergence and return the unit of
# that contribution.
function _pencil_capped_divergence!(flux, scratch, heat, c, largest, g, context)
    T = eltype(scratch)
    safe = SpectralOperators._fft_safe_magnitude(T, g.count, one(T))
    scale = SpectralOperators._fft_input_scale(largest, safe)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "capped flux scaling") do
        SpectralOperators._copy_fft_input!(parent(g.physical), flux, scale)
    end
    modes = g.spectral_work[1]
    HybridPlasmaPIC.distributed_fft_forward!(modes, g.fft, g.physical)
    _pencil_capped_channel!(scratch, modes, heat, c, g, context)
    copyto!(flux, parent(scratch))
    unit = HybridPlasmaPIC._exact_rational(scale) * heat.wave_scale
    return c <= 3 ? -unit : unit
end

function _pencil_prepare_capped_conduction(model, p, B, scratch, heat::_PencilCappedHeat, context)
    f, g = model._candidate, model.g
    comm = g.fft.comm
    closure = model.physics.closure
    pressure, density, magnetic = parent(p), parent(f.n), map(parent, B)
    T, Q, flux = eltype(pressure), HybridPlasmaPIC._exact_rational, heat.flux
    temperature = _pencil_capped_temperature!(scratch, pressure, density, B, closure, g, context)
    temperature === nothing && return nothing
    gradient_unit = _pencil_capped_gradient!(flux, scratch, heat, temperature, g, context)
    conductivity = HybridPlasmaPIC._split_conductivity(closure, T)
    exponent = HybridPlasmaPIC._mpi_collective_stage(comm, context, "capped flux scale") do
        bound = max(first(conductivity), sum(conductivity)) * gradient_unit
        HybridPlasmaPIC._limited_flux_logarithm(closure, flux, pressure, density, bound)
    end
    exponent = MPI.Allreduce(exponent, max, comm)
    # Without any derivative there is no flux.
    exponent == -Inf && return nothing
    flux_unit = HybridPlasmaPIC._binary_unit(ceil(Int, exponent))
    local_largest = HybridPlasmaPIC._mpi_collective_stage(comm, context, "harmonic heat flux") do
        law = HybridPlasmaPIC._heat_flux_law(closure, conductivity, gradient_unit, flux_unit)
        _pencil_limited_fluxes!(flux, pressure, density, magnetic, law)
    end
    largest = MPI.Allreduce(collect(local_largest), max, comm)
    all(iszero, largest) && return nothing
    # An odd derivative can be absent although the magnetic field turns a flux into its
    # direction. That flux counts for the cap and has no divergence.
    units = ntuple(Val(6)) do c
        if heat.channels[c] && !iszero(largest[c])
            flux_unit *
            _pencil_capped_divergence!(flux[c], scratch, heat, c, largest[c], g, context)
        else
            fill!(flux[c], zero(T))
            zero(_PencilPressureQ)
        end
    end
    local_sum = HybridPlasmaPIC._mpi_collective_stage(comm, context, "capped heat sum") do
        sum(map((unit, row) -> unit * HybridPlasmaPIC._exact_float_sum(row), units, flux))
    end
    global_sum =
        _pencil_exact_scalar_sum(comm, context, "capped heat mean", "capped heat reduction") do
            local_sum
        end
    mean = global_sum / g.count
    heat_parts = (sources = flux, factors = units, mean = mean)
    entropy = HybridPlasmaPIC._mpi_collective_stage(comm, context, "capped heat entropy") do
        HybridPlasmaPIC._heat_entropy(heat_parts, pressure, density, temperature.middle)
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
        internal = Q(closure.γ) - 1
        (
            sources = flux,
            factors = map(unit -> internal * unit, units),
            mean = internal * mean,
            projected = local_sum - length(pressure) * mean,
            removed = local_sum,
            entropy = entropy,
        )
    end
end

function _pencil_validate_capped_endpoint(model, stored, context)
    work = model._pressure
    work isa _PencilHybridPressure && work.directional isa _PencilCappedHeat || return nothing
    domain = UInt8(0)
    for pressure in stored
        domain |= iszero(pressure) ? 0x01 : 0x02
    end
    MPI.Allreduce(domain, MPI.BOR, model.g.fft.comm) == 0x03 &&
        throw(ArgumentError("active capped conduction requires all warm or all cold pressure"))
    return nothing
end
