# Rank-owned scalar pressure on the same pencils and RK stages as Hall induction.
const _PencilPressureQ = Rational{BigInt}
include("pencil_hybrid_aligned_heat.jl")
include("pencil_hybrid_capped_heat.jl")

const _PencilConductingElectrons = Union{
    HybridPlasmaPIC.ConductingElectrons,
    HybridPlasmaPIC.FieldAlignedConductingElectrons,
    HybridPlasmaPIC.FieldAlignedFluxLimitedConductingElectrons,
}
_pencil_scalar_conductivity(closure::HybridPlasmaPIC.ConductingElectrons) = closure.κ
_pencil_scalar_conductivity(closure::HybridPlasmaPIC.FieldAlignedConductingElectrons) =
    closure.κ_parallel == closure.κ_perpendicular ? closure.κ_perpendicular :
    zero(closure.κ_parallel)
_pencil_scalar_conductivity(closure::HybridPlasmaPIC.FieldAlignedFluxLimitedConductingElectrons) =
    zero(closure.κ_parallel)

const _PencilPressureLedger = @NamedTuple{
    internal_change::_PencilPressureQ,
    compression_work::_PencilPressureQ,
    rate_work::_PencilPressureQ,
    spatial_defect::_PencilPressureQ,
    rk_defect::_PencilPressureQ,
}
const _PencilPressureHistory = @NamedTuple{
    initial_energy::_PencilPressureQ,
    last::_PencilPressureLedger,
    cumulative::_PencilPressureLedger,
}
const _PencilConductingLedger = @NamedTuple{
    internal_change::_PencilPressureQ,
    compression_work::_PencilPressureQ,
    rate_work::_PencilPressureQ,
    spatial_defect::_PencilPressureQ,
    rk_defect::_PencilPressureQ,
    conduction_work::_PencilPressureQ,
    conduction_projection_removed::_PencilPressureQ,
    pressure_rate_rounding::_PencilPressureQ,
}
const _PencilConductingHistory = @NamedTuple{
    initial_energy::_PencilPressureQ,
    last::_PencilConductingLedger,
    cumulative::_PencilConductingLedger,
}
const _PencilTransportLedger = @NamedTuple{
    internal_change::_PencilPressureQ,
    compression_work::_PencilPressureQ,
    rate_work::_PencilPressureQ,
    spatial_defect::_PencilPressureQ,
    rk_defect::_PencilPressureQ,
    conduction_work::_PencilPressureQ,
    conduction_projection_removed::_PencilPressureQ,
    pressure_rate_rounding::_PencilPressureQ,
    joule_heating::_PencilPressureQ,
    magnetic_joule_work::_PencilPressureQ,
    induction_defect::_PencilPressureQ,
}
const _PencilTransportHistory = @NamedTuple{
    initial_energy::_PencilPressureQ,
    last::_PencilTransportLedger,
    cumulative::_PencilTransportLedger,
}

const _PencilCappedLedger = @NamedTuple{
    internal_change::_PencilPressureQ,
    compression_work::_PencilPressureQ,
    rate_work::_PencilPressureQ,
    spatial_defect::_PencilPressureQ,
    rk_defect::_PencilPressureQ,
    conduction_work::_PencilPressureQ,
    conduction_projection_removed::_PencilPressureQ,
    pressure_rate_rounding::_PencilPressureQ,
    joule_heating::_PencilPressureQ,
    magnetic_joule_work::_PencilPressureQ,
    induction_defect::_PencilPressureQ,
    conductive_entropy::_PencilPressureQ,
}
const _PencilCappedHistory = @NamedTuple{
    initial_energy::_PencilPressureQ,
    last::_PencilCappedLedger,
    cumulative::_PencilCappedLedger,
}

struct _PencilSpectralHeat{C,A}
    conductivity::C
    gain::_PencilPressureQ
    symbol::A
end

struct _PencilHybridPressure{R,C,H,D}
    ue::NTuple{3,R}
    divergence::R
    stage::R
    rates::NTuple{4,R}
    conduction::C
    directional::D
    resistive::Bool
    history::Base.RefValue{Union{Nothing,H}}
end

_pencil_hybrid_pressure_workspace(g, ::HybridPlasmaPIC.IsothermalElectrons, η, ::Nothing) = nothing

_pencil_diagonal_conductivity(::Nothing, closure, ::Type{T}) where {T} = nothing
function _pencil_require_anisotropic_conductor(closure)
    closure isa HybridPlasmaPIC.ConductingElectrons &&
        HybridPlasmaPIC._particle_stored_zero(closure.κ) ||
        throw(ArgumentError("anisotropic heat requires ConductingElectrons with zero scalar κ"))
    return nothing
end

function _pencil_diagonal_conductivity(input, closure, ::Type{T}) where {T}
    _pencil_require_anisotropic_conductor(closure)
    input isa NTuple{3,Real} || throw(
        ArgumentError("distributed directional conductivity requires three real coefficients"),
    )
    return ntuple(Val(3)) do axis
        factor = input[axis]
        stored = HybridPlasmaPIC._require_finite_nonnegative_real(
            "distributed directional conductivity",
            factor,
            T,
        )
        iszero(factor) ||
            !iszero(stored) ||
            throw(
                ArgumentError(
                    "nonzero distributed directional conductivity was lost on conversion",
                ),
            )
        stored
    end
end

function _pencil_tensor_conductivity(input, closure, ::Type{T}) where {T}
    _pencil_require_anisotropic_conductor(closure)
    rows = if input isa AbstractMatrix
        Base.require_one_based_indexing(input)
        size(input) == (3, 3) ||
            throw(DimensionMismatch("distributed conductivity tensor must be 3 by 3"))
        ntuple(i -> ntuple(j -> input[i, j], Val(3)), Val(3))
    elseif input isa NTuple{3,NTuple{3,Real}}
        input
    else
        throw(ArgumentError("distributed conductivity tensor requires three real rows"))
    end
    all(x -> x isa Real && isfinite(x), Iterators.flatten(rows)) ||
        throw(ArgumentError("distributed conductivity tensor entries must be finite and real"))
    all(rows[i][j] == rows[j][i] for j = 2:3 for i = 1:(j-1)) ||
        throw(ArgumentError("distributed conductivity tensor must be symmetric"))
    stored = map(rows) do row
        map(row) do value
            coefficient = HybridPlasmaPIC._require_finite_real(
                "distributed tensor conductivity",
                value,
                T,
            )
            iszero(coefficient) &&
                !iszero(value) &&
                throw(ArgumentError("distributed tensor conductivity underflows at grid precision"))
            iszero(coefficient) ? zero(T) : coefficient
        end
    end
    Q = HybridPlasmaPIC._exact_rational
    K = map(row -> map(Q, row), stored)
    a, b, c = K[1]
    _, d, e = K[2]
    f = K[3][3]
    determinant = a * (d * f - e^2) - b * (b * f - c * e) + c * (b * e - c * d)
    min(a, d, f, a * d - b^2, a * f - c^2, d * f - e^2, determinant) >= 0 || throw(
        ArgumentError("represented distributed conductivity tensor must be positive semidefinite"),
    )
    return stored
end

function _pencil_heat_coefficients(axes, tensor, closure, ::Type{T}) where {T}
    tensor === nothing && return _pencil_diagonal_conductivity(axes, closure, T)
    axes === nothing || throw(ArgumentError("choose either conductivity axes or a tensor"))
    return _pencil_tensor_conductivity(tensor, closure, T)
end

function _pencil_build_spectral_heat(
    rate,
    g::DistributedFourierGrid{T},
    coefficients,
    gain,
) where {T}
    iszero(gain) && return _PencilSpectralHeat(coefficients, gain, nothing)
    multiplier = similar(g.spectral, T)
    owned = PencilArrays.global_view(multiplier)
    for I in CartesianIndices(owned)
        exact = rate(I) / gain
        stored = HybridPlasmaPIC._from_exact(T, exact)
        0 <= exact <= 1 && (iszero(exact) || !iszero(stored)) || throw(
            ArgumentError("distributed anisotropic conduction lost a normalized Fourier mode"),
        )
        owned[I] = -stored
    end
    return _PencilSpectralHeat(coefficients, gain, multiplier)
end

_pencil_spectral_heat(g, ::Nothing) = nothing
function _pencil_spectral_heat(g::DistributedFourierGrid{T}, coefficients::NTuple{3,T}) where {T}
    Q = HybridPlasmaPIC._exact_rational
    axes = map(coefficients, g.kfull) do coefficient, points
        map(k -> Q(coefficient) * Q(k)^2, points)
    end
    gain = sum(maximum, axes)
    return _pencil_build_spectral_heat(g, coefficients, gain) do I
        axes[1][I[1]] + axes[2][I[2]] + axes[3][I[3]]
    end
end

function _pencil_spectral_heat(
    g::DistributedFourierGrid{T},
    coefficients::NTuple{3,NTuple{3,T}},
) where {T}
    Q = HybridPlasmaPIC._exact_rational
    diagonal = ntuple(d -> map(k -> Q(coefficients[d][d]) * Q(k)^2, g.kfull[d]), Val(3))
    odd = map(axis -> map(Q, axis), g.kvec)
    x, y, z = map(axis -> maximum(abs, axis), odd)
    xy, xz, yz = 2Q(coefficients[1][2]), 2Q(coefficients[1][3]), 2Q(coefficients[2][3])
    gain = sum(maximum, diagonal) + abs(xy) * x * y + abs(xz) * x * z + abs(yz) * y * z
    return _pencil_build_spectral_heat(g, coefficients, gain) do I
        # Use the represented odd derivatives in mixed terms to retain
        # Hermitian symmetry at even-grid Nyquist. The pure terms keep kfull².
        a, b, c = odd[1][I[1]], odd[2][I[2]], odd[3][I[3]]
        pure = diagonal[1][I[1]] + diagonal[2][I[2]] + diagonal[3][I[3]]
        pure + xy * a * b + xz * a * c + yz * b * c
    end
end

function _pencil_weighted_laplacian!(field, g::DistributedFourierGrid{T}, symbol, context) where {T}
    local_max =
        HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "directional heat input") do
            _finite_magnitude(field)
        end
    scale = _agreed_scale(g, local_max, one(T))
    _forward_field!(g.spectral, field, g, scale, context)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "directional heat modes") do
        modes, weights = parent(g.spectral), parent(symbol)
        for i in eachindex(modes, weights)
            opening, coefficient = modes[i], weights[i]
            value = coefficient * opening
            isfinite(value) ||
                throw(ArgumentError("distributed directional conduction produced a nonfinite mode"))
            if !iszero(coefficient)
                lost =
                    (!iszero(real(opening)) && iszero(real(value))) ||
                    (!iszero(imag(opening)) && iszero(imag(value)))
                lost && throw(
                    ArgumentError(
                        "distributed directional conduction lost an active Fourier operand",
                    ),
                )
            end
            modes[i] = value
        end
    end
    _inverse_field!(g.staging, g.spectral, g, scale, context)
    copyto!(parent(field), parent(g.staging))
    return nothing
end

function _pencil_hybrid_pressure_workspace(
    g,
    closure::Union{
        HybridPlasmaPIC.EvolvingElectrons,
        HybridPlasmaPIC.TransportElectrons,
        _PencilConductingElectrons,
    },
    η,
    heat_coefficients,
)
    field() = HybridPlasmaPIC.distributed_field(g)
    conducting = closure isa _PencilConductingElectrons
    capped = closure isa HybridPlasmaPIC.FieldAlignedFluxLimitedConductingElectrons
    H = if capped
        _PencilCappedHistory
    elseif _pencil_hybrid_separates_force(closure, η)
        _PencilTransportHistory
    else
        conducting ? _PencilConductingHistory : _PencilPressureHistory
    end
    stage = field()
    directional = if capped
        _pencil_capped_heat(g, closure)
    elseif closure isa HybridPlasmaPIC.FieldAlignedConductingElectrons
        _pencil_aligned_heat(g, closure)
    else
        _pencil_spectral_heat(g, heat_coefficients)
    end
    active = if directional === nothing
        conducting && !iszero(_pencil_scalar_conductivity(closure))
    else
        _pencil_active_heat(directional)
    end
    conduction = active ? field() : nothing
    return _PencilHybridPressure{typeof(stage),typeof(conduction),H,typeof(directional)}(
        ntuple(_ -> field(), 3),
        field(),
        stage,
        ntuple(_ -> field(), 4),
        conduction,
        directional,
        !iszero(η),
        Ref{Union{Nothing,H}}(nothing),
    )
end

_pencil_hybrid_closure_config(c::HybridPlasmaPIC.IsothermalElectrons) = (Te = c.Te,)
_pencil_hybrid_closure_config(c::HybridPlasmaPIC.EvolvingElectrons) = (gamma = c.γ,)
_pencil_hybrid_closure_config(c::HybridPlasmaPIC.TransportElectrons) =
    (gamma = c.γ, closure_policy = :transport_electrons)
_pencil_hybrid_closure_config(c::HybridPlasmaPIC.ConductingElectrons) = (
    gamma = c.γ,
    κ = c.κ,
    conduction_policy = :exact_quotient_scaled_native_laplacian_global_mean_v1,
)
_pencil_hybrid_closure_config(c::HybridPlasmaPIC.FieldAlignedConductingElectrons) = (
    gamma = c.γ,
    κ_parallel = c.κ_parallel,
    κ_perpendicular = c.κ_perpendicular,
    conduction_policy = :staged_field_aligned_odd_gradient_real_nyquist_global_mean_v1,
)

_pencil_hybrid_closure_config(c::HybridPlasmaPIC.FieldAlignedFluxLimitedConductingElectrons) = (
    gamma = c.γ,
    κ_parallel = c.κ_parallel,
    κ_perpendicular = c.κ_perpendicular,
    electron_mass = c.electron_mass,
    alpha = c.α,
    conduction_policy = _PENCIL_CAPPED_HEAT_POLICY,
)

_pencil_active_heat(::_PencilCappedHeat) = true
_pencil_active_heat(heat::_PencilSpectralHeat) = heat.symbol !== nothing
_pencil_active_heat(heat::_PencilAlignedHeat) = !iszero(heat.bound)
_pencil_heat_metadata(::Nothing) = ()
_pencil_heat_metadata(heat::_PencilSpectralHeat) = heat.symbol === nothing ? () : (heat.symbol,)
_pencil_heat_metadata(heat::_PencilCappedHeat) =
    (heat.odd..., heat.quotient, heat.flux..., heat.remaining, heat.source)
_pencil_heat_metadata(heat::_PencilAlignedHeat) = (heat.odd..., heat.temperature_modes)

_pencil_pressure_metadata(work) = ()
function _pencil_pressure_metadata(work::_PencilHybridPressure)
    return _pencil_heat_metadata(work.directional)
end

_pencil_anisotropic_policy(work) = nothing
_pencil_anisotropic_policy(work::_PencilHybridPressure) = work.directional
_pencil_tensor_heat(heat::_PencilSpectralHeat) = first(heat.conductivity) isa Tuple

function _pencil_pressure_configuration(work)
    directional = _pencil_anisotropic_policy(work)
    directional === nothing && return NamedTuple()
    if directional isa _PencilCappedHeat
        return (
            directional_gain = deepcopy(directional.bound),
            thermal_wave_scale = deepcopy(directional.wave_scale),
        )
    elseif directional isa _PencilAlignedHeat
        return (directional_gain = deepcopy(directional.bound),)
    end
    if _pencil_tensor_heat(directional)
        return (
            tensor_conductivity = directional.conductivity,
            directional_gain = deepcopy(directional.gain),
            conduction_policy = :exact_quotient_even_pure_odd_mixed_tensor_global_mean_v1,
        )
    end
    return (
        directional_conductivity = directional.conductivity,
        directional_gain = deepcopy(directional.gain),
        conduction_policy = :exact_quotient_normalized_diagonal_laplacian_global_mean_v1,
    )
end

_pencil_pressure_storage(work) = nothing
_pencil_hybrid_pressure_fields(work, fields) = fields.pe
_pencil_hybrid_stored_pressure(model, fields) =
    _pencil_pressure_parents(_pencil_hybrid_pressure_fields(model._pressure, fields))
_pencil_pressure_parents(pressure) = parent(pressure)
_pencil_pressure_parents(pressure::Tuple) = map(parent, pressure)
_pencil_pressure_components(pressure) = (pressure,)
_pencil_pressure_components(pressure::Tuple) = pressure
_pencil_pressure_stage(w::_PencilHybridPressure) = w.stage
_pencil_hybrid_pressure_force(work, fields) = fields.gradp
_pencil_hybrid_prepare_pressure_force!(work, model, B, context) = nothing
_pencil_hybrid_pressure_magnetic(work, B, closure) = nothing
function _pencil_hybrid_pressure_magnetic(
    work::_PencilHybridPressure,
    B,
    ::HybridPlasmaPIC.FieldAlignedConductingElectrons,
)
    work.directional isa _PencilAlignedHeat || return nothing
    return HybridPlasmaPIC._field_aligned_direction!(map(parent, B))
end

function _pencil_hybrid_pressure_magnetic(
    ::_PencilHybridPressure,
    B,
    closure::HybridPlasmaPIC.FieldAlignedFluxLimitedConductingElectrons,
)
    return HybridPlasmaPIC._validate_field_aligned_direction(closure, map(parent, B), eltype(B[1]))
end

function _pencil_hybrid_validate_pressure(model, fields)
    w = model._pressure
    _pencil_hybrid_pressure_state(w, _pencil_hybrid_pressure_fields(w, fields))
    return _pencil_hybrid_pressure_magnetic(w, fields.B, model.physics.closure)
end

_pencil_pressure_arrays(::Nothing) = ()
function _pencil_pressure_arrays(w::_PencilHybridPressure)
    arrays = (w.ue..., w.divergence, w.stage, w.rates...)
    w.conduction === nothing && return arrays
    directional = w.directional
    if directional isa _PencilAlignedHeat
        return (arrays..., w.conduction, directional.flux..., directional.channel)
    end
    return (arrays..., w.conduction)
end
_pencil_pressure_rates(::Nothing) = (nothing, nothing, nothing, nothing)
_pencil_pressure_rates(w::_PencilHybridPressure) = w.rates
_pencil_hybrid_thermal(::Nothing) = nothing
_pencil_hybrid_thermal(w::_PencilHybridPressure) = w.history[]
_pencil_pressure_history_type(::_PencilHybridPressure{R,C,H}) where {R,C,H} = H

_pencil_hybrid_pressure_state(::Nothing, pressure) = nothing
function _pencil_hybrid_pressure_state(::_PencilHybridPressure, pressure)
    all(p -> isfinite(p) && p >= 0, parent(pressure)) ||
        throw(ArgumentError("distributed evolving pressure must be finite and nonnegative"))
    return nothing
end

function _pencil_prepare_conduction(model, p, B, context)
    scratch = model._pressure.conduction
    scratch === nothing && return nothing
    directional = model._pressure.directional
    if directional isa _PencilCappedHeat
        return _pencil_prepare_capped_conduction(model, p, B, scratch, directional, context)
    end
    f, g = model._candidate, model.g
    comm = g.fft.comm
    pressure, density = parent(p), parent(f.n)
    T = eltype(pressure)
    Q = HybridPlasmaPIC._exact_rational
    # Physical pressure is nonnegative and every stored density is at least
    # the smallest positive T. These extrema are identities on empty pencils.
    identity = (Q(floatmax(T)) / Q(nextfloat(zero(T))), zero(_PencilPressureQ))
    lo, hi = _pencil_exact_sum(
        comm,
        context,
        "temperature extrema preparation",
        "temperature extrema accumulation",
        identity,
        (a, b) -> (min(a[1], b[1]), max(a[2], b[2])),
    ) do
        low, high = identity
        for I in eachindex(pressure, density)
            temperature = Q(pressure[I]) / Q(density[I])
            low, high = min(low, temperature), max(high, temperature)
        end
        low, high
    end
    lo == hi && return nothing
    scale = HybridPlasmaPIC._mpi_collective_stage(comm, context, "normalized temperature") do
        span = hi - lo
        center = (lo + hi) / 2
        exponent = ndigits(numerator(span); base = 2) - ndigits(denominator(span); base = 2)
        factor = HybridPlasmaPIC._exact_binary_scale(one(_PencilPressureQ), exponent)
        normalized = parent(scratch)
        for I in eachindex(normalized, pressure, density)
            centered = Q(pressure[I]) / Q(density[I]) - center
            value = HybridPlasmaPIC._from_exact(T, centered / factor)
            isfinite(value) && (iszero(centered) || !iszero(value)) || throw(
                ArgumentError("distributed normalized temperature lost an original deviation"),
            )
            normalized[I] = value
        end
        factor
    end
    if directional === nothing
        SpectralOperators.laplacian!(scratch, scratch, g)
    elseif directional isa _PencilAlignedHeat
        _pencil_aligned_heat!(scratch, directional, B, g, context)
    else
        symbol = directional.symbol
        symbol === nothing &&
            throw(ArgumentError("active distributed directional heat requires its Fourier symbol"))
        _pencil_weighted_laplacian!(scratch, g, symbol, context)
    end
    local_sum =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "local conduction projection") do
            HybridPlasmaPIC._exact_float_sum(parent(scratch))
        end
    sum_laplacian = _pencil_exact_scalar_sum(
        comm,
        context,
        "conduction projection preparation",
        "conduction projection accumulation",
    ) do
        local_sum
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "conduction rate factors") do
        closure = model.physics.closure
        conductivity =
            directional === nothing ? Q(_pencil_scalar_conductivity(closure)) : directional.gain
        heat_scale = conductivity * scale
        laplacian = parent(scratch)
        mean = sum_laplacian / g.count
        (
            laplacian = laplacian,
            mean = mean,
            pressure_scale = (Q(closure.γ) - 1) * heat_scale,
            projected = heat_scale * (local_sum - length(laplacian) * mean),
            removed = heat_scale * local_sum,
        )
    end
end

_pencil_hybrid_coupled_rhs!(model, outB, B, outp, p, context) =
    _pencil_hybrid_coupled_rhs!(model._pressure, model, outB, B, outp, p, context)
_pencil_hybrid_coupled_rhs!(::Nothing, model, outB, B, outp, p, context) =
    _pencil_hybrid_rhs!(outB, B, model, context)

function _pencil_hybrid_coupled_rhs!(w::_PencilHybridPressure, model, outB, B, outp, p, context)
    f, g = model._candidate, model.g
    comm = g.fft.comm
    SpectralOperators.gradient!(f.gradp, p, g)
    _pencil_hybrid_rhs!(outB, B, model, context)
    ue = map(parent, w.ue)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "electron velocity admission") do
        HybridPlasmaPIC.electron_velocity!(
            ue,
            map(parent, f.ui),
            map(parent, f.J),
            parent(f.n);
            nfloor = model.nfloor,
        )
        _finite_vector_magnitude(w.ue)
    end
    SpectralOperators.divergence!(w.divergence, w.ue, g)
    heat = _pencil_prepare_conduction(model, p, B, context)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "pressure rate and work") do
        Q = HybridPlasmaPIC._exact_rational
        base, out, divue = map(parent, (p, outp, w.divergence))
        gradient = map(parent, f.gradp)
        T = eltype(base)
        gamma = Q(model.physics.closure.γ)
        internal = gamma - 1
        pressure_work = rate_work = rate_rounding = zero(_PencilPressureQ)
        joule_work = induction_defect = pressure_work
        if w.resistive
            η = Q(model.η)
            current = map(parent, f.J)
            force = map(parent, _pencil_hybrid_force(f))
            magnetic = map(parent, B)
            magnetic_rate = map(parent, outB)
        end
        for I in eachindex(base, out, divue)
            pc, expansion = Q(base[I]), Q(divue[I])
            rate = HybridPlasmaPIC._electron_pressure_rate(
                (pc,),
                ntuple(c -> (Q(ue[c][I]),), 3),
                ntuple(c -> (Q(gradient[c][I]),), 3),
                (expansion,),
                gamma,
                1,
                Val(3),
            )
            if heat !== nothing
                rate += heat.pressure_scale * (Q(heat.laplacian[I]) - heat.mean)
            end
            if w.resistive
                J = ntuple(c -> Q(current[c][I]), 3)
                deposited_heat = η * sum(abs2, J)
                rate += internal * deposited_heat
                joule_work += deposited_heat
                # The signed actual B rate includes the rounded full E and
                # its FFT curl. Compare it with the force and Joule pairing.
                induction_work = sum(1:3) do c
                    Q(magnetic[c][I]) * Q(magnetic_rate[c][I]) + J[c] * Q(force[c][I])
                end
                induction_defect += deposited_heat + induction_work
            end
            value = HybridPlasmaPIC._from_exact(T, rate)
            isfinite(value) ||
                throw(ArgumentError("distributed pressure rate exceeds its represented range"))
            out[I] = value
            pressure_work -= pc * expansion
            stored = Q(value)
            rate_work += stored
            (w.conduction !== nothing || w.resistive) && (rate_rounding += stored - rate)
        end
        volume = prod(Q, g.dx)
        work = (volume * pressure_work, volume * rate_work / internal)
        history_type = _pencil_pressure_history_type(w)
        history_type === _PencilPressureHistory && return work
        projected = heat === nothing ? zero(_PencilPressureQ) : heat.projected
        removed = heat === nothing ? zero(_PencilPressureQ) : heat.removed
        thermal = (work..., volume * projected, volume * removed, volume * rate_rounding / internal)
        history_type === _PencilConductingHistory && return thermal
        transport = (thermal..., volume * joule_work, volume * induction_defect)
        history_type === _PencilCappedHistory || return transport
        entropy =
            heat === nothing ? zero(_PencilPressureQ) : get(heat, :entropy, zero(_PencilPressureQ))
        return (transport..., volume * entropy)
    end
end

_pencil_pressure_local_work(::Nothing) = nothing
function _pencil_pressure_local_work(w::_PencilHybridPressure)
    H = _pencil_pressure_history_type(w)
    n =
        H === _PencilPressureHistory ? 2 :
        H === _PencilConductingHistory ? 5 : H === _PencilCappedHistory ? 8 : 7
    return ntuple(_ -> zero(_PencilPressureQ), n)
end
_pencil_pressure_add_work(::Nothing, ::Nothing) = nothing
_pencil_pressure_add_work(a, b) = map(+, a, b)

function _pencil_pressure_quadrature(h, stages)
    scale = HybridPlasmaPIC._exact_rational(h) / 6
    return ntuple(length(stages[1])) do k
        scale * (stages[1][k] + 2 * stages[2][k] + 2 * stages[3][k] + stages[4][k])
    end
end

function _pencil_pressure_energy(model, stored::AbstractArray)
    Q = HybridPlasmaPIC._exact_rational
    return HybridPlasmaPIC._exact_float_sum(stored) * prod(Q, model.g.dx) /
           (Q(model.physics.closure.γ) - 1)
end

function _pencil_global_pressure_energy(model, stored, context)
    return _pencil_exact_scalar_sum(
        model.g.fft.comm,
        context,
        "electron internal-energy preparation",
        "internal-energy accumulation",
    ) do
        _pencil_pressure_energy(model, stored)
    end
end

function _pencil_pressure_ledger(change, work, rate, heat...)
    transport = length(heat) >= 5
    joule = transport ? heat[4] : zero(_PencilPressureQ)
    ledger = (
        internal_change = change,
        compression_work = work,
        rate_work = rate,
        spatial_defect = rate - work - joule,
        rk_defect = change - rate,
    )
    isempty(heat) && return ledger
    conduction, projection, rounding = heat[1], heat[2], heat[3]
    ledger = merge(
        ledger,
        (
            conduction_work = conduction,
            conduction_projection_removed = projection,
            pressure_rate_rounding = rounding,
        ),
    )
    transport || return ledger
    ledger = merge(
        ledger,
        (joule_heating = joule, magnetic_joule_work = -joule, induction_defect = heat[5]),
    )
    return length(heat) == 6 ? merge(ledger, (conductive_entropy = heat[6],)) : ledger
end

function _pencil_check_pressure_history(
    history,
    step,
    energy = nothing;
    history_type = _PencilPressureHistory,
    active = false,
    resistive = false,
)
    history isa history_type && isfinite(history.initial_energy) && history.initial_energy >= 0 ||
        throw(ArgumentError("distributed evolving pressure requires its exact thermal history"))
    capped = history_type === _PencilCappedHistory
    transport = history_type === _PencilTransportHistory || capped
    for ledger in (history.last, history.cumulative)
        heating = ledger.compression_work
        if transport
            heating += ledger.joule_heating
            ledger.joule_heating >= 0 &&
                ledger.magnetic_joule_work == -ledger.joule_heating &&
                (resistive || (iszero(ledger.joule_heating) && iszero(ledger.induction_defect))) ||
                throw(ArgumentError("distributed hybrid Joule work identity differs"))
        end
        all(isfinite, ledger) &&
            ledger.rate_work == heating + ledger.spatial_defect &&
            ledger.internal_change == ledger.rate_work + ledger.rk_defect ||
            throw(ArgumentError("distributed hybrid thermal work identity differs"))
        if history_type === _PencilConductingHistory || transport
            iszero(ledger.conduction_work) &&
                (active || iszero(ledger.conduction_projection_removed)) &&
                (active || resistive || iszero(ledger.pressure_rate_rounding)) ||
                throw(ArgumentError("distributed hybrid conduction work identity differs"))
        end
        if capped
            ledger.conductive_entropy >= 0 && (active || iszero(ledger.conductive_entropy)) ||
                throw(ArgumentError("distributed capped conductive entropy is invalid"))
        end
        step == 0 &&
            !all(iszero, ledger) &&
            throw(ArgumentError("unadvanced distributed thermal history must be zero"))
    end
    step == 1 &&
        history.last != history.cumulative &&
        throw(ArgumentError("first distributed thermal receipt must equal the cumulative history"))
    transport &&
        history.cumulative.joule_heating < history.last.joule_heating &&
        throw(ArgumentError("distributed cumulative Joule heating is smaller than its last step"))
    capped &&
        history.cumulative.conductive_entropy < history.last.conductive_entropy &&
        throw(
            ArgumentError(
                "distributed cumulative conductive entropy is smaller than its last step",
            ),
        )
    expected = history.initial_energy + history.cumulative.internal_change
    expected >= 0 && (energy === nothing || energy == expected) ||
        throw(ArgumentError("distributed stored pressure differs from its thermal history"))
    return nothing
end

function _pencil_check_pressure_history(w::_PencilHybridPressure, history, step, energy = nothing)
    return _pencil_check_pressure_history(
        history,
        step,
        energy;
        history_type = _pencil_pressure_history_type(w),
        active = w.conduction !== nothing,
        resistive = w.resistive,
    )
end

_pencil_hybrid_validate_thermal(::Nothing, step) = nothing
_pencil_hybrid_validate_thermal(w::_PencilHybridPressure, step) =
    _pencil_check_pressure_history(w, w.history[], step)
_pencil_publish_pressure!(::Nothing, ::Nothing) = nothing
function _pencil_publish_pressure!(w::_PencilHybridPressure{R,C,H}, history::H) where {R,C,H}
    w.history[] = history
    return nothing
end

_pencil_stage_pressure_ledger(w::_PencilHybridPressure, change, work...) =
    _pencil_pressure_ledger(change, work...)

function _pencil_initial_pressure_history(model, context)
    w = model._pressure
    w === nothing && return nothing
    stored = _pencil_hybrid_stored_pressure(model, model._candidate)
    _pencil_validate_capped_endpoint(model, stored, context)
    energy = _pencil_global_pressure_energy(model, stored, context)
    return HybridPlasmaPIC._mpi_collective_stage(
        model.g.fft.comm,
        context,
        "initial thermal phase",
    ) do
        z = zero(_PencilPressureQ)
        receipt = _pencil_stage_pressure_ledger(w, z, _pencil_pressure_local_work(w)...)
        history = (initial_energy = energy, last = receipt, cumulative = receipt)
        _pencil_check_pressure_history(w, history, 0, energy)
        history
    end
end

function _pencil_step_pressure_history(model, local_work, step, context)
    w = model._pressure
    w === nothing && return nothing
    comm = model.g.fft.comm
    sums = _pencil_exact_sum(
        comm,
        context,
        "thermal work preparation",
        "thermal work accumulation",
        ntuple(_ -> zero(_PencilPressureQ), length(local_work) + 2),
        (a, b) -> map(+, a, b),
    ) do
        before = _pencil_pressure_energy(model, _pencil_hybrid_stored_pressure(model, model.fields))
        after = _pencil_pressure_energy(
            model,
            _pencil_hybrid_stored_pressure(model, model._candidate),
        )
        (before, after, local_work...)
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "completed thermal history") do
        before, after, work... = sums
        old = w.history[]
        _pencil_check_pressure_history(w, old, step - 1, before)
        last = _pencil_stage_pressure_ledger(w, after - before, work...)
        cumulative = NamedTuple{keys(last)}(map(+, values(old.cumulative), values(last)))
        history = (initial_energy = old.initial_energy, last = last, cumulative = cumulative)
        _pencil_check_pressure_history(w, history, step, after)
        history
    end
end

function _pencil_hybrid_electron_energy(model::DistributedHybrid{T}, mechanical, context) where {T}
    w = model._pressure
    w === nothing && return _pencil_hybrid_free_energy(model, mechanical, context)
    stored = _pencil_hybrid_stored_pressure(model, model.fields)
    energy = _pencil_global_pressure_energy(model, stored, context)
    return HybridPlasmaPIC._mpi_collective_stage(
        model.g.fft.comm,
        context,
        "electron energy publication",
    ) do
        _pencil_check_pressure_history(w, w.history[], model.step[], energy)
        HybridPlasmaPIC._from_exact(T, energy), HybridPlasmaPIC._from_exact(T, mechanical + energy)
    end
end

function _pencil_validate_saved_pressure(model, stored, history, step, context)
    w = model._pressure
    w === nothing && return nothing
    _pencil_validate_capped_endpoint(model, stored, context)
    global_energy = _pencil_global_pressure_energy(model, stored, context)
    return HybridPlasmaPIC._mpi_collective_stage(
        model.g.fft.comm,
        context,
        "carried thermal history",
    ) do
        _pencil_check_pressure_history(w, history, step, global_energy)
    end
end

function _pencil_conduction_decay(model, density)
    Q = HybridPlasmaPIC._exact_rational
    closure = model.physics.closure
    directional = model._pressure.directional
    gain = if directional === nothing
        Q(_pencil_scalar_conductivity(closure)) * HybridPlasmaPIC._conduction_laplacian_gain(model.g)
    elseif directional isa Union{_PencilAlignedHeat,_PencilCappedHeat}
        directional.bound
    else
        directional.gain
    end
    return (Q(closure.γ) - 1) * gain / Q(density)
end

_pencil_conduction_active(model) =
    model._pressure isa _PencilHybridPressure && model._pressure.conduction !== nothing

function _pencil_conduction_limit!(model::DistributedHybrid{T}, h, context) where {T}
    _pencil_conduction_active(model) || return nothing
    comm = model.g.fft.comm
    local_min =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "conduction minimum density") do
            minimum(parent(model._candidate.n); init = T(Inf))
        end
    minimum_density = MPI.Allreduce(local_min, MPI.MIN, comm)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "pure conduction subcycle bound") do
        isfinite(minimum_density) && minimum_density > 0 && isfinite(h) && h > 0 || throw(
            ArgumentError("distributed conduction requires finite positive density and substep"),
        )
        Q = HybridPlasmaPIC._exact_rational
        limit = Q(HybridPlasmaPIC._integrator_real_axis_limit(:rk4))
        Q(h) * _pencil_conduction_decay(model, minimum_density) < limit || throw(
            ArgumentError(
                "distributed conduction substep violates the strict pure-diffusion RK4 bound",
            ),
        )
        nothing
    end
end

function _pencil_resistive_decay(model)
    iszero(model.η) && return zero(_PencilPressureQ)
    Q = HybridPlasmaPIC._exact_rational
    # Both curls consume the stored odd derivative symbols. The cached gains
    # are the per-axis maxima of those symbols, including their zero Nyquist.
    return Q(model.η) * sum(k -> Q(k)^2, model.g.gain)
end

function _pencil_resistive_limit!(model, h, context)
    iszero(model.η) && return nothing
    return HybridPlasmaPIC._mpi_collective_stage(
        model.g.fft.comm,
        context,
        "pure resistive subcycle bound",
    ) do
        Q = HybridPlasmaPIC._exact_rational
        limit = Q(HybridPlasmaPIC._integrator_real_axis_limit(:rk4))
        Q(h) * _pencil_resistive_decay(model) < limit || throw(
            ArgumentError(
                "distributed resistive substep violates the strict pure-diffusion RK4 bound",
            ),
        )
        nothing
    end
end

function _pencil_diffusion_advisory(model::DistributedHybrid{T}, magnetic, NB, safety) where {T}
    decay = _pencil_resistive_decay(model)
    if _pencil_conduction_active(model)
        decay = max(decay, _pencil_conduction_decay(model, model.nfloor))
    end
    iszero(decay) && return magnetic
    Q = HybridPlasmaPIC._exact_rational
    down = HybridPlasmaPIC._conduction_dt_down
    limit = Q(HybridPlasmaPIC._integrator_real_axis_limit(:rk4))
    bound = Q(NB) * Q(safety) * limit / decay
    hmax = down(T, limit / decay)
    Q(hmax) * decay < limit || (hmax = prevfloat(hmax))
    iszero(hmax) && return zero(T)
    divisor = last(promote(one(T), NB))
    resolved = Q(hmax) * Q(divisor)
    candidate = min(down(T, magnetic), down(T, bound), down(T, resolved))
    h = candidate / NB
    return candidate >= 2 * floatmin(T) && !iszero(h) && Q(h) * decay < limit ? candidate : zero(T)
end

include("pencil_hybrid_cgl.jl")
