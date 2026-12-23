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
    ion_friction_work::_PencilPressureQ,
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
    ion_friction_work::_PencilPressureQ,
    induction_defect::_PencilPressureQ,
    conductive_entropy::_PencilPressureQ,
}
const _PencilCappedHistory = @NamedTuple{
    initial_energy::_PencilPressureQ,
    last::_PencilCappedLedger,
    cumulative::_PencilCappedLedger,
}

mutable struct _PencilSpectralHeat{C,A}
    const conductivity::C
    const gain::_PencilPressureQ
    const symbol::A
end

mutable struct _PencilHybridPressure{R} <: _PencilElectronPressure
    const ue::NTuple{3,R}
    const divergence::R
    const stage::R
    const rates::NTuple{4,R}
    const conduction::Union{Nothing,R}
    const directional::Union{Nothing,_PencilSpectralHeat,_PencilAlignedHeat,_PencilCappedHeat}
    const resistive::Bool
    const several::Bool # several ion species
    const history_type::DataType
    const history::Base.RefValue{Union{Nothing,NamedTuple}}
end

_pencil_hybrid_pressure_workspace(
    g,
    ::HybridPlasmaPIC.IsothermalElectrons,
    η,
    ::Nothing,
    several,
) = nothing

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
    several,
)
    field() = HybridPlasmaPIC.distributed_field(g)
    conducting = closure isa _PencilConductingElectrons
    capped = closure isa HybridPlasmaPIC.FieldAlignedFluxLimitedConductingElectrons
    history_type = if capped
        _PencilCappedHistory
    elseif _pencil_hybrid_separates_force(closure, η)
        _PencilTransportHistory
    else
        conducting ? _PencilConductingHistory : _PencilPressureHistory
    end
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
    return _PencilHybridPressure(
        ntuple(_ -> field(), 3),
        field(),
        field(),
        ntuple(_ -> field(), 4),
        active ? field() : nothing,
        directional,
        !iszero(η),
        several,
        history_type,
        Ref{Union{Nothing,NamedTuple}}(nothing),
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

_pencil_hybrid_pressure_fields(work, fields) = fields.pe
_pencil_hybrid_stored_pressure(model, fields) =
    _pencil_pressure_parents(_pencil_hybrid_pressure_fields(model._pressure, fields))
_pencil_pressure_parents(pressure) = parent(pressure)
_pencil_pressure_parents(pressure::Tuple) = map(parent, pressure)
_pencil_pressure_components(pressure) = (pressure,)
_pencil_pressure_components(pressure::Tuple) = pressure
_pencil_pressure_stage(w::_PencilHybridPressure) = w.stage
_pencil_hybrid_prepare_pressure_force!(work, model, B, context) = nothing
_pencil_hybrid_pressure_magnetic(work, B, closure) = nothing
function _pencil_hybrid_pressure_magnetic(
    work::_PencilHybridPressure,
    B,
    ::HybridPlasmaPIC.FieldAlignedConductingElectrons,
)
    work.directional isa _PencilAlignedHeat || return nothing
    return HybridPlasmaPIC._validate_magnetic_direction(map(parent, B))
end

function _pencil_hybrid_pressure_magnetic(
    ::_PencilHybridPressure,
    B,
    closure::HybridPlasmaPIC.FieldAlignedFluxLimitedConductingElectrons,
)
    return HybridPlasmaPIC._validate_field_aligned_direction(closure, map(parent, B), eltype(B[1]))
end

function _pencil_hybrid_validate_pressure(model, @nospecialize(fields))
    w = model._pressure
    _pencil_hybrid_pressure_state(w, _pencil_hybrid_pressure_fields(w, fields))
    return _pencil_hybrid_pressure_magnetic(w, fields.B, model.physics.closure)
end

_pencil_pressure_rates(::Nothing) = (nothing, nothing, nothing, nothing)
_pencil_pressure_rates(w::_PencilHybridPressure) = w.rates
_pencil_hybrid_thermal(::Nothing) = nothing
_pencil_hybrid_thermal(w::_PencilElectronPressure) = w.history[]

_pencil_hybrid_pressure_state(::Nothing, pressure) = nothing
function _pencil_hybrid_pressure_state(::_PencilHybridPressure, pressure)
    all(p -> isfinite(p) && p >= 0, parent(pressure)) ||
        throw(ArgumentError("distributed evolving pressure must be finite and nonnegative"))
    return nothing
end

# Physical pressure is nonnegative and every stored density is at least the smallest positive
# T. These extrema are identities on empty pencils.
function _pencil_temperature_identity(::Type{T}) where {T}
    Q = HybridPlasmaPIC._exact_rational
    return Q(floatmax(T)) / Q(nextfloat(zero(T))), zero(_PencilPressureQ)
end

_pencil_temperature_extrema(pressure, density) =
    isempty(pressure) ? _pencil_temperature_identity(eltype(pressure)) :
    HybridPlasmaPIC._temperature_extrema(pressure, density)

function _pencil_normalize_temperature!(normalized, pressure, density, center, factor)
    T, nearest = eltype(normalized), HybridPlasmaPIC._boris_accuracy_mode()
    middle = HybridPlasmaPIC._PreparedRational(center)
    unit = HybridPlasmaPIC._PreparedRational(factor)
    for I in eachindex(normalized, pressure, density)
        p, n = pressure[I], density[I]
        normalized[I] = _pencil_represented(
            T,
            nearest,
            "distributed normalized temperature lost an original deviation",
        ) do number
            (number(p) / number(n) - number(middle)) / number(unit)
        end
    end
    return nothing
end

# The value of a formula rounded once, which must be finite and may only vanish exactly.
@inline function _pencil_represented(formula::F, ::Type{T}, nearest, message) where {F,T}
    value = HybridPlasmaPIC._round_once(formula, T, nearest)
    isfinite(value) && (!iszero(value) || iszero(formula(HybridPlasmaPIC._ExactNumber()))) ||
        throw(ArgumentError(message))
    return value
end

function _pencil_prepare_conduction(w, model, p, B, context)
    scratch = w.conduction
    scratch === nothing && return nothing
    directional = w.directional
    if directional isa _PencilCappedHeat
        return _pencil_prepare_capped_conduction(model, p, B, scratch, directional, context)
    end
    f, g = model._candidate, model.g
    comm = g.fft.comm
    pressure, density = parent(p), parent(f.n)
    T = eltype(pressure)
    Q = HybridPlasmaPIC._exact_rational
    lo, hi = _pencil_exact_sum(
        comm,
        context,
        "temperature extrema preparation",
        "temperature extrema accumulation",
        _pencil_temperature_identity(T),
        (a, b) -> (min(a[1], b[1]), max(a[2], b[2])),
    ) do
        _pencil_temperature_extrema(pressure, density)
    end
    lo == hi && return nothing
    scale = HybridPlasmaPIC._mpi_collective_stage(comm, context, "normalized temperature") do
        span = hi - lo
        center = (lo + hi) / 2
        exponent = ndigits(numerator(span); base = 2) - ndigits(denominator(span); base = 2)
        factor = HybridPlasmaPIC._exact_binary_scale(one(_PencilPressureQ), exponent)
        _pencil_normalize_temperature!(parent(scratch), pressure, density, center, factor)
        factor
    end
    if directional === nothing
        SpectralOperators.laplacian!(scratch, scratch, g)
    elseif directional isa _PencilAlignedHeat
        _pencil_aligned_heat!(scratch, directional, B, g, context)
    else
        _pencil_weighted_laplacian!(scratch, g, directional.symbol, context)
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
        pressure_scale = (Q(closure.γ) - 1) * heat_scale
        (
            sources = (laplacian,),
            factors = (pressure_scale,),
            mean = pressure_scale * mean,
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
    heat = _pencil_prepare_conduction(w, model, p, B, context)
    # The type of the closure is not known here, but the loop needs the type of its exponent.
    gamma = HybridPlasmaPIC._exact_rational(model.physics.closure.γ)::_PencilPressureQ
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "pressure rate and work") do
        cells = (
            pressure = parent(p),
            expansion = parent(w.divergence),
            flow = ue,
            gradient = map(parent, f.gradp),
        )
        sources =
            !w.resistive ? nothing :
            (
                η = model.η,
                current = map(parent, f.J),
                force = map(parent, _pencil_hybrid_force(f)),
                magnetic = map(parent, B),
                magnetic_rate = map(parent, outB),
                friction = model._friction,
            )
        sums = _pencil_pressure_rates!(parent(outp), cells, gamma, heat, sources)
        Q = HybridPlasmaPIC._exact_rational
        volume, internal = prod(Q, g.dx), gamma - 1
        work = (volume * sums.pressure_work, volume * sums.rate_work / internal)
        w.history_type === _PencilPressureHistory && return work
        projected = heat === nothing ? zero(_PencilPressureQ) : heat.projected
        removed = heat === nothing ? zero(_PencilPressureQ) : heat.removed
        # The sum of the rates before each was rounded.
        exact_rate =
            gamma * sums.pressure_work - sums.advection + internal * (projected + sums.joule_work)
        rounding = sums.rate_work - exact_rate
        thermal = (work..., volume * projected, volume * removed, volume * rounding / internal)
        w.history_type === _PencilConductingHistory && return thermal
        transport = (
            thermal...,
            volume * sums.joule_work,
            volume * sums.ion_work,
            volume * sums.induction_defect,
        )
        w.history_type === _PencilCappedHistory || return transport
        entropy =
            heat === nothing ? zero(_PencilPressureQ) : get(heat, :entropy, zero(_PencilPressureQ))
        return (transport..., volume * entropy)
    end
end

# Round the pressure rate of each cell once and return the exact sums of its parts.
function _pencil_pressure_rates!(out::AbstractArray{T}, cells, gamma, heat, sources) where {T}
    Prepared, Sum = HybridPlasmaPIC._PreparedRational, HybridPlasmaPIC._ExactProductSum
    add!, nearest = HybridPlasmaPIC._add_product!, HybridPlasmaPIC._boris_accuracy_mode()
    ratio = Prepared(gamma)
    # The rate by conduction is the sum of each source times its factor, less the mean.
    diffusion = heat === nothing ? nothing : (map(Prepared, heat.factors), Prepared(heat.mean))
    heating =
        sources === nothing ? nothing :
        Prepared((gamma - 1) * HybridPlasmaPIC._exact_rational(sources.η))
    internal = Prepared(gamma - 1)
    w = sources === nothing ? nothing : sources.friction
    compressed, advected, stored, squares, induced = Sum(), Sum(), Sum(), Sum(), Sum()
    # The friction of several species adds 2J·F + H to the heat, where F is its field.
    crossed, slipped = Sum(), Sum()
    at(field, I) = ntuple(c -> field[c][I], Val(3))
    for I in eachindex(out)
        pressure, expansion = cells.pressure[I], cells.expansion[I]
        flow, gradient = at(cells.flow, I), at(cells.gradient, I)
        conducted = heat === nothing ? nothing : map(source -> source[I], heat.sources)
        current = sources === nothing ? nothing : at(sources.current, I)
        extra = w === nothing ? nothing : (at(w.field, I), w.heat[I])
        value = HybridPlasmaPIC._round_once(T, nearest) do number
            rate = -(number(ratio) * number(pressure) * number(expansion))
            rate -= HybridPlasmaPIC._formula_dot(number, flow, gradient)
            if diffusion !== nothing
                factors, mean = diffusion
                rate += HybridPlasmaPIC._formula_dot(number, factors, conducted) - number(mean)
            end
            current === nothing && return rate
            rate += number(heating) * HybridPlasmaPIC._formula_dot(number, current, current)
            extra === nothing && return rate
            cross = HybridPlasmaPIC._formula_dot(number, current, extra[1])
            rate + number(internal) * (cross + cross + number(extra[2]))
        end
        isfinite(value) ||
            throw(ArgumentError("distributed pressure rate exceeds its represented range"))
        out[I] = value
        add!(compressed, pressure, expansion)
        add!(stored, value, one(T))
        foreach((u, slope) -> add!(advected, u, slope), flow, gradient)
        current === nothing && continue
        # The signed actual B rate includes the rounded full E and its FFT curl. Compare it
        # with the force and Joule pairing.
        foreach(j -> add!(squares, j, j), current)
        if extra !== nothing
            foreach((j, field) -> add!(crossed, j, field), current, extra[1])
            add!(slipped, extra[2], one(T))
        end
        foreach((j, force) -> add!(induced, j, force), current, at(sources.force, I))
        foreach(
            (b, rate) -> add!(induced, b, rate),
            at(sources.magnetic, I),
            at(sources.magnetic_rate, I),
        )
    end
    Q = HybridPlasmaPIC._exact_rational
    magnetic = sources === nothing ? zero(_PencilPressureQ) : Q(sources.η) * Q(squares) + Q(crossed)
    ion_work = -Q(crossed) - Q(slipped)
    return (;
        pressure_work = -Q(compressed),
        advection = Q(advected),
        rate_work = Q(stored),
        joule_work = magnetic - ion_work,
        ion_work,
        induction_defect = magnetic + Q(induced),
    )
end

_pencil_pressure_local_work(::Nothing) = nothing
function _pencil_pressure_local_work(w::_PencilHybridPressure)
    H = w.history_type
    n =
        H === _PencilPressureHistory ? 2 :
        H === _PencilConductingHistory ? 5 : H === _PencilCappedHistory ? 9 : 8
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
        (
            joule_heating = joule,
            magnetic_joule_work = -joule - heat[5],
            ion_friction_work = heat[5],
            induction_defect = heat[6],
        ),
    )
    return length(heat) == 7 ? merge(ledger, (conductive_entropy = heat[7],)) : ledger
end

function _pencil_check_pressure_history(
    history,
    step,
    energy = nothing;
    history_type = _PencilPressureHistory,
    active = false,
    resistive = false,
    several = false,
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
                ledger.magnetic_joule_work + ledger.ion_friction_work == -ledger.joule_heating &&
                (several || iszero(ledger.ion_friction_work)) &&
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
        w.history_type,
        active = w.conduction !== nothing,
        resistive = w.resistive,
        several = w.several,
    )
end

_pencil_publish_pressure!(::Nothing, ::Nothing) = nothing
function _pencil_publish_pressure!(w::_PencilElectronPressure, history)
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
