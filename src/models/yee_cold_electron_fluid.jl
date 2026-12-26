const _YeeColdElectronQ = Rational{BigInt}
const _YeeColdElectronWork = NamedTuple{
    (
        :kinetic_change,
        :field_change,
        :lorentz_work,
        :kick_storage,
        :transport_loss,
        :transport_storage,
        :field_source,
        :charge_change,
    ),
    NTuple{8,_YeeColdElectronQ},
}

struct _YeeColdElectronHistory
    initial_kinetic::_YeeColdElectronQ
    initial_field::_YeeColdElectronQ
    initial_charge::_YeeColdElectronQ
    last::_YeeColdElectronWork
    cumulative::_YeeColdElectronWork
    continuity_error::_YeeColdElectronQ
    gauss_error::_YeeColdElectronQ
    longitudinal_ampere_error::_YeeColdElectronQ
end

const _YeeBarotropicElectronWork = @NamedTuple{
    kinetic_change::_YeeColdElectronQ,
    internal_change::_YeeColdElectronQ,
    field_change::_YeeColdElectronQ,
    lorentz_work::_YeeColdElectronQ,
    kick_storage::_YeeColdElectronQ,
    transport_work::_YeeColdElectronQ,
    transport_storage::_YeeColdElectronQ,
    field_source::_YeeColdElectronQ,
    charge_change::_YeeColdElectronQ,
}

struct _YeeBarotropicElectronHistory
    initial_kinetic::_YeeColdElectronQ
    initial_internal::_YeeColdElectronQ
    initial_field::_YeeColdElectronQ
    initial_charge::_YeeColdElectronQ
    last::_YeeBarotropicElectronWork
    cumulative::_YeeBarotropicElectronWork
    continuity_error::_YeeColdElectronQ
    gauss_error::_YeeColdElectronQ
    longitudinal_ampere_error::_YeeColdElectronQ
end

struct _YeeAdiabaticElectronHistory
    initial_kinetic::_YeeColdElectronQ
    initial_internal::_YeeColdElectronQ
    initial_field::_YeeColdElectronQ
    initial_charge::_YeeColdElectronQ
    last::_YeeBarotropicElectronWork
    cumulative::_YeeBarotropicElectronWork
    continuity_error::_YeeColdElectronQ
    gauss_error::_YeeColdElectronQ
    longitudinal_ampere_error::_YeeColdElectronQ
end

const _YeeWarmElectronHistory = Union{_YeeBarotropicElectronHistory,_YeeAdiabaticElectronHistory}
const _YeeElectronHistory = Union{Nothing,_YeeColdElectronHistory,_YeeWarmElectronHistory}

const _YeeElectronHeatHistory = @NamedTuple{
    last_storage_energy::_YeeColdElectronQ,
    cumulative_storage_energy::_YeeColdElectronQ,
}

struct _YeeElectronConduction{C,A,F,S}
    coefficient::C
    flux_cap::F
    # Represented scalar saturation factor α, or nothing for linear heat.
    saturation::S
    before::A
    candidate_before::A
    history::Base.RefValue{_YeeElectronHeatHistory}
end

function _yee_electron_initial_heat_history()
    z = zero(_YeeColdElectronQ)
    return (last_storage_energy = z, cumulative_storage_energy = z)
end

function _yee_electron_conductivity(value::Real, ::Type{T}) where {T}
    isfinite(value) && _stored_nonnegative(value) ||
        throw(ArgumentError("electron conductivity must be finite and nonnegative"))
    coefficient = _require_finite_nonnegative_real("electron_conductivity", value, T)
    _particle_stored_zero(value) ||
        !_particle_stored_zero(coefficient) ||
        throw(ArgumentError("nonzero electron conductivity must be representable"))
    return coefficient
end

struct _YeeColdElectronStage{T,A,G}
    density::Vector{T}
    internal_energy::A
    half::NTuple{3,Vector{T}}
    advected::NTuple{3,Vector{T}}
    momentum::NTuple{3,Vector{T}}
    fields::YeeFields{1,T}
    impulse::NTuple{3,Vector{T}}
    donor::Vector{_YeeColdElectronQ}
    specific_momentum::NTuple{3,Vector{_YeeColdElectronQ}}
    specific_kinetic::Vector{_YeeColdElectronQ}
    flux::Vector{_YeeColdElectronQ}
    momentum_flux::NTuple{3,Vector{_YeeColdElectronQ}}
    kinetic_flux::Vector{_YeeColdElectronQ}
    total_energy::G
end

"""
    YeeColdElectronFluid(g::YeeGrid{1}; ion_charge, electron_mass, electron_charge=-1,
                         c=1, mean_electric_x=0, pressure_coefficient=0,
                         adiabatic_index=nothing, electron_conductivity=0,
                         electron_heat_flux_limit=nothing, ten_moment=false,
                         electron_isotropization_rate=0, electron_gyrotropization_rate=0,
                         mobile_ions=nothing, ion_shape=nothing)

Finite-mass, nonrelativistic electrons and a stationary ion background coupled to
synchronized Maxwell fields on a periodic 1D Yee mesh. Electron number density
and all three components of physical momentum density live at the nodes. The
fixed ion charge is copied at construction, is nonnegative, and has one entry
per node. Seed `density`, `momentum` and `fields` before calling `init!`;
initialization computes longitudinal E from neutral periodic Gauss data.
Set positive `pressure_coefficient` to evolve a barotropic electron fluid
with pressure `pe=pressure_coefficient*density^2`, using a conservative
Rusanov flux and a separate internal-energy account.
Alternatively set `adiabatic_index > 1` for ideal-gas Euler transport with
independent pressure `pe=(adiabatic_index-1)*internal_energy`. Seed strictly
positive `model.internal_energy` at every node before `init!`.
A positive `electron_conductivity` adds periodic Fourier heat exchange to the
adiabatic model, using the temperature after the conservative Euler transport.
A conductivity tuple specifies field-aligned scalar or tensor heat.
A positive `electron_heat_flux_limit=α` saturates that scalar face flux
harmonically toward `α*pₑ*sqrt(θ/electron_mass)` of the hotter node.
Use `ten_moment=true` independently of the scalar laws to evolve all six
pressure components. Positive conductivity then diffuses the temperature tensor
after conservative ten-moment transport. For either field-aligned law, pass
`electron_conductivity=(parallel=κ₁, perpendicular=κ₂, magnetic_scale=B₀)`
with an optional positive `reference_temperature`. A positive
`electron_heat_flux_cap` bounds the ten-moment tensor flux.
Seed the pressure components
through `yee_electron_pressure_tensor(model)` before `init!`. An optional
nonnegative `electron_isotropization_rate` relaxes that tensor toward isotropy.
Set `electron_isotropization_rate=(coefficient=C, maximum_rate=νmax)` for a
local rate proportional to density over temperature to the power 3/2.
The maximum is optional. The same positive map relaxes the tensor
without changing its exact trace.
A positive `electron_gyrotropization_rate` relaxes toward the local
magnetic-axis gyrotropic tensor. Supply `(coefficient=C, maximum_rate=νmax)`
for its local density–temperature rate law. Both relaxation laws can
run together from the same opening density and trace at each half-kick.
At nodes with exactly zero magnetic field, only isotropization acts.
Pass `mobile_ions` and a periodic-compatible `YeeTriangularCloud` as
`ion_shape` to evolve kinetic positive ions with the electron fluid. The fixed
`ion_charge` then represents an additional stationary charge density.

CPU Float32/Float64 only. The model rejects overlapping operations. Published
arrays may be seeded or edited before a new initialization. See
`docs/YEE_COLD_ELECTRON_FLUID.md` for the split, admission and restart contracts.
"""
struct YeeColdElectronFluid{T,I,A,G,H<:Union{Nothing,_YeeElectronConduction},W}
    g::YeeGrid{1,T}
    ion_charge::Tuple{Vararg{T}}
    electron_mass::T
    electron_charge::T
    c::T
    mean_electric_x::T
    pressure_coefficient::T
    adiabatic_index::T
    density::Vector{T}
    internal_energy::A
    momentum::NTuple{3,Vector{T}}
    fields::YeeFields{1,T}
    time::Base.RefValue{T}
    step::Base.RefValue{Int}
    last_dt::Base.RefValue{T}
    last_impulse::NTuple{3,Vector{T}}
    _history::Base.RefValue{_YeeElectronHistory}
    _ions::I
    _conduction::H
    _tensor::W
    _stage::_YeeColdElectronStage{T,A,G}
    _cfl::T
    _busy::Threads.Atomic{Bool}
end

function YeeColdElectronFluid(
    g::YeeGrid{1,T};
    ion_charge::AbstractVector{<:Real},
    electron_mass::Real,
    electron_charge::Real = -1,
    c::Real = 1,
    mean_electric_x::Real = 0,
    pressure_coefficient::Real = 0,
    adiabatic_index::Union{Nothing,Real} = nothing,
    electron_conductivity::Union{Real,NamedTuple} = 0,
    electron_heat_flux_cap::Union{Nothing,Real} = nothing,
    electron_heat_flux_limit::Union{Nothing,Real} = nothing,
    ten_moment::Bool = false,
    electron_isotropization_rate::Union{Real,NamedTuple} = 0,
    electron_gyrotropization_rate::Union{Real,NamedTuple} = 0,
    mobile_ions = nothing,
    ion_shape = nothing,
) where {T}
    g.periodic == (true,) || throw(ArgumentError("cold-electron Yee grid must be periodic"))
    n = only(g.n)
    length(ion_charge) == n ||
        throw(ArgumentError("fixed ion charge must contain one entry per Yee node"))
    ions = map(collect(ion_charge)) do value
        isfinite(value) && value >= 0 ||
            throw(ArgumentError("fixed ion charge must be finite and nonnegative"))
        result = _require_finite_nonnegative_real("fixed ion charge", value, T)
        iszero(result) &&
            !iszero(value) &&
            throw(ArgumentError("nonzero fixed ion charge must be representable"))
        result
    end
    mass = _require_finite_positive_real("electron mass", electron_mass, T)
    charge = _require_finite_real("electron charge", electron_charge, T)
    isfinite(electron_charge) && electron_charge < 0 && charge < zero(T) ||
        throw(ArgumentError("electron charge must be finite and strictly negative"))
    speed = _require_finite_positive_real("c", c, T)
    mean_ex = _require_finite_real("initial mean longitudinal E", mean_electric_x, T)
    pressure =
        _require_finite_nonnegative_real("electron pressure coefficient", pressure_coefficient, T)
    iszero(pressure) &&
        !iszero(pressure_coefficient) &&
        throw(ArgumentError("nonzero electron pressure coefficient must be representable"))
    γ = if adiabatic_index === nothing
        zero(T)
    else
        iszero(pressure) ||
            throw(ArgumentError("choose either barotropic or adiabatic electron pressure"))
        value = _require_finite_real("electron adiabatic index", adiabatic_index, T)
        adiabatic_index > 1 && value > one(T) || throw(
            ArgumentError("electron adiabatic index must be representably greater than one"),
        )
        value
    end
    conductivity = _yee_electron_conductivity(electron_conductivity, T)
    flux_cap = if electron_heat_flux_cap === nothing
        nothing
    else
        ten_moment && !_yee_conductivity_inactive(conductivity) ||
            throw(ArgumentError("electron_heat_flux_cap requires ten-moment conduction"))
        isfinite(electron_heat_flux_cap) && _stored_positive(electron_heat_flux_cap) ||
            throw(ArgumentError("electron_heat_flux_cap must be finite and positive"))
        _require_finite_positive_real("electron_heat_flux_cap", electron_heat_flux_cap, T)
    end
    saturation = if electron_heat_flux_limit === nothing
        nothing
    else
        ten_moment && throw(
            ArgumentError(
                "electron_heat_flux_limit applies to scalar heat; use electron_heat_flux_cap " *
                "for ten-moment conduction",
            ),
        )
        !iszero(γ) && !_yee_conductivity_inactive(conductivity) || throw(
            ArgumentError(
                "electron_heat_flux_limit requires adiabatic electrons with positive conductivity",
            ),
        )
        isfinite(electron_heat_flux_limit) && _stored_positive(electron_heat_flux_limit) ||
            throw(ArgumentError("electron_heat_flux_limit must be finite and positive"))
        _require_finite_positive_real("electron_heat_flux_limit", electron_heat_flux_limit, T)
    end
    if ten_moment
        iszero(pressure) && iszero(γ) ||
            throw(ArgumentError("ten-moment electrons require their own tensor pressure law"))
    end
    isotropization_rate = _yee_ten_moment_rate(electron_isotropization_rate, ten_moment, T)
    gyrotropization = _yee_ten_moment_gyro_rate(electron_gyrotropization_rate, ten_moment, T)
    relaxation = if gyrotropization isa _YeeTenMomentGyrotropization
        _yee_ten_moment_relaxation_inactive(isotropization_rate) ? gyrotropization :
        _YeeTenMomentCombinedRelaxation(isotropization_rate, gyrotropization)
    else
        isotropization_rate
    end
    conduction = if _yee_conductivity_inactive(conductivity)
        nothing
    else
        (ten_moment || !iszero(γ)) || throw(
            ArgumentError("electron conductivity requires adiabatic or ten-moment pressure"),
        )
        heat_state() = ten_moment ? ntuple(_ -> zeros(T, n), Val(6)) : zeros(T, n)
        _YeeElectronConduction(
            conductivity,
            flux_cap,
            saturation,
            heat_state(),
            heat_state(),
            Ref(_yee_electron_initial_heat_history()),
        )
    end
    floats() = ntuple(_ -> zeros(T, n), 3)
    exact() = Vector{_YeeColdElectronQ}(undef, n)
    thermal() = iszero(γ) ? nothing : zeros(T, n)
    thermal_state = thermal()
    energy_stage = iszero(γ) ? nothing : exact()
    stage = _YeeColdElectronStage(
        zeros(T, n),
        thermal(),
        floats(),
        floats(),
        floats(),
        YeeFields(g),
        floats(),
        exact(),
        ntuple(_ -> exact(), 3),
        exact(),
        exact(),
        ntuple(_ -> exact(), 3),
        exact(),
        energy_stage,
    )
    kinetic_ions = _yee_fluid_ions(g, mobile_ions, ion_shape)
    tensor =
        ten_moment ? _yee_ten_moment_workspace(n, relaxation, conduction === nothing, T) : nothing
    return YeeColdElectronFluid(
        g,
        Tuple(ions),
        mass,
        charge,
        speed,
        mean_ex,
        pressure,
        γ,
        zeros(T, n),
        thermal_state,
        floats(),
        YeeFields(g),
        Ref(zero(T)),
        Ref(0),
        Ref(zero(T)),
        floats(),
        Ref{_YeeElectronHistory}(nothing),
        kinetic_ions,
        conduction,
        tensor,
        stage,
        _yee_cfl(g, speed),
        Threads.Atomic{Bool}(false),
    )
end

_barotropic_electrons(model) = !iszero(model.pressure_coefficient)
_adiabatic_electrons(model) = model.internal_energy !== nothing

function _electron_fluid_history_type(model)
    (_adiabatic_electrons(model) || model._tensor !== nothing) &&
        return _YeeAdiabaticElectronHistory
    return _barotropic_electrons(model) ? _YeeBarotropicElectronHistory : _YeeColdElectronHistory
end

maxwell_cfl(model::YeeColdElectronFluid) = model._cfl

function _cold_acquire(model)
    Threads.atomic_cas!(model._busy, false, true) == false ||
        throw(ArgumentError("cold-electron fluid already has an active operation"))
    return nothing
end

_cold_release(model) = (Threads.atomic_xchg!(model._busy, false); nothing)

function _cold_arithmetic(::Type{T}) where {T}
    Base.rounding(T) === RoundNearest && !Base.get_zero_subnormals() || throw(
        ArgumentError("cold-electron Yee stepping requires nearest rounding and gradual underflow"),
    )
    return nothing
end

@inline _cold_previous(i, n) = i == 1 ? n : i - 1
@inline _cold_next(i, n) = i == n ? 1 : i + 1

function _cold_storage(model)
    s = model._stage
    fluid_nodes = (
        model.density,
        model.momentum...,
        s.density,
        s.half...,
        s.advected...,
        s.momentum...,
        s.donor,
        s.specific_momentum...,
        s.specific_kinetic,
        s.flux,
        s.momentum_flux...,
        s.kinetic_flux,
    )
    nodes =
        _adiabatic_electrons(model) ?
        (fluid_nodes..., model.internal_energy, s.internal_energy, s.total_energy) : fluid_nodes
    conduction = model._conduction
    if conduction !== nothing
        nodes = (
            nodes...,
            _yee_heat_arrays(conduction.before)...,
            _yee_heat_arrays(conduction.candidate_before)...,
        )
    end
    nodes = (nodes..., _yee_ten_moment_arrays(model._tensor)...)
    for a in nodes
        length(a) == only(model.g.n) || throw(DimensionMismatch("cold-electron node storage"))
    end
    for f in (model.fields, s.fields)
        _yee_check_shape(f.E, model.g, true)
        _yee_check_shape(f.B, model.g, false)
    end
    for impulse in (model.last_impulse, s.impulse)
        _yee_check_shape(impulse, model.g, true)
    end
    arrays = (
        nodes...,
        model.fields.E...,
        model.fields.B...,
        s.fields.E...,
        s.fields.B...,
        model.last_impulse...,
        s.impulse...,
    )
    if model._ions === nothing
        _yee_check_independent_arrays(arrays)
    else
        _yee_fluid_ion_storage(model._ions, arrays)
    end
    model.time !== model.last_dt || throw(ArgumentError("cold-electron clock fields alias"))
    return nothing
end

function _cold_fields(fields, g)
    _yee_validate_fields(fields, g)
    bx = fields.B[1]
    all(x -> x == first(bx), bx) ||
        throw(ArgumentError("periodic 1D magnetic Gauss law requires constant longitudinal B"))
    return nothing
end

function _cold_fluid_data(density, momentum, n)
    length(density) == n && all(p -> length(p) == n, momentum) ||
        throw(DimensionMismatch("cold-electron density and momentum must match the grid"))
    all(x -> isfinite(x) && x > zero(x), density) ||
        throw(ArgumentError("cold-electron density must be finite and strictly positive"))
    all(_yee_all_finite, momentum) || throw(ArgumentError("cold-electron momentum must be finite"))
    return nothing
end

function _validate_adiabatic_internal(g, internal)
    length(internal) == only(g.n) && all(x -> isfinite(x) && x > zero(x), internal) || throw(
        ArgumentError(
            "adiabatic electron internal-energy density must be positive and finite at every node",
        ),
    )
    return nothing
end

function _adiabatic_internal_total(g, internal)
    _validate_adiabatic_internal(g, internal)
    return _exact_rational(only(g.dx)) * _exact_float_sum(internal)
end

function _cold_represent(::Type{T}, value, what) where {T}
    result = _from_exact(T, value)
    isfinite(result) || throw(ArgumentError("cold-electron $what exceeds the storage range"))
    return result
end

function _cold_copy_fields!(dest, source)
    for c = 1:3
        copyto!(dest.E[c], source.E[c])
        copyto!(dest.B[c], source.B[c])
    end
    return nothing
end

# Sum wide dyadic samples. Summing the unreduced physical fractions directly
# would grow a denominator involving every unrelated represented density.
# Round once per local kinetic/work sample using at least 128 significant bits.
function _cold_sample(value::_YeeColdElectronQ)
    iszero(value) && return value
    numerator_abs, d = abs(numerator(value)), denominator(value)
    binade = ndigits(numerator_abs; base = 2) - ndigits(d; base = 2)
    _compare_scaled(numerator_abs, Int128(0), d, Int128(binade)) < 0 && (binade -= 1)
    quantum = binade - 127
    a, b = quantum >= 0 ? (numerator_abs, d << quantum) : (numerator_abs << -quantum, d)
    quotient, remainder = divrem(a, b)
    twice = 2remainder
    if twice > b || (twice == b && isodd(quotient))
        quotient += 1
    end
    value < 0 && (quotient = -quotient)
    return quantum >= 0 ? (quotient << quantum) // BigInt(1) : quotient // (BigInt(1) << -quantum)
end

@inline _cold_vector(a, i) = ntuple(c -> _exact_rational(a[c][i]), 3)
@inline _cold_node_charge(model, density, q, i) =
    _exact_rational(model.ion_charge[i]) + q * _exact_rational(density[i])
@inline function _electron_fluid_integrated_charge(model, density, q, i, dx, ion_charge)
    local_charge = dx * _cold_node_charge(model, density, q, i)
    return ion_charge === nothing ? local_charge : local_charge + ion_charge[i]
end
@inline _cold_kinetic(p, n, mass) = sum(abs2, p) / (2mass * n)

function _cold_total_kinetic(model, density, momentum)
    mass = _exact_rational(model.electron_mass)
    return _exact_rational(only(model.g.dx)) * sum(
        i -> _cold_sample(
            _cold_kinetic(_cold_vector(momentum, i), _exact_rational(density[i]), mass),
        ),
        eachindex(density),
    )
end

_cold_total_field(model, fields) =
    _field_energy_rational(fields.E, fields.B, _exact_rational(model.c)^2, model.g.dx)

function _barotropic_total_internal(model, density)
    return _exact_rational(model.pressure_coefficient) *
           _exact_rational(only(model.g.dx)) *
           sum(n -> abs2(_exact_rational(n)), density)
end

function _cold_charge_balance(model, density, ex, ion_charge)
    q = _exact_rational(model.electron_charge)
    dx = _exact_rational(only(model.g.dx))
    # A field edit can preserve both field energy and total charge while
    # breaking Gauss's law. Check both charge receipts in the same traversal.
    charge = error = zero(_YeeColdElectronQ)
    left = _exact_rational(last(ex))
    for i in eachindex(density)
        right = _exact_rational(ex[i])
        local_charge = _electron_fluid_integrated_charge(model, density, q, i, dx, ion_charge)
        charge += local_charge
        error = max(error, abs(right - left - local_charge))
        left = right
    end
    return charge, error / dx
end

function _cold_history(model)
    history = model._history[]
    history === nothing && throw(ArgumentError("initialize the cold-electron fluid first"))
    history isa _electron_fluid_history_type(model) ||
        throw(ArgumentError("electron-fluid work history differs from its pressure policy"))
    return history
end

function _cold_clock_phase(time::T, step, last_dt::T) where {T}
    if iszero(step)
        isequal(time, zero(T)) && isequal(last_dt, zero(T)) ||
            throw(ArgumentError("unstepped cold-electron clock must start at zero time"))
    else
        step > 0 && isfinite(last_dt) && last_dt > zero(T) ||
            throw(ArgumentError("invalid cold-electron step or fixed timestep"))
        isequal(time, _fixed_step_replayed_time(last_dt, step)) ||
            throw(ArgumentError("cold-electron clock differs from its fixed-step history"))
    end
    return nothing
end

_electron_fluid_internal(model, density, internal, ::Type{_YeeColdElectronHistory}) = nothing
_electron_fluid_internal(model, density, internal, ::Type{_YeeBarotropicElectronHistory}) =
    _barotropic_total_internal(model, density)
_electron_fluid_internal(model, density, internal, ::Type{_YeeAdiabaticElectronHistory}) =
    _adiabatic_internal_total(model.g, internal)

_electron_fluid_live_internal(model, density, internal, ::_YeeColdElectronHistory) = nothing
function _electron_fluid_live_internal(model, density, internal, history::_YeeWarmElectronHistory)
    total = _electron_fluid_internal(model, density, internal, typeof(history))
    total == history.initial_internal + history.cumulative.internal_change ||
        throw(ArgumentError("electron-fluid internal energy differs from its work history"))
    return total
end

function _cold_live_energies(model, history, ion_charge = nothing)
    kinetic = _cold_total_kinetic(model, model.density, model.momentum)
    field = _cold_total_field(model, model.fields)
    charge, gauss = _cold_charge_balance(model, model.density, model.fields.E[1], ion_charge)
    kinetic == history.initial_kinetic + history.cumulative.kinetic_change &&
        field == history.initial_field + history.cumulative.field_change &&
        charge == history.initial_charge + history.cumulative.charge_change || throw(
        ArgumentError("cold-electron state and work history differ; reinitialize edited data"),
    )
    gauss == history.gauss_error ||
        throw(ArgumentError("cold-electron Gauss receipt differs from the stored fields"))
    internal = _electron_fluid_live_internal(
        model,
        model.density,
        _electron_fluid_pressure_state(model),
        history,
    )
    return kinetic, field, charge, internal
end

function _electron_fluid_internal_receipt(receipt)
    value = get(receipt, :internal, nothing)
    value isa _YeeColdElectronQ ||
        throw(ArgumentError("electron-fluid energy receipt lacks its internal energy"))
    return value
end

function _electron_fluid_initial_history(model, candidate, ion_charge)
    z = zero(_YeeColdElectronQ)
    kinetic = _cold_total_kinetic(model, model.density, model.momentum)
    field = _cold_total_field(model, candidate)
    _, gauss_error = _cold_charge_balance(model, model.density, candidate.E[1], ion_charge)
    history_type = _electron_fluid_history_type(model)
    if history_type === _YeeColdElectronHistory
        work = _YeeColdElectronWork(ntuple(_ -> z, 8))
        return _YeeColdElectronHistory(kinetic, field, z, work, work, z, gauss_error, z)
    end
    internal = _electron_fluid_internal(
        model,
        model.density,
        _electron_fluid_pressure_state(model),
        history_type,
    )
    work = _YeeBarotropicElectronWork(ntuple(_ -> z, 9))
    if history_type === _YeeAdiabaticElectronHistory
        return _YeeAdiabaticElectronHistory(
            kinetic,
            internal,
            field,
            z,
            work,
            work,
            z,
            gauss_error,
            z,
        )
    end
    return _YeeBarotropicElectronHistory(kinetic, internal, field, z, work, work, z, gauss_error, z)
end

function _cold_initial_electric!(
    ex,
    model::YeeColdElectronFluid{T},
    density,
    primitive,
    ion_charge = nothing,
) where {T}
    q = _exact_rational(model.electron_charge)
    dx = _exact_rational(only(model.g.dx))
    accumulated = zero(_YeeColdElectronQ)
    total = zero(_YeeColdElectronQ)
    for i in eachindex(primitive)
        accumulated += _electron_fluid_integrated_charge(model, density, q, i, dx, ion_charge)
        primitive[i] = accumulated
        total += accumulated
    end
    iszero(accumulated) || throw(
        ArgumentError("periodic cold-electron initialization requires exact total neutrality"),
    )
    offset = _exact_rational(model.mean_electric_x) - total / length(primitive)
    for i in eachindex(primitive)
        ex[i] = _cold_represent(T, primitive[i] + offset, "initial E")
    end
    return nothing
end

"""
    init!(model::YeeColdElectronFluid)

Start a synchronized trajectory from the current nodal density and momentum and
transverse fields. Impose the configured longitudinal E mean on the discrete
periodic Gauss primitive. The represented ion and electron charge must sum
exactly to zero before the longitudinal field is rounded. A successful call
resets the clock, current and work history. A failed call leaves them intact.
"""
function init!(model::YeeColdElectronFluid{T}) where {T}
    _cold_acquire(model)
    try
        _cold_arithmetic(T)
        _cold_storage(model)
        _cold_fluid_data(model.density, model.momentum, only(model.g.n))
        _cold_fields(model.fields, model.g)

        candidate = model._stage.fields
        _cold_copy_fields!(candidate, model.fields)
        ions = model._ions
        ion_charge = _yee_fluid_ion_charge!(ions, model.g)
        _cold_initial_electric!(candidate.E[1], model, model.density, model._stage.flux, ion_charge)

        history = _electron_fluid_initial_history(model, candidate, ion_charge)
        ion_history = _yee_fluid_initial_ion_history(ions)
        conduction = model._conduction
        heat = if conduction === nothing
            nothing
        else
            (; owner = conduction, history = _yee_electron_initial_heat_history())
        end
        tensor = model._tensor
        source_storage = tensor === nothing ? nothing : _yee_ten_moment_zero_source()
        copyto!(model.fields.E[1], candidate.E[1])
        for a in model.last_impulse
            fill!(a, zero(T))
        end
        model.time[] = zero(T)
        model.step[] = 0
        model.last_dt[] = zero(T)
        model._history[] = history
        _yee_fluid_publish_ions!(ions, ion_history, nothing)
        heat === nothing || _yee_fluid_publish_heat!(
            heat.owner,
            _electron_fluid_pressure_state(model),
            heat.history,
        )
        tensor === nothing || (tensor.source_storage[] = source_storage)
        return model
    finally
        _cold_release(model)
    end
end

@inline function _cold_node_magnetic(fields, i, left)
    return (
        _exact_rational(fields.B[1][i]),
        (_exact_rational(fields.B[2][left]) + _exact_rational(fields.B[2][i])) / 2,
        (_exact_rational(fields.B[3][left]) + _exact_rational(fields.B[3][i])) / 2,
    )
end

function _cold_force!(
    dest,
    source,
    density,
    fields,
    mass,
    q,
    half_dt,
    dx,
    ::Type{T};
    tensor_source = nothing,
) where {T}
    ratio = q / mass
    kinetic = zero(_YeeColdElectronQ)
    work = zero(_YeeColdElectronQ)
    thermal = zero(_YeeColdElectronQ)
    tensor_scale = tensor_source === nothing ? nothing : ratio * half_dt / 2
    for i in eachindex(density)
        left = _cold_previous(i, length(density))
        e = (
            (_exact_rational(fields.E[1][left]) + _exact_rational(fields.E[1][i])) / 2,
            _exact_rational(fields.E[2][i]),
            _exact_rational(fields.E[3][i]),
        )
        b = _cold_node_magnetic(fields, i, left)
        n = _exact_rational(density[i])
        p = _cold_vector(source, i)
        electric_force = map(x -> mass * n * x, e)
        ideal = first(_boris_kick_parts(p..., electric_force..., b..., ratio, half_dt))
        for c = 1:3
            dest[c][i] =
                ideal[c] == p[c] ? source[c][i] : _cold_represent(T, ideal[c], "kick momentum")
        end
        kinetic += _cold_sample(_cold_kinetic(_cold_vector(dest, i), n, mass))
        # The Cayley rotation has zero dot product with centered momentum.
        electric_work = ratio * half_dt * sum(c -> e[c] * (ideal[c] + p[c]), 1:3) / 2
        work += _cold_sample(electric_work)
        if tensor_source !== nothing
            destination, previous, retention = tensor_source
            thermal += _yee_ten_moment_source_row!(
                destination,
                previous,
                i,
                b,
                tensor_scale,
                retention,
                n,
                T,
            )
        end
    end
    budget = (kinetic = dx * kinetic, work = dx * work)
    return tensor_source === nothing ? budget : merge(budget, (internal = dx * thermal,))
end

function _electron_fluid_transport_row!(s, i, ni, h, dx, mass, q, materialize, ::Type{T}) where {T}
    left = _cold_previous(i, length(s.density))
    ideal_n = ni - (s.flux[i] - s.flux[left]) / dx
    new_n = _cold_represent(T, ideal_n, "transport density")
    new_n > zero(T) ||
        throw(ArgumentError("electron-fluid transport density must remain positive in storage"))
    s.density[i] = new_n
    half_p = _cold_vector(s.half, i)
    ideal_p = ntuple(3) do c
        flux = s.momentum_flux[c]
        half_p[c] - (flux[i] - flux[left]) / dx
    end
    for c = 1:3
        s.advected[c][i] =
            ideal_p[c] == half_p[c] ? s.half[c][i] :
            _cold_represent(T, ideal_p[c], "transport momentum")
    end
    stored_p = _cold_vector(s.advected, i)
    if materialize
        for c = 2:3
            impulse = q * h * (half_p[c] + stored_p[c]) / (2mass)
            s.impulse[c][i] = _cold_represent(T, impulse, "transverse current impulse")
        end
    end
    return ideal_n, ideal_p, _cold_sample(_cold_kinetic(stored_p, _exact_rational(new_n), mass))
end

# Each face has one displacement a = h*(u_i + u_j)/2. Its sign selects the donor
# of the number flux M = a*n. The faces also swap equal amounts Z of fluid, which
# carry momentum and kinetic energy but no net number or charge. With D = h*max|u|,
#     Z = min(n_i, n_j) * (D - |a|)^2 / (4D),
# so the velocity diffusion |a| + 2Z/n is a^2/(2D) + D/2. The donor term alone has
# a kink at a = 0. It leaves an O(dx) velocity jump across a sign change and hence
# a density error there that does not vanish with dx.
#
# A node sends at most n*(a_r + D)^2/(4D) right and n*(D - a_l)^2/(4D) left. Both
# faces share its velocity, so the sum is at most 5*D*n/4. The check below uses the
# actual amounts. It leaves every node a positive share of its own fluid, and the
# new state is then a convex mixture with nonnegative kinetic loss.
function _cold_transport!(model::YeeColdElectronFluid{T}, h, dx, mass, q) where {T}
    s = model._stage
    n = model.density
    count = length(n)
    materialize = model._ions === nothing
    for i in eachindex(n)
        ni = _exact_rational(n[i])
        p = _cold_vector(s.half, i)
        s.donor[i] = h * p[1] / (mass * ni)
        abs(s.donor[i]) < dx ||
            throw(ArgumentError("cold-electron donor transport requires dt*abs(u_x) < dx"))
        for c = 1:3
            s.specific_momentum[c][i] = p[c] / ni
        end
        s.specific_kinetic[i] = _cold_kinetic(p, ni, mass) / ni
    end
    # Represented displacements keep the number flux dyadic.
    displacement(value) = _exact_rational(_cold_represent(T, value, "transport displacement"))
    largest = displacement(maximum(abs, s.donor))
    function check_share(i, outgoing)
        outgoing < dx * _exact_rational(n[i]) ||
            throw(ArgumentError("cold-electron face mixing exhausts a node; reduce dt"))
        return nothing
    end
    first_rightward = leftward = zero(_YeeColdElectronQ)
    for i in eachindex(n)
        right = _cold_next(i, count)
        ni, nr = _exact_rational(n[i]), _exact_rational(n[right])
        a = displacement((s.donor[i] + s.donor[right]) / 2)
        s.flux[i] = a * (a > 0 ? ni : nr)
        swap =
            iszero(largest) ? zero(a) :
            min(ni, nr) * displacement((largest - abs(a))^2 / (4 * largest))
        rightward = max(s.flux[i], 0) + swap
        # Here `leftward` still holds the amount sent through the left face.
        i == 1 ? (first_rightward = rightward) : check_share(i, rightward + leftward)
        leftward = max(-s.flux[i], 0) + swap
        for c = 1:3
            p = s.specific_momentum[c]
            s.momentum_flux[c][i] = rightward * p[i] - leftward * p[right]
        end
        k = s.specific_kinetic
        s.kinetic_flux[i] = rightward * k[i] - leftward * k[right]
        # The same integrated number flux drives density and longitudinal Maxwell.
        materialize &&
            (s.impulse[1][i] = _cold_represent(T, q * s.flux[i], "longitudinal current impulse"))
    end
    check_share(1, first_rightward + leftward)

    kinetic = zero(_YeeColdElectronQ)
    loss = zero(_YeeColdElectronQ)
    for i in eachindex(n)
        left = _cold_previous(i, count)
        ni = _exact_rational(n[i])
        ideal_n, ideal_p, stored_kinetic =
            _electron_fluid_transport_row!(s, i, ni, h, dx, mass, q, materialize, T)
        arriving_energy =
            ni * s.specific_kinetic[i] - (s.kinetic_flux[i] - s.kinetic_flux[left]) / dx
        mixing_loss = arriving_energy - _cold_kinetic(ideal_p, ideal_n, mass)
        mixing_loss >= 0 || error("cold-electron donor mixing violated kinetic convexity")
        loss += _cold_sample(mixing_loss)
        kinetic += stored_kinetic
    end
    return (kinetic = dx * kinetic, loss = dx * loss)
end

function _electron_fluid_sound_squared(model, density, internal, mass)
    if internal !== nothing
        γ = _exact_rational(model.adiabatic_index)
        max_specific_internal = maximum(eachindex(density)) do i
            _exact_rational(internal[i]) / _exact_rational(density[i])
        end
        return γ * (γ - 1) * max_specific_internal / mass
    end
    _barotropic_electrons(model) || return zero(_YeeColdElectronQ)
    return 2 * _exact_rational(model.pressure_coefficient) * _exact_rational(maximum(density)) /
           mass
end

function _electron_fluid_pressure_fluxes!(
    model::YeeColdElectronFluid{T},
    h,
    dx,
    mass,
    q,
    sound_squared,
) where {T}
    s, density = model._stage, model.density
    pressure, energy = s.specific_kinetic, s.total_energy
    materialize = model._ions === nothing
    speed = _scaled_positive_rational_root(T, sound_squared, RoundUp) + maximum(abs, s.donor)
    # At h*a < dx, each Lax–Friedrichs row is a convex combination of U_i
    # and two shifted neighbor states U ± F(U)/a. Those states have n > 0.
    # For an ideal gas their internal energy is e*(1±u/a) - p²/(2ρ*a²*(1±u/a)),
    # which is positive since a - |u| >= sqrt(γ*p/ρ), γ > 1.
    h * speed < dx || throw(
        ArgumentError("electron pressure transport requires dt*(max|u_x|+max sound speed) < dx"),
    )
    half = h / 2
    first_n, first_p = _exact_rational(first(density)), _cold_vector(s.half, 1)
    left_n, left_p = first_n, first_p
    for i in eachindex(density)
        j = _cold_next(i, length(density))
        right_n, right_p =
            j == 1 ? (first_n, first_p) : (_exact_rational(density[j]), _cold_vector(s.half, j))
        ul, ur = s.donor[i], s.donor[j]
        s.flux[i] = half * ((left_p[1] + right_p[1]) / mass - speed * (right_n - left_n))
        summed_pressure = pressure[i] + pressure[j]
        for c = 1:3
            flux = left_p[c] * ul + right_p[c] * ur - speed * (right_p[c] - left_p[c])
            s.momentum_flux[c][i] = half * (c == 1 ? flux + summed_pressure : flux)
        end
        if energy !== nothing
            gl, gr = energy[i], energy[j]
            s.kinetic_flux[i] =
                half * (ul * (gl + pressure[i]) + ur * (gr + pressure[j]) - speed * (gr - gl))
        end
        materialize &&
            (s.impulse[1][i] = _cold_represent(T, q * s.flux[i], "longitudinal current impulse"))
        left_n, left_p = right_n, right_p
    end
    return nothing
end

function _barotropic_transport!(
    model::YeeColdElectronFluid{T},
    h,
    dx,
    mass,
    q,
    sound_squared,
) where {T}
    s, density = model._stage, model.density
    κ = _exact_rational(model.pressure_coefficient)
    materialize = model._ions === nothing
    for i in eachindex(density)
        ni = _exact_rational(density[i])
        s.donor[i] = _exact_rational(s.half[1][i]) / (mass * ni)
        s.specific_kinetic[i] = κ * ni^2
    end
    _electron_fluid_pressure_fluxes!(model, h, dx, mass, q, sound_squared)

    kinetic = internal = ideal_energy = zero(_YeeColdElectronQ)
    for i in eachindex(density)
        ni = _exact_rational(density[i])
        ideal_n, ideal_p, stored_kinetic =
            _electron_fluid_transport_row!(s, i, ni, h, dx, mass, q, materialize, T)
        kinetic += stored_kinetic
        internal += κ * abs2(_exact_rational(s.density[i]))
        ideal_energy += _cold_sample(_cold_kinetic(ideal_p, ideal_n, mass)) + κ * ideal_n^2
    end
    return (kinetic = dx * kinetic, internal = dx * internal, ideal_energy = dx * ideal_energy)
end

function _adiabatic_transport!(
    model::YeeColdElectronFluid{T},
    h,
    dx,
    mass,
    q,
    sound_squared,
) where {T}
    s, density = model._stage, model.density
    γ_minus_one = _exact_rational(model.adiabatic_index) - 1
    materialize = model._ions === nothing
    for i in eachindex(density)
        ni = _exact_rational(density[i])
        p = _cold_vector(s.half, i)
        internal = _exact_rational(model.internal_energy[i])
        s.donor[i] = p[1] / (mass * ni)
        s.specific_kinetic[i] = γ_minus_one * internal
        s.total_energy[i] = internal + _cold_kinetic(p, ni, mass)
    end
    _electron_fluid_pressure_fluxes!(model, h, dx, mass, q, sound_squared)

    kinetic = zero(_YeeColdElectronQ)
    for i in eachindex(density)
        left = _cold_previous(i, length(density))
        ni = _exact_rational(density[i])
        ideal_n, ideal_p, stored_kinetic =
            _electron_fluid_transport_row!(s, i, ni, h, dx, mass, q, materialize, T)
        energy = s.total_energy[i] - (s.kinetic_flux[i] - s.kinetic_flux[left]) / dx
        internal = energy - _cold_kinetic(ideal_p, ideal_n, mass)
        stored = _cold_represent(T, internal, "transport internal energy")
        stored > zero(T) || throw(
            ArgumentError("adiabatic electron internal energy must remain positive in storage"),
        )
        s.internal_energy[i] = stored
        kinetic += stored_kinetic
    end
    return (kinetic = dx * kinetic, internal = dx * _exact_float_sum(s.internal_energy))
end

# A signed face transfer is positive from node i to i+1. The left face of
# node 1 is the last face on the ring, also for the two-node Yee mesh.
# `saturation` is nothing or the exact α²/mₑ of the harmonic hot-donor cap.
# Returns the exact storage work and the largest squared face cap fraction.
function _yee_electron_heat_map(
    visit,
    before,
    density,
    γ,
    conductivity,
    h,
    dx,
    ::Type{T};
    saturation = nothing,
    fields = nothing,
) where {T}
    Q = _exact_rational
    count = length(before)
    γ_minus_one = Q(γ) - 1
    # Temperature is (γ-1)*e/n. Factor γ-1 out of the two face temperatures
    # before their difference. The classical coefficients bound the capped ones.
    factor = h * γ_minus_one / dx
    parameters = if conductivity isa NamedTuple
        fields === nothing && throw(ArgumentError("field-aligned heat requires Yee fields"))
        _yee_aligned_heat_parameters(conductivity, fields, factor)
    else
        uniform_coefficient = factor * Q(conductivity)
        2 * uniform_coefficient < dx * Q(minimum(density)) || throw(
            ArgumentError(
                "electron conduction requires 2*dt*electron_conductivity*(γ-1) < dx^2*min(density)",
            ),
        )
        uniform_coefficient
    end
    # The integrated hot-side cap is dt*α*pₑ*sqrt(θ/mₑ). With pₑ=(γ-1)e and
    # θ=(γ-1)s, its square is dt²(α²/mₑ)(γ-1)³e²s for the hotter row (e,s).
    cap_scale = saturation === nothing ? nothing : h^2 * saturation * γ_minus_one^3
    exact_zero = zero(_YeeColdElectronQ)
    function face(i, left, right)
        coefficient = if parameters isa NamedTuple
            theta =
                parameters.reference === nothing ? nothing :
                γ_minus_one * (left.specific_internal + right.specific_internal) / 2
            _yee_aligned_heat_coefficient(parameters, fields, i, theta, T)
        else
            parameters
        end
        classical = coefficient * (left.specific_internal - right.specific_internal)
        if cap_scale === nothing || iszero(classical)
            return (; coefficient, transfer = classical, fraction = exact_zero)
        end
        hot = left.specific_internal > right.specific_internal ? left : right
        cap = _scaled_positive_rational_root(
            T,
            cap_scale * hot.energy^2 * hot.specific_internal,
            RoundDown,
        )
        transfer = classical * cap / (cap + abs(classical))
        fraction = (transfer / cap)^2
        fraction < 1 || error("electron heat transfer exceeded its hot-donor cap")
        return (; coefficient, transfer, fraction)
    end
    function thermal_row(i)
        energy = Q(before[i])
        n = Q(density[i])
        return (; energy, n, specific_internal = energy / n)
    end
    first_row, last_row = thermal_row(1), thermal_row(count)
    closing_face = face(count, last_row, first_row)
    peak = exact_zero
    incoming = closing_face
    current = first_row
    stored_change = exact_zero
    for i in eachindex(before)
        right = i == count ? first_row : i == count - 1 ? last_row : thermal_row(i + 1)
        old = current.energy
        outgoing = i == count ? closing_face : face(i, current, right)
        if parameters isa NamedTuple
            incoming.coefficient + outgoing.coefficient < dx * current.n ||
                throw(ArgumentError("field-aligned heat exceeds its diffusion bound at node $i"))
        end
        peak = max(peak, outgoing.fraction)
        ideal = old + (incoming.transfer - outgoing.transfer) / dx
        stored = ideal == old ? before[i] : _cold_represent(T, ideal, "conductive internal energy")
        stored > zero(T) || throw(
            ArgumentError("electron conductive internal energy must remain positive in storage"),
        )
        visit(i, stored, outgoing.transfer, outgoing.coefficient)
        stored != before[i] && (stored_change += Q(stored) - old)
        incoming, current = outgoing, right
    end
    # The exact divergence telescopes. Only the final storage can change
    # the global energy in this source step.
    return (storage = dx * stored_change, cap_fraction_squared = peak)
end

_yee_electron_heat_saturation(model, work) =
    work.saturation === nothing ? nothing :
    _exact_rational(work.saturation)^2 / _exact_rational(model.electron_mass)

function _yee_fluid_stage_heat!(model::YeeColdElectronFluid{T}, work, h, dx, fields) where {T}
    stage = model._stage
    before = work.candidate_before
    copyto!(before, stage.internal_energy)
    heat = _yee_electron_heat_map(
        before,
        stage.density,
        model.adiabatic_index,
        work.coefficient,
        h,
        dx,
        T;
        saturation = _yee_electron_heat_saturation(model, work),
        fields,
    ) do i, stored, _energy, _coefficient
        stage.internal_energy[i] = stored
    end
    return _yee_fluid_heat_receipt(work, heat.storage), stage.internal_energy
end

_yee_fluid_heat_receipt(work, storage) = (
    last_storage_energy = storage,
    cumulative_storage_energy = work.history[].cumulative_storage_energy + storage,
)
_yee_heat_arrays(a::AbstractVector) = (a,)
_yee_heat_arrays(a::Tuple) = a
_yee_heat_copy!(dst::AbstractVector, src) = copyto!(dst, src)
_yee_heat_copy!(dst::Tuple, src) = foreach(copyto!, dst, src)

function _yee_fluid_publish_heat!(
    work::_YeeElectronConduction,
    before,
    history::_YeeElectronHeatHistory,
)
    _yee_heat_copy!(work.before, before)
    work.history[] = history
    return nothing
end

function _yee_fluid_validate_heat(
    visit,
    model::YeeColdElectronFluid{T},
    work,
    before,
    history,
    density,
    internal,
    dt,
    step;
    fields,
) where {T}
    _validate_adiabatic_internal(model.g, before)
    all(isfinite, history) ||
        throw(ArgumentError("electron conductive storage receipts must be finite"))
    if iszero(step)
        isequal(dt, zero(T)) && all(iszero, history) && isequal(before, internal) || throw(
            ArgumentError("unstepped electron conductive history must match its initial state"),
        )
        return zero(_YeeColdElectronQ)
    end
    isfinite(dt) && dt > zero(T) ||
        throw(ArgumentError("electron conductive history requires a finite positive timestep"))
    h, dx = _exact_rational(dt), _exact_rational(only(model.g.dx))
    heat = _yee_electron_heat_map(
        before,
        density,
        model.adiabatic_index,
        work.coefficient,
        h,
        dx,
        T;
        saturation = _yee_electron_heat_saturation(model, work),
        fields,
    ) do i, stored, face_energy, coefficient
        isequal(stored, internal[i]) || throw(
            ArgumentError("electron conductive internal energy differs from its face update"),
        )
        visit(i, face_energy, coefficient)
    end
    storage = heat.storage
    storage == history.last_storage_energy &&
        (step != 1 || storage == history.cumulative_storage_energy) ||
        throw(ArgumentError("electron conductive storage receipts differ from their heat update"))
    # The largest squared hot-donor cap fraction, zero for linear heat.
    return heat.cap_fraction_squared
end

function _cold_charge_stage(model, dx, q, ions)
    s = model._stage
    old_x, new_x = model.fields.E[1], s.fields.E[1]
    impulse = s.impulse[1]
    count = length(s.density)
    z = zero(_YeeColdElectronQ)
    charge_change, continuity_max, gauss_max, ampere_max = z, z, z, z

    # Begin with the upper periodic edge, which is also the left edge of node 1.
    previous_impulse = _exact_rational(impulse[count])
    previous_field = _exact_rational(new_x[count])
    for i in eachindex(s.density)
        j = _exact_rational(impulse[i])
        field = _exact_rational(new_x[i])
        ampere = field - _exact_rational(old_x[i]) + j
        delta = q * (_exact_rational(s.density[i]) - _exact_rational(model.density[i]))
        rho = _cold_node_charge(model, s.density, q, i)
        if ions !== nothing
            delta += (ions.after[i] - ions.before[i]) / dx
            rho += ions.after[i] / dx
        end
        continuity = delta + (j - previous_impulse) / dx
        gauss = (field - previous_field) / dx - rho
        charge_change += delta
        continuity_max = max(continuity_max, abs(continuity))
        gauss_max = max(gauss_max, abs(gauss))
        ampere_max = max(ampere_max, abs(ampere))
        previous_impulse, previous_field = j, field
    end
    return (
        charge_change = dx * charge_change,
        continuity = continuity_max,
        gauss = gauss_max,
        ampere = ampere_max,
    )
end

function _cold_rest_limit(density, h, dx, c, q, mass, ion_frequency)
    # At uniform rest both transverse magnetic and electron momenta get
    # centered half kicks. Their feedback on E adds the squared Yee and
    # cold-plasma frequencies in the resulting oscillator.
    frequency_squared = (2c / dx)^2 + q^2 * _exact_rational(maximum(density)) / mass + ion_frequency
    h^2 * frequency_squared < 4 ||
        throw(ArgumentError("dt must be below the coupled cold-plasma and Yee rest limit"))
    return nothing
end

function _electron_fluid_rest_limit(density, h, dx, c, q, mass, ion_frequency, sound_squared)
    _cold_rest_limit(density, h, dx, c, q, mass, ion_frequency)
    iszero(sound_squared) && return nothing
    frequency_squared =
        4 * sound_squared / dx^2 + q^2 * _exact_rational(maximum(density)) / mass + ion_frequency
    h^2 * frequency_squared < 4 ||
        throw(ArgumentError("dt must be below the coupled plasma and acoustic rest limit"))
    return nothing
end

function _electron_fluid_step_history(
    old::_YeeColdElectronHistory,
    common,
    transport,
    kicked_energy,
    old_internal,
    charge;
    tensor_energy = nothing,
)
    last = _YeeColdElectronWork((
        common.kinetic,
        common.field,
        common.lorentz,
        common.kick,
        transport.loss,
        transport.kinetic - kicked_energy + transport.loss,
        common.field_source,
        charge.charge_change,
    ))
    cumulative = _YeeColdElectronWork(map(+, Tuple(old.cumulative), Tuple(last)))
    return _YeeColdElectronHistory(
        old.initial_kinetic,
        old.initial_field,
        old.initial_charge,
        last,
        cumulative,
        charge.continuity,
        charge.gauss,
        charge.ampere,
    )
end

function _electron_fluid_step_history(
    old::_YeeWarmElectronHistory,
    common,
    transport,
    kicked_energy,
    old_internal,
    charge;
    tensor_energy = nothing,
)
    # The Euler face energy fluxes cancel exactly around the ring. The sampled
    # kick kinetic total is the baseline for its storage receipt.
    transport_work =
        old isa _YeeAdiabaticElectronHistory ? zero(_YeeColdElectronQ) :
        transport.ideal_energy - kicked_energy - old_internal
    before_transport = tensor_energy === nothing ? old_internal : tensor_energy.first
    final_internal = tensor_energy === nothing ? transport.internal : tensor_energy.final
    last = _YeeBarotropicElectronWork((
        common.kinetic,
        final_internal - old_internal,
        common.field,
        common.lorentz,
        common.kick,
        transport_work,
        transport.kinetic + transport.internal - kicked_energy - before_transport - transport_work,
        common.field_source,
        charge.charge_change,
    ))
    cumulative = _YeeBarotropicElectronWork(map(+, Tuple(old.cumulative), Tuple(last)))
    return typeof(old)(
        old.initial_kinetic,
        old.initial_internal,
        old.initial_field,
        old.initial_charge,
        last,
        cumulative,
        charge.continuity,
        charge.gauss,
        charge.ampere,
    )
end

"""
    step!(model::YeeColdElectronFluid, dt)

Advance the coupled electron fluid and Maxwell fields by a constant timestep.
The first accepted step fixes `dt` for the trajectory. The electric stage receives
the signed face density flux and the transverse fluid current. Failed steps
leave all public state and history intact. Returns the model.
"""
function step!(model::YeeColdElectronFluid{T}, dt::Real) where {T}
    _cold_acquire(model)
    try
        old = _cold_history(model)
        _cold_arithmetic(T)
        _cold_storage(model)
        _cold_fluid_data(model.density, model.momentum, only(model.g.n))
        _cold_fields(model.fields, model.g)
        dtT = _require_finite_positive_real("dt", dt, T)
        _cold_clock_phase(model.time[], model.step[], model.last_dt[])
        if !iszero(model.step[]) && !isequal(dtT, model.last_dt[])
            throw(ArgumentError("cold-electron time step is fixed after the first accepted step"))
        end
        time, step = _validated_step_clock(model.time[], model.step[], dtT)
        h, dx = _exact_rational(dtT), _exact_rational(only(model.g.dx))
        mass, q = _exact_rational(model.electron_mass), _exact_rational(model.electron_charge)
        c = _exact_rational(model.c)
        ions = model._ions
        ion_charge = _yee_fluid_ion_charge!(ions, model.g)
        ion_frequency = _yee_fluid_ion_frequency(ions === nothing ? nothing : ions.species, dx)
        old_kinetic, old_field, _, old_internal = _cold_live_energies(model, old, ion_charge)
        incoming_sound = _electron_fluid_sound_squared(
            model,
            model.density,
            _electron_fluid_pressure_state(model),
            mass,
        )
        _electron_fluid_rest_limit(model.density, h, dx, c, q, mass, ion_frequency, incoming_sound)
        old_ion_energy = ions === nothing ? nothing : _yee_fluid_live_ion_energy(ions)

        s = model._stage
        tensor = model._tensor
        half_dt = h / 2
        retention =
            tensor === nothing ? nothing :
            _yee_ten_moment_deviator_retention(tensor.pressure_relaxation, half_dt)
        first_pressure = tensor === nothing ? nothing : (tensor.half, tensor.pressure, retention)
        first_kick = _cold_force!(
            s.half,
            model.momentum,
            model.density,
            model.fields,
            mass,
            q,
            half_dt,
            dx,
            T;
            tensor_source = first_pressure,
        )
        transport = if tensor !== nothing
            sound = _electron_fluid_sound_squared(model, model.density, tensor.half, mass)
            sound > incoming_sound && _electron_fluid_rest_limit(
                model.density,
                h,
                dx,
                c,
                q,
                mass,
                ion_frequency,
                sound,
            )
            _yee_ten_moment_transport!(model, h, dx, mass, q, sound)
        elseif _adiabatic_electrons(model)
            _adiabatic_transport!(model, h, dx, mass, q, incoming_sound)
        elseif _barotropic_electrons(model)
            _barotropic_transport!(model, h, dx, mass, q, incoming_sound)
        else
            _cold_transport!(model, h, dx, mass, q)
        end
        first_ion_work = if ions === nothing
            nothing
        else
            value = _yee_fluid_ion_drift!(ions, model.fields, model.g, h, dx)
            _yee_fluid_sum_impulses!(model, ions, h, mass, q)
            value
        end
        _yee_validate_impulse(s.impulse, model.g)
        _yee_candidate_step!(s.fields, model.fields, model.g, dtT, model.c, s.impulse)
        _cold_fields(s.fields, model.g)
        # Field-aligned heat uses the Maxwell candidate before the final kick.
        advected_pressure = tensor === nothing ? s.internal_energy : tensor.advected
        outgoing_sound = _electron_fluid_sound_squared(model, s.density, advected_pressure, mass)
        conduction = model._conduction
        heat = if conduction === nothing
            nothing
        else
            heat_history, advected_pressure =
                _yee_fluid_stage_heat!(model, conduction, h, dx, s.fields)
            transport = merge(
                transport,
                (
                    internal = _electron_fluid_internal_receipt(transport) +
                               heat_history.last_storage_energy,
                ),
            )
            conducted_sound =
                _electron_fluid_sound_squared(model, s.density, advected_pressure, mass)
            outgoing_sound = max(outgoing_sound, conducted_sound)
            (; owner = conduction, history = heat_history::_YeeElectronHeatHistory)
        end
        _electron_fluid_rest_limit(s.density, h, dx, c, q, mass, ion_frequency, outgoing_sound)
        second_pressure =
            tensor === nothing ? nothing : (tensor.candidate, advected_pressure, retention)
        final_kick = _cold_force!(
            s.momentum,
            s.advected,
            s.density,
            s.fields,
            mass,
            q,
            half_dt,
            dx,
            T;
            tensor_source = second_pressure,
        )
        tensor_energy = source_storage = nothing
        tensor_storage = zero(_YeeColdElectronQ)
        if tensor !== nothing
            final_sound = _electron_fluid_sound_squared(model, s.density, tensor.candidate, mass)
            _electron_fluid_rest_limit(s.density, h, dx, c, q, mass, ion_frequency, final_sound)
            tensor_energy = (
                first = _electron_fluid_internal_receipt(first_kick),
                final = _electron_fluid_internal_receipt(final_kick),
            )
            last = (
                tensor_energy.first - old_internal,
                tensor_energy.final - _electron_fluid_internal_receipt(transport),
            )
            tensor_storage = sum(last)
            source_storage = (; last, cumulative = map(+, tensor.source_storage[].cumulative, last))
        end

        charge = _cold_charge_stage(model, dx, q, ions)
        lorentz = first_kick.work + final_kick.work
        field_source =
            _yee_source_work_rational(model.fields.E, s.fields.E, s.impulse, only(model.g.dx))
        ion_history = if ions === nothing
            nothing
        else
            _yee_fluid_ion_finish!(
                model,
                ions,
                old_ion_energy,
                first_ion_work,
                field_source,
                h,
                dx,
                mass,
                q,
            )
        end
        common = (
            kinetic = final_kick.kinetic - old_kinetic,
            field = _cold_total_field(model, s.fields) - old_field,
            lorentz = lorentz,
            kick = first_kick.kinetic - old_kinetic + final_kick.kinetic - transport.kinetic -
                   lorentz + tensor_storage,
            field_source = field_source,
        )
        history = _electron_fluid_step_history(
            old,
            common,
            transport,
            first_kick.kinetic,
            old_internal,
            charge;
            tensor_energy,
        )

        if tensor !== nothing
            _yee_ten_moment_publish_inputs!(tensor, model.density, model.fields, advected_pressure)
        end
        copyto!(model.density, s.density)
        _adiabatic_electrons(model) && copyto!(model.internal_energy, s.internal_energy)
        if tensor !== nothing
            foreach(copyto!, tensor.pressure, tensor.candidate)
            tensor.source_storage[] = source_storage
        end
        for c = 1:3
            copyto!(model.momentum[c], s.momentum[c])
            copyto!(model.last_impulse[c], s.impulse[c])
        end
        _cold_copy_fields!(model.fields, s.fields)
        model.time[] = time
        model.step[] = step
        model.last_dt[] = dtT
        model._history[] = history
        _yee_fluid_publish_ions!(ions, ion_history, ions === nothing ? nothing : ions.candidate)
        heat === nothing ||
            _yee_fluid_publish_heat!(heat.owner, heat.owner.candidate_before, heat.history)
        return model
    finally
        _cold_release(model)
    end
end

function _cold_work_diagnostics(work::_YeeColdElectronWork)
    return merge(
        work,
        (
            field_residual = work.field_change + work.field_source,
            force_source_residual = work.lorentz_work - work.field_source,
            physical_total_change = work.kinetic_change + work.field_change,
        ),
    )
end

function _cold_work_diagnostics(work::_YeeBarotropicElectronWork)
    return merge(
        work,
        (
            field_residual = work.field_change + work.field_source,
            force_source_residual = work.lorentz_work - work.field_source,
            physical_total_change = work.kinetic_change + work.internal_change + work.field_change,
        ),
    )
end

function _yee_fluid_heat_diagnostics(model, work)
    history = work.history[]
    face_energy = zeros(_YeeColdElectronQ, only(model.g.n))
    dt = model.last_dt[]
    duration = _exact_rational(dt)
    face_conductivity =
        _yee_field_aligned_heat(work) ? zeros(_YeeColdElectronQ, length(face_energy)) : nothing
    scale =
        face_conductivity === nothing || iszero(duration) ? zero(_YeeColdElectronQ) :
        _exact_rational(only(model.g.dx)) /
        (duration * (_exact_rational(model.adiabatic_index) - 1))
    peak = _yee_fluid_validate_heat(
        model,
        work,
        work.before,
        history,
        model.density,
        model.internal_energy,
        dt,
        model.step[];
        fields = model.fields,
    ) do i, energy, coefficient
        face_energy[i] = energy
        face_conductivity === nothing || (face_conductivity[i] = scale * coefficient)
    end
    report = merge(history, (last_face_energy = face_energy, last_duration = duration))
    if face_conductivity !== nothing
        report = merge(report, (last_face_classical_conductivity = face_conductivity,))
    end
    work.saturation === nothing && return report
    return merge(report, (last_max_cap_fraction_squared = peak,))
end

"""
    yee_cold_electron_diagnostics(model)

Return signed field, Lorentz, transport and storage terms for the last accepted
step and cumulatively, with separate maximum absolute represented continuity,
Gauss and longitudinal Ampère residuals. Work is per unit transverse area and
positive field source work leaves the field. Values are rational to retain
range and cancellation in the diagnostic totals. The local non-dyadic fluid
energy/work samples are rounded before accumulation.
With electron conduction, `conduction.last_face_energy[i]` is the signed
last transfer from node `i` to the next periodic node, before nodal rounding.
A field-aligned scalar conductor reports its projected
`last_face_classical_conductivity` before saturation.
A saturated scalar conductor also reports `last_max_cap_fraction_squared`,
the largest exact `(H/H_cap)^2` of the last heat map, replayed from storage.
"""
function yee_cold_electron_diagnostics(model::YeeColdElectronFluid)
    _cold_acquire(model)
    try
        _cold_arithmetic(eltype(model.density))
        _cold_storage(model)
        _cold_fluid_data(model.density, model.momentum, only(model.g.n))
        _cold_fields(model.fields, model.g)
        history = deepcopy(_cold_history(model))
        _cold_clock_phase(model.time[], model.step[], model.last_dt[])
        ions = model._ions
        ion_charge = _yee_fluid_ion_charge!(ions, model.g)
        kinetic, field, charge, internal = _cold_live_energies(model, history, ion_charge)
        result = (
            time = model.time[],
            step = model.step[],
            kinetic_energy = kinetic,
            field_energy = field,
            charge = charge,
            last = _cold_work_diagnostics(history.last),
            cumulative = _cold_work_diagnostics(history.cumulative),
            continuity_error = history.continuity_error,
            gauss_error = history.gauss_error,
            longitudinal_ampere_error = history.longitudinal_ampere_error,
        )
        internal === nothing || (result = merge(result, (internal_energy = internal,)))
        conduction = model._conduction
        if conduction !== nothing
            heat = _yee_fluid_heat_diagnostics(model, conduction)
            result = merge(result, (conduction = heat,))
        end
        tensor = model._tensor
        if tensor !== nothing
            receipt = deepcopy(tensor.source_storage[])
            if tensor.source_inputs !== nothing
                _yee_ten_moment_validate_source_inputs(
                    model,
                    _yee_ten_moment_completed_inputs(tensor, model.step[]),
                    tensor.pressure,
                    model.density,
                    model.fields,
                    model.last_dt[],
                    model.step[],
                    receipt,
                    history,
                )
            end
            relaxation = tensor.pressure_relaxation
            result = if _yee_ten_moment_relaxation_inactive(relaxation)
                merge(result, (tensor_rotation_storage = receipt,))
            else
                merge(
                    result,
                    (tensor_source_storage = receipt,),
                    _yee_ten_moment_relaxation_setting(relaxation),
                )
            end
        end
        ions === nothing && return result
        return _yee_fluid_ion_diagnostics(result, ions)
    finally
        _cold_release(model)
    end
end
