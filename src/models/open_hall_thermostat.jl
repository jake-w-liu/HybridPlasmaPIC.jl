struct _OpenHallThermostatLedger
    heating::_OpenHallQ
    cooling::_OpenHallQ
    represented::_OpenHallQ
end

struct _OpenHallThermostatHistory
    last::_OpenHallThermostatLedger
    cumulative::_OpenHallThermostatLedger
end

struct _OpenHallThermostat{R,T}
    rate::R
    temperature::T
    history::Base.RefValue{Union{Nothing,_OpenHallThermostatHistory}}
end

function _open_hall_thermostat_profile(
    ::Type{T},
    shape::NTuple{D,Int},
    value,
    name,
    positive,
) where {D,T}
    if value isa Real
        isfinite(value) && (positive ? value > 0 : value >= 0) ||
            throw(ArgumentError("open Hall $name is outside its allowed range"))
        stored = if positive
            _require_finite_positive_real(name, value, T)
        else
            _require_finite_nonnegative_real(name, value, T)
        end
        iszero(stored) &&
            !iszero(value) &&
            throw(ArgumentError("open Hall $name disappears at grid precision"))
        return iszero(stored) ? zero(T) : stored
    end
    value isa Array{T,D} ||
        throw(ArgumentError("open Hall $name requires ordinary $D-D Array{$T} storage"))
    size(value) == shape || throw(DimensionMismatch("open Hall $name must have shape $shape"))
    all(isfinite, value) && all(positive ? >(zero(T)) : >=(zero(T)), value) ||
        throw(ArgumentError("open Hall $name is outside its allowed range"))
    return copy(value)
end

_open_hall_thermostat_parameters(::Type, shape, ::Nothing) = nothing
function _open_hall_thermostat_parameters(::Type{T}, shape, spec) where {T}
    spec isa NamedTuple && length(spec) == 2 && haskey(spec, :rate) && haskey(spec, :temperature) ||
        throw(ArgumentError("open Hall electron temperature relaxation needs rate and temperature"))
    rate = _open_hall_thermostat_profile(T, shape, spec.rate, "thermostat rate", false)
    temperature =
        _open_hall_thermostat_profile(T, shape, spec.temperature, "thermostat temperature", true)
    (rate isa Real ? iszero(rate) : all(iszero, rate)) && return nothing
    return (; rate, temperature)
end

function _open_hall_make_thermostat(op::MixedShockOperators{D,T}, spec) where {D,T}
    parameters = _open_hall_thermostat_parameters(T, op.n, spec)
    parameters === nothing && return nothing
    history = Ref{Union{Nothing,_OpenHallThermostatHistory}}(nothing)
    return _OpenHallThermostat(parameters.rate, parameters.temperature, history)
end

_open_hall_thermostat_value(value::Real, index) = value
_open_hall_thermostat_value(value::AbstractArray, index) = value[index]
_open_hall_thermostat_rate(::Nothing, index) = zero(_OpenHallQ)
_open_hall_thermostat_rate(source, index) =
    _exact_rational(_open_hall_thermostat_value(source.rate, index))

function _open_hall_thermostat_source(source, index, density, pressure)
    frequency = _open_hall_thermostat_rate(source, index)
    iszero(frequency) && return frequency
    reference = _open_hall_thermostat_value(source.temperature, index)
    Q = _exact_rational
    return frequency * (Q(reference) * Q(density) - Q(pressure))
end

_open_hall_thermostat_arrays(::Nothing) = ()
function _open_hall_thermostat_arrays(source::_OpenHallThermostat)
    return Tuple(a for a in (source.rate, source.temperature) if a isa Array)
end

_open_hall_thermostat_history(::Nothing) = nothing
_open_hall_thermostat_history(source::_OpenHallThermostat) = source.history[]
_open_hall_thermostat_last(::Nothing) = nothing
_open_hall_thermostat_last(history::_OpenHallThermostatHistory) = history.last
_open_hall_thermostat_cumulative(::Nothing) = nothing
_open_hall_thermostat_cumulative(history::_OpenHallThermostatHistory) = history.cumulative

_open_hall_thermostat_net(::Nothing) = zero(_OpenHallQ)
_open_hall_thermostat_net(row::_OpenHallThermostatLedger) = row.heating - row.cooling
_open_hall_thermostat_defect(::Nothing) = zero(_OpenHallQ)
_open_hall_thermostat_defect(row::_OpenHallThermostatLedger) =
    row.represented - _open_hall_thermostat_net(row)

_OpenHallThermostatLedger() = _OpenHallThermostatLedger(ntuple(_ -> zero(_OpenHallQ), 3)...)

function _open_hall_thermostat_add(a, b)
    a === nothing && b === nothing && return nothing
    a isa _OpenHallThermostatLedger && b isa _OpenHallThermostatLedger ||
        throw(ArgumentError("open Hall thermostat activity changed between stages"))
    return _OpenHallThermostatLedger(
        a.heating + b.heating,
        a.cooling + b.cooling,
        a.represented + b.represented,
    )
end

function _open_hall_thermostat_integral(powers, coefficients)
    first(powers) === nothing && return nothing
    integral(name) =
        sum(coefficients[i] * getfield(powers[i], name) for i in eachindex(coefficients))
    return _OpenHallThermostatLedger(integral(:heating), integral(:cooling), integral(:represented))
end

function _open_hall_validate_thermostat_history(source, history, step)
    if source === nothing
        history === nothing ||
            throw(ArgumentError("open Hall inactive thermostat carries a heat history"))
        return nothing
    end
    history isa _OpenHallThermostatHistory ||
        throw(ArgumentError("open Hall thermostat requires its accepted heat history"))
    for ledger in (history.last, history.cumulative)
        values = (ledger.heating, ledger.cooling, ledger.represented)
        _open_hall_finite_scalars(values)
        min(ledger.heating, ledger.cooling) >= 0 ||
            throw(ArgumentError("open Hall thermostat directional heat is negative"))
        (!iszero(ledger.heating) || ledger.represented <= 0) &&
            (!iszero(ledger.cooling) || ledger.represented >= 0) ||
            throw(ArgumentError("open Hall thermostat represented work reverses its source sign"))
        step == 0 &&
            !all(iszero, values) &&
            throw(ArgumentError("open Hall initial thermostat heat must be zero"))
    end
    last, total = history.last, history.cumulative
    last.heating <= total.heating && last.cooling <= total.cooling ||
        throw(ArgumentError("open Hall thermostat directional heat exceeds its history"))
    if step == 1
        all(
            name -> getfield(last, name) == getfield(total, name),
            fieldnames(_OpenHallThermostatLedger),
        ) || throw(ArgumentError("open Hall first thermostat work differs from its total"))
    end
    return nothing
end

_open_hall_external_heat_outward(bath, thermostat) =
    _open_hall_bath_outward(bath) - _open_hall_thermostat_net(thermostat)
