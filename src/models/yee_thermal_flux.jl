const _YeeThermalQ = Rational{BigInt}
const _YeeThermalFlux = Union{Integer,Rational,Float32,Float64}

struct _YeeLinearThermalFlux
    times::Vector{_YeeThermalQ}
    values::Vector{_YeeThermalQ}
    prefix::Vector{_YeeThermalQ}
end

function _ye_thermal_flux(value)
    value isa _YeeThermalFlux && isfinite(value) && _stored_positive(value) ||
        throw(ArgumentError("thermal particle weight flux must be finite and positive"))
    return _exact_rational(value)
end

function _ye_thermal_profile_values(knots, name; label = "thermal flux profile")
    knots isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("$label $name must be an ordered list"))
    knots isa AbstractVector && Base.require_one_based_indexing(knots)
    values = Vector{_YeeThermalQ}(undef, length(knots))
    for (i, value) in enumerate(knots)
        value isa _YeeThermalFlux && isfinite(value) && _stored_nonnegative(value) ||
            throw(ArgumentError("$label $name must be finite and nonnegative"))
        values[i] = _exact_rational(value)
    end
    return values
end

function _ye_thermal_flux(spec::NamedTuple)
    length(spec) == 2 && haskey(spec, :times) && haskey(spec, :values) ||
        throw(ArgumentError("thermal flux profile requires times and values"))
    times = _ye_thermal_profile_values(spec.times, "times")
    values = _ye_thermal_profile_values(spec.values, "values")
    length(times) == length(values) >= 2 ||
        throw(ArgumentError("thermal flux profile needs at least two matching times and values"))
    prefix = zeros(_YeeThermalQ, length(times))
    for i = 2:length(times)
        width = times[i] - times[i-1]
        width > 0 || throw(ArgumentError("thermal flux profile times must strictly increase"))
        prefix[i] = prefix[i-1] + width * (values[i-1] + values[i]) / 2
    end
    return _YeeLinearThermalFlux(times, values, prefix)
end

_ye_profiled_thermal(::Nothing) = false
_ye_profiled_thermal(thermal) =
    any(source -> source.flux isa _YeeLinearThermalFlux, thermal.sources)

# The total supplied weight freezes after the last knot. Within a segment,
# add the exact integral of the partial linear piece to its trapezoid prefix.
function _ye_thermal_flux_integral(flux::_YeeLinearThermalFlux, time)
    i = searchsortedlast(flux.times, time)
    i == 0 && return zero(_YeeThermalQ)
    i == length(flux.times) && return flux.prefix[i]
    elapsed = time - flux.times[i]
    width = flux.times[i+1] - flux.times[i]
    left, right = flux.values[i], flux.values[i+1]
    return flux.prefix[i] + elapsed * (left + elapsed * (right - left) / (2width))
end

function _ye_thermal_channel_schedule(flux::_YeeThermalQ, weight, step, duration, area = nothing)
    scaled_duration = area === nothing ? duration : duration * area
    per_step = scaled_duration * flux / weight
    requested = step * per_step
    count = floor(BigInt, requested)
    previous = step == 0 ? BigInt(0) : floor(BigInt, requested - per_step)
    return (; count, previous, carry = (requested - count) * weight)
end

function _ye_thermal_opening_window(step, duration)
    return (max(0, step - 1) * duration, step * duration)
end

function _ye_thermal_supplied_weight(flux::_YeeLinearThermalFlux, time, area)
    integrated = _ye_thermal_flux_integral(flux, time)
    return area === nothing ? integrated : integrated * area
end

function _ye_thermal_channel_schedule(
    flux::_YeeLinearThermalFlux,
    weight,
    step,
    duration,
    area = nothing,
)
    opening, closing = _ye_thermal_opening_window(step, duration)
    supplied = _ye_thermal_supplied_weight(flux, closing, area)
    count = floor(BigInt, supplied / weight)
    previous =
        iszero(step) ? BigInt(0) :
        floor(BigInt, _ye_thermal_supplied_weight(flux, opening, area) / weight)
    return (; count, previous, carry = supplied - count * weight)
end

_ye_thermal_checkpoint_flux(flux::_YeeThermalQ) = flux
_ye_thermal_checkpoint_flux(flux::_YeeLinearThermalFlux) =
    (times = flux.times, values = flux.values)

struct _YeeThermalOpeningProfile{T,N}
    times::Vector{_YeeThermalQ}
    values::Vector{NTuple{N,T}}

    function _YeeThermalOpeningProfile(
        times::Vector{_YeeThermalQ},
        values::Vector{NTuple{N,T}},
    ) where {T,N}
        return new{T,N}(times, values)
    end
end

function _ye_thermal_opening_profile(
    ::Type{T},
    ::Val{N},
    profile::NamedTuple,
    quantity::String,
    convert_values,
) where {T,N}
    label = "thermal inflow $quantity profile"
    length(profile) == 2 && haskey(profile, :times) && haskey(profile, :values) ||
        throw(ArgumentError("$label requires times and values"))
    times = _ye_thermal_profile_values(profile.times, "times"; label)
    input = profile.values
    input isa Union{Tuple,AbstractVector} && length(input) == length(times) >= 2 ||
        throw(ArgumentError("$label requires matching knots"))
    input isa AbstractVector && Base.require_one_based_indexing(input)
    all(i -> times[i-1] < times[i], 2:length(times)) ||
        throw(ArgumentError("$label times must strictly increase"))
    values = Vector{NTuple{N,T}}(undef, length(times))
    for (i, item) in enumerate(input)
        item isa NTuple{N,Real} || throw(ArgumentError("$label knots require $N real components"))
        values[i] = convert_values(T, item)
    end
    return _YeeThermalOpeningProfile(times, values)
end

_ye_thermal_at_opening(value::Tuple, opening::_YeeThermalQ) = value
function _ye_thermal_at_opening(profile::_YeeThermalOpeningProfile, opening::_YeeThermalQ)
    times, values = profile.times, profile.values
    i = searchsortedlast(times, opening)
    i == 0 && return map(_exact_rational, first(values))
    i == length(times) && return map(_exact_rational, last(values))
    fraction = (opening - times[i]) / (times[i+1] - times[i])
    return map(values[i], values[i+1]) do left, right
        a, b = _exact_rational(left), _exact_rational(right)
        a + fraction * (b - a)
    end
end

_ye_thermal_checkpoint_profile(value::Tuple) = value
_ye_thermal_checkpoint_profile(profile::_YeeThermalOpeningProfile) =
    (; profile.times, profile.values)
