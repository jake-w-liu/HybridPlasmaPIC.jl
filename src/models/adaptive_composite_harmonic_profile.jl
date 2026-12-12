struct _ACEHarmonicProfile{D,T}
    times::Vector{T}
    fields::Vector{NTuple{D,T}}
end

_ace_harmonic_active(field::Tuple) = any(!iszero, field)
_ace_harmonic_active(::_ACEHarmonicProfile) = true

function _ace_harmonic_configuration(
    mesh::CartesianAMRHierarchy{D},
    input::NamedTuple,
    ::Type{T},
) where {D,T}
    length(input) == 2 && haskey(input, :times) && haskey(input, :fields) ||
        throw(ArgumentError("adaptive composite harmonic profile requires times and fields"))
    times, fields = input.times, input.fields
    times isa Union{Tuple,AbstractVector} &&
        fields isa Union{Tuple,AbstractVector} &&
        length(times) == length(fields) >= 2 || throw(
        ArgumentError(
            "adaptive composite harmonic profile needs equal lists of at least two knots",
        ),
    )
    all(t -> t isa Real && t >= 0, times) ||
        throw(ArgumentError("adaptive composite harmonic profile times must be nonnegative"))
    owner = "adaptive composite harmonic profile"
    knots = _linear_envelope_values(times, "times", T, owner)
    iszero(first(knots)) && (knots[1] = zero(T))
    all(i -> knots[i-1] < knots[i], 2:length(knots)) ||
        throw(ArgumentError("$owner times must increase strictly at grid precision"))
    samples = Vector{NTuple{D,T}}(undef, length(knots))
    for (i, field) in enumerate(fields)
        field isa NTuple{D,Real} ||
            throw(ArgumentError("$owner needs one finite component per axis at every knot"))
        samples[i] = _ace_harmonic_configuration(mesh, field, T)
    end
    any(_ace_harmonic_active, samples) || return first(samples)
    return _ACEHarmonicProfile(knots, samples)
end

function _ace_profile_knot(profile, time)
    return searchsortedlast(profile.times, time; by = _exact_rational)
end

function _ace_harmonic_piece(profile, i, time)
    Q = _exact_rational
    start, stop = Q(profile.times[i]), Q(profile.times[i+1])
    fraction = (time - start) / (stop - start)
    return map(profile.fields[i], profile.fields[i+1]) do left, right
        return Q(left) + fraction * (Q(right) - Q(left))
    end
end

_ace_harmonic_at(field::Tuple, time) = map(_exact_rational, field)
function _ace_harmonic_at(profile::_ACEHarmonicProfile{D}, time) where {D}
    i = _ace_profile_knot(profile, time)
    i == 0 && return ntuple(_ -> zero(_CompositeQ), D)
    if i == length(profile.times)
        return time == _exact_rational(last(profile.times)) ?
               map(_exact_rational, last(profile.fields)) : ntuple(_ -> zero(_CompositeQ), D)
    end
    return _ace_harmonic_piece(profile, i, time)
end

function _ace_harmonic_window(field::Tuple, step, dt)
    value = map(_exact_rational, field)
    return (first = value, second = value, mean = value)
end

function _ace_harmonic_window(profile::_ACEHarmonicProfile{D}, step, dt) where {D}
    Q = _exact_rational
    h = Q(dt)
    start = step * h
    opening = max(start, Q(first(profile.times)))
    closing = min(start + h, Q(last(profile.times)))
    z = ntuple(_ -> zero(_CompositeQ), D)
    opening < closing || return (first = z, second = z, mean = z)
    impulse = moment = z
    i = _ace_profile_knot(profile, opening)
    while opening < closing
        stop = min(closing, Q(profile.times[i+1]))
        left = _ace_harmonic_piece(profile, i, opening)
        right = _ace_harmonic_piece(profile, i, stop)
        width = stop - opening
        half_width, moment_width = width / 2, width^2 / 6
        piece = map((a, b) -> half_width * (a + b), left, right)
        elapsed = opening - start
        # Moment about the step start, integrating a linear field on this piece.
        moment = map(
            (m, p, a, b) -> m + elapsed * p + moment_width * (a + 2b),
            moment,
            piece,
            left,
            right,
        )
        impulse = map(+, impulse, piece)
        opening = stop
        i += 1
    end
    mean = map(value -> value / h, impulse)
    second_scale = 2 / h^2
    second = map(value -> second_scale * value, moment)
    # Half-kick fields realizing the impulses with weights 1 - s/h and s/h.
    # Their sum is twice the interval mean. The first gives the exact
    # source-only displacement before rounding, and both give the full impulse.
    first_kick = map((value, last_kick) -> 2 * value - last_kick, mean, second)
    return (first = first_kick, second = second, mean = mean)
end
