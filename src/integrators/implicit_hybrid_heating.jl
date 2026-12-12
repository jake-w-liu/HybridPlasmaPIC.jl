function _implicit_hybrid_heat_source(::Type{T}, closure, power_density, envelope) where {T}
    if power_density === nothing
        envelope === nothing || throw(ArgumentError("implicit hybrid heat envelope requires a power density"))
        return nothing
    end
    power_density isa Real && isfinite(power_density) && power_density >= 0 ||
        throw(ArgumentError("implicit hybrid electron heat power density must be finite and nonnegative"))
    power = _require_finite_real("implicit hybrid electron heat power density", power_density, T)
    !_particle_stored_zero(power_density) && _particle_stored_zero(power) &&
        throw(ArgumentError("implicit hybrid nonzero electron heat power density must survive grid conversion"))
    pulse = if envelope === nothing
        nothing
    else
        stored = _linear_envelope(envelope, T, "implicit hybrid electron heat envelope")
        all(gain -> gain >= 0, envelope.gains) ||
            throw(ArgumentError("implicit hybrid electron heat gains must be nonnegative"))
        _AntennaLinearEnvelope(
            map(_exact_rational, stored.times), map(_exact_rational, stored.gains), stored.prefix,
        )
    end
    _particle_stored_zero(power) && return nothing
    closure isa _ImplicitHybridPressureClosure ||
        throw(ArgumentError("implicit hybrid electron heating requires evolving pressure"))
    # Bind the prefix too. It participates in the integral even when neither
    # endpoint falls inside the pulse.
    schedule = map(Tuple, _antenna_envelope_arrays(pulse))
    return _ImplicitHybridHeatSource{T}(power, pulse, schedule)
end

_implicit_hybrid_heat_arrays(::Nothing) = ()
_implicit_hybrid_heat_arrays(source::_ImplicitHybridHeatSource) = _antenna_envelope_arrays(source.envelope)

function _implicit_hybrid_heat_configuration(source::_ImplicitHybridHeatSource{T}) where {T}
    envelope = source.envelope
    return (
        policy = :uniform_exact_elapsed_electron_heat_v1,
        power_density = source.power_density,
        envelope = envelope === nothing ? nothing : (
            times = Tuple(_from_exact(T, t) for t in envelope.times),
            gains = Tuple(_from_exact(T, g) for g in envelope.gains),
        ),
    )
end

_implicit_hybrid_initial_heat(::Nothing, ::Type) = nothing
_implicit_hybrid_initial_heat(::_ImplicitHybridHeatSource{T}, ::Type{T}) where {T} =
    (elapsed = zero(Rational{BigInt}), opening_time = zero(T))

_implicit_hybrid_heat_integral(::Nothing, elapsed) = elapsed
_implicit_hybrid_heat_integral(envelope::_AntennaLinearEnvelope, elapsed) = _antenna_integral(envelope, elapsed)

function _implicit_hybrid_heat_density(source, start, finish)
    envelope = source.envelope
    integral = _implicit_hybrid_heat_integral(envelope, finish) - _implicit_hybrid_heat_integral(envelope, start)
    return _exact_rational(source.power_density) * integral
end

function _implicit_hybrid_heat_volume(st)
    return prod(_exact_rational, st.g.dx) * prod(BigInt, st.g.n)
end

function _implicit_hybrid_stage_heat!(st::ImplicitHybridStepper{D,T}, h::T) where {D,T}
    source = st.external_heat
    source === nothing && return nothing
    phase = st.heat_phase::_ImplicitHybridHeatPhase{T}
    elapsed = phase.elapsed + _exact_rational(h)
    dose = _implicit_hybrid_heat_density(source, phase.elapsed, elapsed)
    dose >= 0 || throw(ArgumentError("implicit hybrid electron heat dose cannot decrease"))
    closure = st.model.closure::_ImplicitHybridPressureClosure
    gamma_minus_one = _exact_rational(T(closure.γ)) - 1
    st.work.external_pressure_increment = gamma_minus_one * dose
    return (; elapsed, opening_time = st.time[])
end

function _implicit_hybrid_staged_heat_work(st::ImplicitHybridStepper{D,T}) where {D,T}
    increment = st.work.external_pressure_increment
    iszero(increment) && return increment
    closure = st.model.closure::_ImplicitHybridPressureClosure
    gamma_minus_one = _exact_rational(T(closure.γ)) - 1
    return _implicit_hybrid_heat_volume(st) * increment / gamma_minus_one
end

function _implicit_hybrid_elapsed_matches(exact, clock, count)
    Q = _exact_rational
    # Published times increase. Their final lower spacing bounds every
    # completed addition's absolute rounding error within that history.
    return abs(exact - Q(clock)) <= count * (Q(clock) - Q(prevfloat(clock)))
end

function _implicit_hybrid_validate_heat_phase(st::ImplicitHybridStepper{D,T}, phase, time, count, h, report) where {D,T}
    source = st.external_heat
    if source === nothing
        phase === nothing || throw(ArgumentError("source-free implicit hybrid has an electron heat phase"))
        return nothing
    end
    for (actual, expected) in zip(_implicit_hybrid_heat_arrays(source), source.schedule)
        length(actual) == length(expected) && all(i -> isequal(actual[i], expected[i]), eachindex(actual)) ||
            throw(ArgumentError("implicit hybrid electron heat schedule changed after construction"))
    end
    phase isa _ImplicitHybridHeatPhase{T} && denominator(phase.elapsed) > 0 && isfinite(phase.opening_time) ||
        throw(ArgumentError("implicit hybrid electron heat phase is malformed"))
    elapsed, opening_time = phase.elapsed, phase.opening_time
    if iszero(count)
        isequal(phase, _implicit_hybrid_initial_heat(source, T)) ||
            throw(ArgumentError("unadvanced implicit hybrid electron heat clock must be zero"))
        return nothing
    end
    start = elapsed - _exact_rational(h)
    0 <= opening_time < time && isequal(opening_time + h, time) &&
        _implicit_hybrid_elapsed_matches(elapsed, time, count) &&
        (count == 1 ? iszero(start) && isequal(opening_time, zero(T)) :
         start > 0 && opening_time > 0 && _implicit_hybrid_elapsed_matches(start, opening_time, count - 1)) ||
        throw(ArgumentError("implicit hybrid electron heat clock differs from the accepted step"))
    volume = _implicit_hybrid_heat_volume(st)
    work = volume * _implicit_hybrid_heat_density(source, start, elapsed)
    report isa _ImplicitHybridHeatedReport{T} && work == report.external_heat_work ||
        throw(ArgumentError("implicit hybrid electron heating differs from the bound schedule"))
    Q, p = _exact_rational, report.pressure
    bound = volume * Q(p.scale) * p.exact_residual / (Q(p.gamma) - 1)
    abs(p.pressure_residual_energy) <= bound ||
        throw(ArgumentError("implicit hybrid electron work exceeds the exact pressure residual bound"))
    return nothing
end

function _implicit_hybrid_heat_diagnostics(st::ImplicitHybridStepper{D,T}, source::_ImplicitHybridHeatSource{T}) where {D,T}
    phase = st.heat_phase::_ImplicitHybridHeatPhase{T}
    elapsed = phase.elapsed
    work = _implicit_hybrid_heat_volume(st) * _implicit_hybrid_heat_density(source, zero(elapsed), elapsed)
    return (
        power_density = source.power_density,
        elapsed = elapsed,
        last_work = _implicit_hybrid_heat_work(st.last_report),
        cumulative_work = work,
    )
end
