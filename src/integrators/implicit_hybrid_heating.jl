function _implicit_hybrid_heat_scalar(::Type{T}, value, name) where {T}
    value isa Real && isfinite(value) && value >= 0 ||
        throw(ArgumentError("implicit hybrid electron heat $name must be finite and nonnegative"))
    stored = _require_finite_real("implicit hybrid electron heat $name", value, T)
    !_particle_stored_zero(value) &&
        _particle_stored_zero(stored) &&
        throw(
            ArgumentError(
                "implicit hybrid nonzero electron heat $name must survive grid conversion",
            ),
        )
    return _particle_stored_zero(stored) ? zero(T) : stored
end

_implicit_hybrid_heat_profile(g::FourierGrid{D,T}, input) where {D,T} =
    _implicit_hybrid_heat_scalar(T, input, "power density")

function _implicit_hybrid_heat_profile(g::FourierGrid{D,T}, input::AbstractArray) where {D,T}
    Base.require_one_based_indexing(input)
    size(input) == g.n || throw(
        DimensionMismatch("implicit hybrid electron heat power density must use the Fourier grid"),
    )
    represented = Array{T,D}(undef, g.n)
    for i in eachindex(represented, input)
        represented[i] = _implicit_hybrid_heat_scalar(T, input[i], "power density")
    end
    representative = first(represented)
    return all(==(representative), represented) ? representative : represented
end

function _implicit_hybrid_heat_source(
    g::FourierGrid{D,T},
    closure,
    power_density,
    envelope,
    energy_limit,
) where {D,T}
    if power_density === nothing
        envelope === nothing && energy_limit === nothing || throw(
            ArgumentError("implicit hybrid heat envelope or energy limit requires a power density"),
        )
        return nothing
    end
    power = _implicit_hybrid_heat_profile(g, power_density)
    limit =
        energy_limit === nothing ? nothing :
        _implicit_hybrid_heat_scalar(T, energy_limit, "energy limit")
    pulse = if envelope === nothing
        nothing
    else
        stored = _linear_envelope(envelope, T, "implicit hybrid electron heat envelope")
        all(gain -> gain >= 0, envelope.gains) ||
            throw(ArgumentError("implicit hybrid electron heat gains must be nonnegative"))
        _AntennaLinearEnvelope(
            map(_exact_rational, stored.times),
            map(_exact_rational, stored.gains),
            stored.prefix,
        )
    end
    power isa T && _particle_stored_zero(power) && limit === nothing && return nothing
    closure isa _ImplicitHybridPressureClosure ||
        throw(ArgumentError("implicit hybrid electron heating requires evolving pressure"))
    # Bind the prefix too. It participates in the integral even when neither
    # endpoint falls inside the pulse.
    schedule = map(Tuple, _antenna_envelope_arrays(pulse))
    profile = power isa Array{T,D} ? copy(power) : nothing
    density_sum =
        power isa T ? prod(BigInt, g.n) * _exact_rational(power) : sum(_exact_rational, power)
    total_power = prod(_exact_rational, g.dx) * density_sum
    return _ImplicitHybridHeatSource{D,T}(power, profile, total_power, limit, pulse, schedule)
end

_implicit_hybrid_profiled_heat(::Nothing) = false
_implicit_hybrid_profiled_heat(source::_ImplicitHybridHeatSource) =
    source.profile_reference !== nothing

_implicit_hybrid_heat_arrays(::Nothing) = ()
function _implicit_hybrid_heat_arrays(source::_ImplicitHybridHeatSource{D,T}) where {D,T}
    envelope = _antenna_envelope_arrays(source.envelope)
    reference = source.profile_reference
    return reference === nothing ? envelope :
           (source.power_density::Array{T,D}, reference, envelope...)
end

function _implicit_hybrid_heat_storage(::Nothing, scratch, g)
    scratch === nothing ||
        throw(ArgumentError("source-free implicit hybrid owns electron heat profile scratch"))
    return nothing
end

function _implicit_hybrid_heat_storage(
    source::_ImplicitHybridHeatSource{D,T},
    scratch,
    g,
) where {D,T}
    profile, reference = source.power_density, source.profile_reference
    if reference === nothing
        profile isa T && scratch === nothing || throw(
            ArgumentError(
                "implicit hybrid electron heat scratch disagrees with the uniform source",
            ),
        )
        return nothing
    end
    profile isa Array{T,D} &&
        scratch isa Array{Rational{BigInt},D} &&
        size(profile) == size(reference) == size(scratch) == g.n || throw(
        DimensionMismatch("implicit hybrid electron heat profile storage differs from its grid"),
    )
    isequal(profile, reference) ||
        throw(ArgumentError("implicit hybrid electron heat profile changed after construction"))
    return nothing
end

function _implicit_hybrid_heat_configuration(source::_ImplicitHybridHeatSource{D,T}) where {D,T}
    envelope = source.envelope
    profile = source.profile_reference
    limit = source.energy_limit
    configuration = (
        policy = profile === nothing ? :uniform_exact_elapsed_electron_heat_v1 :
                 :grid_exact_elapsed_electron_heat_v1,
        power_density = profile === nothing ? (source.power_density::T) : :fixed_grid_payload,
        envelope = envelope === nothing ? nothing :
                   (
            times = Tuple(_from_exact(T, t) for t in envelope.times),
            gains = Tuple(_from_exact(T, g) for g in envelope.gains),
        ),
    )
    return limit === nothing ? configuration : merge(configuration, (energy_limit = limit,))
end

_implicit_hybrid_initial_heat(::Nothing, ::Type) = nothing
_implicit_hybrid_initial_heat(::_ImplicitHybridHeatSource{D,T}, ::Type{T}) where {D,T} =
    (elapsed = zero(Rational{BigInt}), opening_time = zero(T))

_implicit_hybrid_heat_integral(::Nothing, elapsed) = elapsed
_implicit_hybrid_heat_integral(envelope::_AntennaLinearEnvelope, elapsed) =
    _antenna_integral(envelope, elapsed)

function _implicit_hybrid_heat_delivery(source::_ImplicitHybridHeatSource, elapsed)
    iszero(source.total_power) && return zero(elapsed)
    requested = _implicit_hybrid_heat_integral(source.envelope, elapsed)
    limit = source.energy_limit
    return limit === nothing ? requested :
           min(requested, _exact_rational(limit) / source.total_power)
end

function _implicit_hybrid_heat_volume(st)
    return prod(_exact_rational, st.g.dx) * prod(BigInt, st.g.n)
end


function _implicit_hybrid_stage_heat!(st::ImplicitHybridStepper{D,T}, h::T) where {D,T}
    source = st.external_heat
    source === nothing && return nothing
    phase = st.heat_phase::_ImplicitHybridHeatPhase{T}
    elapsed = phase.elapsed + _exact_rational(h)
    dose =
        _implicit_hybrid_heat_delivery(source, elapsed) -
        _implicit_hybrid_heat_delivery(source, phase.elapsed)
    dose >= 0 || throw(ArgumentError("implicit hybrid electron heat delivery cannot decrease"))
    next = (; elapsed, opening_time = st.time[])
    iszero(dose) && return next
    closure = st.model.closure::_ImplicitHybridPressureClosure
    factor = (_exact_rational(T(closure.γ)) - 1) * dose
    w, power = st.work, source.power_density
    if power isa Array{T,D}
        target = w.external_pressure_profile::Array{Rational{BigInt},D}
        for i in eachindex(target, power)
            target[i] = factor * _exact_rational(power[i])
        end
    else
        w.external_pressure_increment = factor * _exact_rational(power)
    end
    w.external_heat_work = source.total_power * dose
    return next
end

function _implicit_hybrid_elapsed_matches(exact, clock, count)
    Q = _exact_rational
    # Published times increase. Their final lower spacing bounds every
    # completed addition's absolute rounding error within that history.
    return abs(exact - Q(clock)) <= count * (Q(clock) - Q(prevfloat(clock)))
end

function _implicit_hybrid_validate_residual_energy(st, report)
    (report === nothing || report isa ImplicitHybridSolveReport) && return nothing
    # Integrate the cellwise bounds with the same weights as the stored
    # internal energy. The CGL trace is p_perp + p_parallel/2.
    Q = _exact_rational
    if report isa _ImplicitHybridGyrotropicReport
        p = report.gyrotropic_pressure
        limit = p.exact_perpendicular_residual + p.exact_parallel_residual / 2
    else
        p = report.pressure
        limit = p.exact_residual / (Q(p.gamma) - 1)
    end
    bound = _implicit_hybrid_heat_volume(st) * Q(p.scale) * limit
    abs(p.pressure_residual_energy) <= bound || throw(
        ArgumentError("implicit hybrid electron work exceeds the exact pressure residual bound"),
    )
    return nothing
end

function _implicit_hybrid_validate_heat_phase(
    st::ImplicitHybridStepper{D,T},
    phase,
    time,
    count,
    h,
    report,
) where {D,T}
    source = st.external_heat
    if source === nothing
        phase === nothing ||
            throw(ArgumentError("source-free implicit hybrid has an electron heat phase"))
        return _implicit_hybrid_validate_residual_energy(st, report)
    end
    schedule = _antenna_envelope_arrays(source.envelope)
    length(schedule) == length(source.schedule) ||
        throw(ArgumentError("implicit hybrid electron heat schedule inventory differs"))
    for (actual, expected) in zip(schedule, source.schedule)
        length(actual) == length(expected) &&
            all(i -> isequal(actual[i], expected[i]), eachindex(actual)) || throw(
            ArgumentError("implicit hybrid electron heat schedule changed after construction"),
        )
    end
    phase isa _ImplicitHybridHeatPhase{T} &&
        denominator(phase.elapsed) > 0 &&
        isfinite(phase.opening_time) ||
        throw(ArgumentError("implicit hybrid electron heat phase is malformed"))
    elapsed, opening_time = phase.elapsed, phase.opening_time
    if iszero(count)
        isequal(phase, _implicit_hybrid_initial_heat(source, T)) ||
            throw(ArgumentError("unadvanced implicit hybrid electron heat clock must be zero"))
        return nothing
    end
    start = elapsed - _exact_rational(h)
    0 <= opening_time < time &&
        isequal(opening_time + h, time) &&
        _implicit_hybrid_elapsed_matches(elapsed, time, count) &&
        (
            count == 1 ? iszero(start) && isequal(opening_time, zero(T)) :
            start > 0 &&
            opening_time > 0 &&
            _implicit_hybrid_elapsed_matches(start, opening_time, count - 1)
        ) ||
        throw(ArgumentError("implicit hybrid electron heat clock differs from the accepted step"))
    opening, closing = _implicit_hybrid_heat_delivery(source, start),
    _implicit_hybrid_heat_delivery(source, elapsed)
    work = source.total_power * (closing - opening)
    limit = source.energy_limit
    0 <= opening <= closing &&
        (limit === nothing || source.total_power * closing <= _exact_rational(limit)) ||
        throw(ArgumentError("implicit hybrid electron heat phase exceeds its launch budget"))
    report isa _ImplicitHybridHeatedReport{T} && work == report.external_heat_work ||
        throw(ArgumentError("implicit hybrid electron heating differs from the bound schedule"))
    return _implicit_hybrid_validate_residual_energy(st, report)
end

function _implicit_hybrid_heat_diagnostics(
    st::ImplicitHybridStepper{D,T},
    source::_ImplicitHybridHeatSource{D,T},
) where {D,T}
    phase = st.heat_phase::_ImplicitHybridHeatPhase{T}
    elapsed = phase.elapsed
    work = source.total_power * _implicit_hybrid_heat_delivery(source, elapsed)
    limit = source.energy_limit
    power = source.power_density
    return (
        power_density = power isa T ? power : copy(power),
        gain_one_power = source.total_power,
        elapsed = elapsed,
        last_work = _implicit_hybrid_heat_work(st.last_report),
        cumulative_work = work,
        reservoir = limit === nothing ? nothing :
                    (
            initial_energy = _exact_rational(limit),
            remaining_energy = _exact_rational(limit) - work,
        ),
    )
end
