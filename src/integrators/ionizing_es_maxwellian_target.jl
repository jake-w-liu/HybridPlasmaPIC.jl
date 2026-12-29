# Evolving Maxwellian ionization reservoir. Each primary samples its own
# target from the bath moments frozen at the post-drift source opening. The
# exact bath mass, momentum and lab energy are debited at the represented
# sampled target velocities, so selective depletion changes the bath drift
# and thermal energy.

const _IonizingESMaxwellDebit =
    @NamedTuple{mass::_IonizingESQ, energy::_IonizingESQ, momentum::NTuple{3,_IonizingESQ}}

const _IonizingESMaxwellWitness{T} = @NamedTuple{primary_id::UInt64, incoming::NTuple{3,T}}

const _IonizingESMaxwellFeed{T,R} =
    @NamedTuple{rate::R, velocity::NTuple{3,T}, thermal_energy_per_neutral::_IonizingESQ}
const _IonizingESConstantFeed{T} = _IonizingESMaxwellFeed{T,_IonizingESQ}
const _IonizingESProfiledFeed{T} = _IonizingESMaxwellFeed{T,_AntennaLinearEnvelope{T}}

# The constant law stores n*sigma in `rate`; a tabulated law stores n and
# applies the area at the sampled relative energy, as in the stream batch.
abstract type _IonizationSampledTargetBatch{T} end

function _ionizing_es_maxwell_witnesses(
    batch::_IonizationSampledTargetBatch{T},
    ids::AbstractVector{UInt64},
) where {T}
    indices = eachindex(batch.primaries, batch.incoming)
    isempty(indices) && return _IonizingESMaxwellWitness{T}[]
    return map(indices) do i
        (primary_id = ids[batch.primaries[i]], incoming = batch.incoming[i])
    end
end

struct _IonizationMaxwellBatch{T,C,B<:_IonizationTargetBounds} <: _IonizationSampledTargetBatch{T}
    drift::NTuple{3,T}
    thermal::T
    rate::_IonizingESQ
    threshold_speed_squared::_IonizingESQ
    cross_section::C
    samples::Vector{NTuple{3,T}}
    frames::Vector{NTuple{3,_IonizingESQ}}
    primaries::Vector{Int}
    incoming::Vector{NTuple{3,T}}
    bounds::B
    corrected::Base.RefValue{Union{Nothing,Bool}}
    # Same signature as the default outer constructor, without the converting
    # constructor with type parameters: every field is built with its exact type.
    function _IonizationMaxwellBatch(
        drift::NTuple{3,T},
        thermal::T,
        rate::_IonizingESQ,
        threshold_speed_squared::_IonizingESQ,
        cross_section::C,
        samples::Vector{NTuple{3,T}},
        frames::Vector{NTuple{3,_IonizingESQ}},
        primaries::Vector{Int},
        incoming::Vector{NTuple{3,T}},
        bounds::B,
    ) where {T,C,B<:_IonizationTargetBounds}
        return new{T,C,B}(
            drift,
            thermal,
            rate,
            threshold_speed_squared,
            cross_section,
            samples,
            frames,
            primaries,
            incoming,
            bounds,
            Ref{Union{Nothing,Bool}}(false),
        )
    end
end

mutable struct _IonizingESMaxwellBath{T}
    const thermal_energy::_IonizingESQ
    const feed::Union{Nothing,_IonizingESConstantFeed{T},_IonizingESProfiledFeed{T}}
    const exhaust::Union{Nothing,_IonizingESQ,_AntennaLinearEnvelope{T}}
    previous_time::T
    last_exhaust::Union{Nothing,_IonizingESMaxwellDebit}
    total_exhaust::Union{Nothing,_IonizingESMaxwellDebit}
    targets::Vector{NTuple{3,T}}
    last_debit::_IonizingESMaxwellDebit
    total_debit::_IonizingESMaxwellDebit
    last_bath_work::_IonizingESQ
    bath_work::_IonizingESQ
    witnesses::Vector{_IonizingESMaxwellWitness{T}}
    batch_rng_before::Union{Nothing,Random.Xoshiro}
end

function _ionizing_es_maxwell_zero_debit()
    z = zero(_IonizingESQ)
    return (mass = z, energy = z, momentum = (z, z, z))
end

_ionizing_es_maxwell_combine(op, a, b) = (
    mass = op(a.mass, b.mass),
    energy = op(a.energy, b.energy),
    momentum = map(op, a.momentum, b.momentum),
)

function _ionizing_es_maxwell_input(::Type{T}, name, value) where {T}
    value isa Real || throw(ArgumentError("$name must be a finite nonnegative real"))
    represented = _require_finite_nonnegative_real(name, value, T)
    value >= 0 && (iszero(value) || represented > 0) ||
        throw(ArgumentError("positive $name must survive grid conversion"))
    return _exact_rational(represented)
end

function _ionizing_es_maxwell_feed_rate(::Type{T}, value) where {T}
    rate = _ionizing_es_maxwell_input(T, "neutral_feed rate", value)
    rate > 0 || throw(ArgumentError("neutral_feed rate must be positive"))
    return rate
end

function _ionizing_es_maxwell_feed_rate(::Type{T}, profile::NamedTuple) where {T}
    length(profile) == 2 && haskey(profile, :times) && haskey(profile, :rates) ||
        throw(ArgumentError("neutral_feed rate schedule requires times and rates"))
    rates = profile.rates
    rates isa Union{Tuple,AbstractVector} &&
        all(rate -> rate isa Real && rate >= 0, rates) &&
        any(>(0), rates) || throw(
        ArgumentError("neutral_feed rate schedule needs nonnegative rates and a positive knot"),
    )
    return _linear_envelope((times = profile.times, gains = rates), T, "neutral_feed rate schedule")
end

function _ionizing_es_maxwell_feed(::Type{T}, config) where {T}
    config === nothing && return nothing
    config isa NamedTuple &&
        length(config) == 3 &&
        haskey(config, :rate) &&
        haskey(config, :velocity) &&
        haskey(config, :thermal_energy_per_neutral) ||
        throw(ArgumentError("neutral_feed requires rate, velocity and thermal_energy_per_neutral"))
    rate = _ionizing_es_maxwell_feed_rate(T, config.rate)
    thermal = _ionizing_es_maxwell_input(
        T,
        "neutral_feed thermal_energy_per_neutral",
        config.thermal_energy_per_neutral,
    )
    return (;
        rate,
        velocity = _ionizing_es_neutral_velocity(T, config.velocity),
        thermal_energy_per_neutral = thermal,
    )
end

_ionizing_es_maxwell_feed_record(feed::_IonizingESConstantFeed) = feed
function _ionizing_es_maxwell_feed_record(feed::_IonizingESProfiledFeed)
    rate = (times = copy(feed.rate.times), rates = copy(feed.rate.gains))
    return merge(feed, (; rate))
end

_ionizing_es_nonnegative_rate(::Type, ::Nothing, owner) = nothing

function _ionizing_es_nonnegative_rate(::Type{T}, value, owner) where {T}
    rate = _ionizing_es_maxwell_input(T, owner, value)
    return iszero(rate) ? nothing : rate
end

function _ionizing_es_nonnegative_rate(::Type{T}, profile::NamedTuple, owner) where {T}
    length(profile) == 2 && haskey(profile, :times) && haskey(profile, :rates) ||
        throw(ArgumentError("$owner schedule requires times and rates"))
    rates = profile.rates
    rates isa Union{Tuple,AbstractVector} && all(rate -> rate isa Real && rate >= 0, rates) ||
        throw(ArgumentError("$owner schedule needs nonnegative rates"))
    envelope = _linear_envelope((times = profile.times, gains = rates), T, "$owner schedule")
    return all(iszero, envelope.gains) ? nothing : envelope
end

_ionizing_es_maxwell_exhaust(T, spec) =
    _ionizing_es_nonnegative_rate(T, spec, "neutral_exhaust frequency")

function _ionizing_es_maxwell_setup(::Type{T}, value, neutral, feed_config, exhaust_spec) where {T}
    exhaust = _ionizing_es_maxwell_exhaust(T, exhaust_spec)
    if value === nothing
        feed_config === nothing ||
            throw(ArgumentError("neutral_feed requires a Maxwellian neutral_thermal_energy"))
        exhaust === nothing ||
            throw(ArgumentError("neutral_exhaust requires a Maxwellian neutral_thermal_energy"))
        return nothing
    end
    thermal = _ionizing_es_maxwell_input(T, "neutral_thermal_energy", value)
    feed = _ionizing_es_maxwell_feed(T, feed_config)
    if iszero(neutral) && (feed === nothing || !iszero(thermal))
        throw(
            ArgumentError("an empty Maxwellian bath requires neutral_feed and zero thermal energy"),
        )
    end
    z = _ionizing_es_maxwell_zero_debit()
    q = zero(_IonizingESQ)
    return _IonizingESMaxwellBath{T}(
        thermal,
        feed,
        exhaust,
        zero(T),
        exhaust === nothing ? nothing : z,
        exhaust === nothing ? nothing : z,
        NTuple{3,T}[],
        z,
        z,
        q,
        q,
        _IonizingESMaxwellWitness{T}[],
        nothing,
    )
end

# A neutral carries the summed product mass, as in `_ionizing_es_bulk`.
_ionizing_es_maxwell_unit_mass(st) =
    _exact_rational(st.factors[1][2]) + _exact_rational(st.factors[2][2])

_ionizing_es_maxwell_injected_weight(feed::_IonizingESConstantFeed, time) =
    feed.rate * _exact_rational(time)

_ionizing_es_maxwell_injected_weight(feed::_IonizingESProfiledFeed, time) =
    _antenna_integral(feed.rate, time)

_ionizing_es_maxwell_exhaust_total(::Nothing) = nothing
_ionizing_es_maxwell_exhaust_total(bath::_IonizingESMaxwellBath) = bath.total_exhaust

function _ionizing_es_neutral_supply(
    st,
    time,
    exhaust = _ionizing_es_maxwell_exhaust_total(st.thermal_bath),
)
    bath = st.thermal_bath
    total = st.initial_neutral
    if bath isa _IonizingESMaxwellBath && bath.feed !== nothing
        total += _ionizing_es_maxwell_injected_weight(bath.feed, time)
    end
    exhaust === nothing && return total
    return total - exhaust.mass / _ionizing_es_maxwell_unit_mass(st)
end

function _ionizing_es_maxwell_inflow_moments(st, feed, weight)
    bulk = _ionizing_es_bulk(st, weight, feed.velocity)
    return (;
        weight,
        bulk.mass,
        energy = bulk.energy + weight * feed.thermal_energy_per_neutral,
        bulk.momentum,
    )
end

_ionizing_es_maxwell_inflow(st, feed, time) =
    _ionizing_es_maxwell_inflow_moments(st, feed, _ionizing_es_maxwell_injected_weight(feed, time))

_ionizing_es_maxwell_inflow(st, feed::_IonizingESConstantFeed, opening, closing) =
    _ionizing_es_maxwell_inflow(st, feed, _exact_rational(closing) - _exact_rational(opening))

function _ionizing_es_maxwell_inflow(st, feed::_IonizingESProfiledFeed, opening, closing)
    weight = _antenna_integral(feed.rate, closing) - _antenna_integral(feed.rate, opening)
    return _ionizing_es_maxwell_inflow_moments(st, feed, weight)
end

_ionizing_es_maxwell_exhaust_rate(rate::_IonizingESQ) = rate
_ionizing_es_maxwell_exhaust_rate(rate::_AntennaLinearEnvelope) =
    (times = copy(rate.times), rates = copy(rate.gains))

_ionizing_es_maxwell_exhaust_record(rate) = (
    rate = _ionizing_es_maxwell_exhaust_rate(rate),
    policy = :post_reaction_backward_euler_residence_v2,
)

_ionizing_es_maxwell_exposure(rate::_IonizingESQ, opening, closing) =
    rate * (_exact_rational(closing) - _exact_rational(opening))
_ionizing_es_maxwell_exposure(rate::_AntennaLinearEnvelope, opening, closing) =
    _antenna_integral(rate, closing) - _antenna_integral(rate, opening)

# A transferred stock is rounded once and its donor keeps the exact difference,
# so balances stay exact while their denominators stop multiplying every step.
# The 128 bits put one rounding near 2^-127 of the transfer, more than 2^70
# below Float64 resolution. A fixed count makes checkpoint replay reproduce the
# same transfer from the saved value alone.
const _IONIZING_ES_STOCK_BITS = 128

# Round toward zero to a dyadic rational with at most
# `_IONIZING_ES_STOCK_BITS` significant bits.
function _ionizing_es_round_down(value::_IonizingESQ)
    iszero(value) && return value
    value < 0 && return -_ionizing_es_round_down(-value)
    n, d = numerator(value), denominator(value)
    bits = ndigits(n; base = 2)
    if d > 0 && count_ones(d) == 1
        # A binary denominator fixes the leading bit exactly. Keep the
        # original rational if possible and otherwise drop its low bits.
        discard = bits - _IONIZING_ES_STOCK_BITS
        discard <= 0 && return value
        return _exact_rational(_DyadicSum(n >> discard, discard - trailing_zeros(d)))
    end
    power = _IONIZING_ES_STOCK_BITS - bits + ndigits(d; base = 2)
    quotient = power >= 0 ? div(n << power, d) : div(n, d << -power)
    # The bit lengths place the leading bit within one position.
    if ndigits(quotient; base = 2) > _IONIZING_ES_STOCK_BITS
        quotient >>= 1
        power -= 1
    end
    return _exact_rational(_DyadicSum(quotient, -power))
end

_ionizing_es_maxwell_in_cone(row) =
    row.mass >= 0 &&
    row.energy >= 0 &&
    sum(abs2, row.momentum) <= 2 * row.mass * row.energy &&
    (!iszero(row.mass) || iszero(row.energy))

# Velocity of the frame in which exhaust rounds its transfer. A cold stock uses
# its exact velocity. A warm stock uses the nearest Float64 velocity, which is
# exact when every source shares one represented drift. Any finite frame keeps
# the balances exact, so an unrepresentable component uses zero.
function _ionizing_es_maxwell_frame(stock)
    iszero(stock.thermal_energy) && return map(p -> p / stock.mass, stock.momentum)
    return map(stock.momentum) do component
        velocity = _from_exact(Float64, component / stock.mass)
        return isfinite(velocity) ? _exact_rational(velocity) : zero(_IonizingESQ)
    end
end

# Split the realizable `stock` into exhausted and remaining moments whose sum
# is exact. Mass, momentum and energy are rounded in the stock's own frame,
# because rounding the lab energy would lose a small internal energy. If either
# part is still unphysical, this interval keeps the unrounded split.
function _ionizing_es_maxwell_split(policy, opening, closing, stock)
    exposure = _ionizing_es_maxwell_exposure(policy, opening, closing)
    exposure >= 0 || throw(ArgumentError("neutral exhaust interval exposure must be nonnegative"))
    moments = (mass = stock.mass, energy = stock.energy, momentum = stock.momentum)
    if iszero(exposure) || iszero(stock.mass)
        return (removed = _ionizing_es_maxwell_zero_debit(), remaining = moments)
    end
    fraction = exposure / (1 + exposure)
    frame = _ionizing_es_maxwell_frame(stock)
    slip = map((p, u) -> p - stock.mass * u, stock.momentum, frame)
    frame_energy =
        stock.energy - sum(map(*, stock.momentum, frame)) + stock.mass * sum(abs2, frame) / 2
    mass = _ionizing_es_round_down(fraction * stock.mass)
    moved_slip = map(p -> _ionizing_es_round_down(fraction * p), slip)
    moved_energy = _ionizing_es_round_down(fraction * frame_energy)
    removed = (
        mass = mass,
        energy = moved_energy + sum(map(*, moved_slip, frame)) + mass * sum(abs2, frame) / 2,
        momentum = map((p, u) -> p + mass * u, moved_slip, frame),
    )
    remaining = _ionizing_es_maxwell_combine(-, moments, removed)
    if !(_ionizing_es_maxwell_in_cone(removed) && _ionizing_es_maxwell_in_cone(remaining))
        removed = _ionizing_es_scale_cell_maxwell_packet(fraction, moments)
        remaining = _ionizing_es_maxwell_combine(-, moments, removed)
    end
    return (; removed, remaining)
end

# With total exposure X and supply S, the amount remaining from S after
# subtracting only these drains is at least S / prod(1+xᵢ). Late feed,
# other sinks and rounding withdrawals down can only reduce the drain.
# Since exp(-X) >= (2-X)/(2+X), the upper bound below is rational even
# for long histories. For transported cells use the supply in the region
# that can exchange stock through the periodic remap.
function _ionizing_es_exhaust_bound(removed, supplied, exposure)
    return (2 + exposure) * removed <= 2 * exposure * supplied &&
           (iszero(supplied) || removed < supplied)
end

function _ionizing_es_maxwell_validate_removed(row)
    row isa _IonizingESMaxwellDebit &&
        all(isfinite, (row.mass, row.energy, row.momentum...)) &&
        _ionizing_es_maxwell_in_cone(row) ||
        throw(ArgumentError("Maxwellian neutral exhaust moments are outside their physical cone"))
    return row
end

function _ionizing_es_maxwell_validate_exhaust(last, total, step)
    recent = _ionizing_es_maxwell_validate_removed(last)
    cumulative = _ionizing_es_maxwell_validate_removed(total)
    previous =
        _ionizing_es_maxwell_validate_removed(_ionizing_es_maxwell_combine(-, cumulative, recent))
    if step <= 1
        previous == _ionizing_es_maxwell_zero_debit() ||
            throw(ArgumentError("initial Maxwellian exhaust history has a prior removal"))
        step != 0 ||
            recent == previous ||
            throw(ArgumentError("unadvanced Maxwellian bath cannot have exhaust work"))
    end
    return previous
end

# Exact remaining bath moments are initial plus inflow minus reactions and exhaust.
# Theta = K - |P|^2/(2M). Mixing two physical stocks is physical because their
# internal energies add along with the nonnegative relative bulk-motion energy.
# Removing a target of mass dm at u from a bath with mass M and bulk velocity U
# changes Theta by
# -dm*M/(2*(M-dm))*|u-U|^2 <= 0, so a nonnegative final Theta covers every
# intermediate state of the batch in any order.
function _ionizing_es_maxwell_state(
    st,
    bath::_IonizingESMaxwellBath,
    debit,
    time,
    exhaust = bath.total_exhaust,
)
    Q = _exact_rational
    initial_mass = _ionizing_es_maxwell_unit_mass(st) * st.initial_neutral
    drift = map(Q, st.neutral_velocity)
    mass = initial_mass - debit.mass
    momentum = map((u, p) -> initial_mass * u - p, drift, debit.momentum)
    energy = bath.thermal_energy + initial_mass * sum(abs2, drift) / 2 - debit.energy
    if bath.feed !== nothing && !iszero(time)
        incoming = _ionizing_es_maxwell_inflow(st, bath.feed, time)
        mass += incoming.mass
        momentum = map(+, momentum, incoming.momentum)
        energy += incoming.energy
    end
    if exhaust !== nothing
        mass -= exhaust.mass
        momentum = map(-, momentum, exhaust.momentum)
        energy -= exhaust.energy
    end
    return _ionizing_es_maxwell_realizable(mass, momentum, energy)
end

function _ionizing_es_maxwell_realizable(mass, momentum, energy)
    mass >= 0 || throw(ArgumentError("ionization batch exceeds the Maxwellian bath inventory"))
    if iszero(mass)
        all(iszero, momentum) && iszero(energy) || throw(
            ArgumentError(
                "exhausting the Maxwellian ionization bath leaves unbalanced momentum or energy",
            ),
        )
        z = zero(_IonizingESQ)
        return (; mass, momentum, energy, bulk_energy = z, thermal_energy = z)
    end
    bulk_energy = sum(abs2, momentum) / (2 * mass)
    thermal_energy = energy - bulk_energy
    thermal_energy >= 0 ||
        throw(ArgumentError("ionization batch exceeds the Maxwellian bath thermal energy"))
    return (; mass, momentum, energy, bulk_energy, thermal_energy)
end

function _ionizing_es_maxwell_parameters(::Type{T}, state) where {T}
    state.mass > 0 ||
        throw(ArgumentError("an exhausted Maxwellian ionization bath has no velocity distribution"))
    drift = map(state.momentum) do component
        value = _from_exact(T, component / state.mass)
        isfinite(value) && (iszero(component) || !iszero(value)) || throw(
            ArgumentError("Maxwellian ionization bath bulk velocity must remain represented"),
        )
        value
    end
    thermal = _sqrt_from_exact(T, 2 * state.thermal_energy / (3 * state.mass))
    isfinite(thermal) && (iszero(state.thermal_energy) || thermal > 0) ||
        throw(ArgumentError("Maxwellian ionization bath thermal speed must remain represented"))
    return (; state, drift, thermal)
end

function _ionizing_es_maxwell_validate_bath_clock(previous::T, time::T, step::Int, h::T) where {T}
    if step == 0
        iszero(previous) ||
            throw(ArgumentError("initial Maxwellian bath has a preceding source time"))
    else
        next, _ = _validated_step_clock(previous, step - 1, h)
        _resolved_clock_lower_bound(T, step - 1) <= previous < time &&
            iszero(previous) == (step == 1) &&
            isequal(next, time) ||
            throw(ArgumentError("Maxwellian bath clock differs from its latest accepted interval"))
    end
    return nothing
end

# Opening batch at the bath state after `debit`, with `remaining` the
# unconsumed neutral weight. Threshold and rate laws match the stream batch.
function _ionizing_es_maxwell_batch(
    st,
    bath::_IonizingESMaxwellBath{T},
    section,
    remaining,
    debit,
    time,
    exhaust = bath.total_exhaust,
) where {T}
    state = _ionizing_es_maxwell_state(st, bath, debit, time, exhaust)
    parameters = _ionizing_es_maxwell_parameters(T, state)
    rate_scale, law = _ionizing_es_target_law(st, section)
    threshold = 2 * _exact_rational(st.E_iz) / _ionizing_es_relative_energy_mass(st)
    rate = rate_scale * remaining
    return _IonizationMaxwellBatch(
        parameters.drift,
        parameters.thermal,
        rate,
        threshold,
        law,
        NTuple{3,T}[],
        NTuple{3,_IonizingESQ}[],
        Int[],
        NTuple{3,T}[],
        _ionization_target_bounds(threshold, law, NTuple{3,T}[], (rate,)),
    )
end

_ionization_has_targets(batch::_IonizationMaxwellBatch, rate) = batch.rate > 0
_ionization_sampled_rate(batch::_IonizationMaxwellBatch, j) = batch.rate
_ionization_event_frame(batch::_IonizationSampledTargetBatch, k) = batch.frames[k]

function _ionization_birth_velocities(
    batch::_IonizationSampledTargetBatch{T},
    k,
    drift::NTuple{3,T},
    vth,
    rng,
) where {T}
    u = batch.samples[k]
    return (u..., u...)
end

# A populated bath draws three target components before checking eligibility.
# A cold bath takes no target draws. A positive probability takes one draw.
function _ionizing_es_sample_target(
    batch::_IonizationSampledTargetBatch{T},
    j::Int,
    drift::NTuple{3,T},
    thermal::T,
    velocity,
    dt,
    rng,
) where {T}
    u = if iszero(thermal)
        drift
    else
        ntuple(c -> _neutral_sample(drift[c], thermal, randn(rng, T), batch.corrected), Val(3))
    end
    all(isfinite, u) || throw(ArgumentError("sampled Maxwellian ionization targets must be finite"))
    bounds = batch.bounds
    v, target = map(_enclose, velocity), map(_enclose, u)
    choice = _ionization_choice(T, _bounded_hazard(T, bounds, v, target, bounds.rates[j]), dt, rng)
    choice.certain && !choice.reacts && return nothing
    Q = _exact_rational
    frame = map(Q, u)
    choice.certain && return u, frame
    speed_squared = sum(abs2, map(-, map(Q, velocity), frame))
    speed_squared > batch.threshold_speed_squared || return nothing
    rate = _ionization_sampled_rate(batch, j)
    coefficient = _ionization_target_coefficient(batch.cross_section, rate, speed_squared)
    coefficient === nothing && return nothing
    hazard = coefficient * _scaled_positive_rational_root(T, speed_squared, RoundNearest)
    probability = -expm1(-_from_exact(T, Q(dt) * hazard))
    !iszero(probability) && _ionization_draw(choice, rng) < probability || return nothing
    return u, frame
end

function _ionizing_es_record_sample!(batch::_IonizationSampledTargetBatch, u, frame, p, velocity)
    push!(batch.samples, u)
    push!(batch.frames, frame)
    push!(batch.primaries, p)
    push!(batch.incoming, (velocity[1], velocity[2], velocity[3]))
    return true
end

function _ionization_select_target!(
    batch::_IonizationMaxwellBatch{T},
    velocity,
    me,
    Eiz,
    rate,
    dt,
    rng,
    p,
) where {T}
    (; drift, thermal) = batch
    selected = _ionizing_es_sample_target(batch, 1, drift, thermal, velocity, dt, rng)
    selected === nothing && return false
    return _ionizing_es_record_sample!(batch, selected..., p, velocity)
end

function _ionizing_es_maxwell_debit(unit_mass, samples, weights)
    length(samples) == length(weights) ||
        throw(ArgumentError("Maxwellian ionization bath requires one target for each birth pair"))
    energy = _ExactTripleSum()
    momentum = ntuple(_ -> _ExactProductSum(), 3)
    for (u, w) in zip(samples, weights)
        all(isfinite, u) && isfinite(w) && w > 0 ||
            throw(ArgumentError("Maxwellian ionization bath debit requires finite targets"))
        for c = 1:3
            _add_product!(energy, w, u[c], u[c])
            _add_product!(momentum[c], w, u[c])
        end
    end
    return (
        mass = unit_mass * _exact_float_sum(weights),
        energy = unit_mass * _exact_rational(energy) / 2,
        momentum = map(p -> unit_mass * _exact_rational(p), momentum),
    )
end

function _ionizing_es_maxwell_diagnostics(st, bath::_IonizingESMaxwellBath{T}) where {T}
    state = _ionizing_es_maxwell_state(st, bath, bath.total_debit, st.time)
    weight = _ionizing_es_neutral_supply(st, st.time) - st.total.neutral
    remaining = if iszero(state.mass)
        (
            weight = weight,
            mass = state.mass,
            momentum = state.momentum,
            energy = state.energy,
            bulk_velocity = nothing,
            thermal_speed = nothing,
            thermal_energy = state.thermal_energy,
            temperature_energy = nothing,
        )
    else
        parameters = _ionizing_es_maxwell_parameters(T, state)
        (
            weight = weight,
            mass = state.mass,
            momentum = state.momentum,
            energy = state.energy,
            bulk_velocity = parameters.drift,
            thermal_speed = parameters.thermal,
            thermal_energy = state.thermal_energy,
            temperature_energy = 2 * state.thermal_energy / (3 * weight),
        )
    end
    diagnostic = (
        configuration = (
            inventory = st.initial_neutral,
            velocity = st.neutral_velocity,
            thermal_energy = bath.thermal_energy,
        ),
        remaining = remaining,
        last = (
            debit = bath.last_debit,
            bath_work = bath.last_bath_work,
            primary_lab_loss = st.last.kinetic_loss + bath.last_bath_work,
        ),
        total = (
            debit = bath.total_debit,
            bath_work = bath.bath_work,
            primary_lab_loss = st.total.kinetic_loss + bath.bath_work,
        ),
    )
    if bath.feed !== nothing
        feed = (
            configuration = _ionizing_es_maxwell_feed_record(bath.feed),
            last = _ionizing_es_maxwell_inflow(st, bath.feed, bath.previous_time, st.time),
            total = _ionizing_es_maxwell_inflow(st, bath.feed, st.time),
        )
        diagnostic = (; diagnostic..., feed)
    end
    bath.exhaust === nothing && return diagnostic
    exposure = _ionizing_es_maxwell_exposure(bath.exhaust, bath.previous_time, st.time)
    unit_mass = _ionizing_es_maxwell_unit_mass(st)
    with_weight(row) = (; weight = row.mass / unit_mass, row...)
    return (;
        diagnostic...,
        exhaust = (
            configuration = _ionizing_es_maxwell_exhaust_record(bath.exhaust),
            last_exposure = exposure,
            last_fraction = exposure / (1 + exposure),
            last = with_weight(bath.last_exhaust),
            total = with_weight(bath.total_exhaust),
        ),
    )
end
