# Finite-mass impact with prescribed cold targets and an exact CM threshold.
struct _IonizationImpactFrame{T}
    neutral_mass::T
    electron_fraction::T
    drift::NTuple{3,_IonizingESQ}
    reduced_mass::_IonizingESQ
end

struct _IonizationTabulatedImpact{T,C}
    frame::_IonizationImpactFrame{T}
    density::_IonizingESQ
    law::C
end

const _IonizingESImpactWitness{T} = @NamedTuple{
    primary_id::UInt64,
    incoming::NTuple{3,T},
    electron_direction::NTuple{3,T},
    ion_direction::NTuple{3,T},
}

const _IonizingESImpactOutcome{T} =
    @NamedTuple{primary::NTuple{3,T}, secondary::NTuple{3,T}, ion::NTuple{3,T}}

const _IonizingESImpactExchange = @NamedTuple{
    kinetic_before::_IonizingESQ,
    kinetic_after::_IonizingESQ,
    momentum_before::NTuple{3,_IonizingESQ},
    momentum_after::NTuple{3,_IonizingESQ},
    available::_IonizingESQ,
    electron_mode_rounding::_IonizingESQ,
    ion_mode_rounding::_IonizingESQ,
    lab_rounding::_IonizingESQ,
}

function _ionizing_es_zero_impact()
    z = zero(_IonizingESQ)
    p = (z, z, z)
    return _IonizingESImpactExchange((z, z, p, p, z, z, z, z))
end

function _ionizing_es_impact_combine(op, a::_IonizingESImpactExchange, b::_IonizingESImpactExchange)
    return _IonizingESImpactExchange(map(values(a), values(b)) do left, right
        left isa Tuple ? map(op, left, right) : op(left, right)
    end)
end

function _ionizing_es_impact_scale(a::_IonizingESImpactExchange, weight)
    return _IonizingESImpactExchange(
        map(values(a)) do value
            value isa Tuple ? map(component -> weight * component, value) : weight * value
        end,
    )
end

mutable struct _IonizingESImpactWork{T}
    const frame::_IonizationImpactFrame{T}
    const witnesses::Vector{_IonizingESImpactWitness{T}}
    exchange::_IonizingESImpactExchange
    batch_rng_before::Union{Nothing,Random.Xoshiro}
end

mutable struct _IonizingESImpactRecoil{T}
    const frame::_IonizationImpactFrame{T}
    witnesses::Vector{_IonizingESImpactWitness{T}}
    last::_IonizingESImpactExchange
    total::_IonizingESImpactExchange
    batch_rng_before::Union{Nothing,Random.Xoshiro}
end

_ionizing_es_impact_candidate(::Nothing) = nothing
function _ionizing_es_impact_candidate(impact::_IonizingESImpactRecoil{T}) where {T}
    return _IonizingESImpactWork(
        impact.frame,
        _IonizingESImpactWitness{T}[],
        _ionizing_es_zero_impact(),
        nothing,
    )
end

function _ionizing_es_impact_setup(::Type{T}, config, drift, factors) where {T}
    config === nothing && return nothing
    config isa NamedTuple &&
        length(config) == 2 &&
        haskey(config, :neutral_mass) &&
        haskey(config, :electron_fraction) &&
        config.neutral_mass isa Real &&
        config.electron_fraction isa Real ||
        throw(ArgumentError("impact_recoil requires neutral_mass and electron_fraction"))
    mass = _require_finite_positive_real("impact recoil neutral_mass", config.neutral_mass, T)
    fraction = _require_finite_positive_real(
        "impact recoil electron_fraction",
        config.electron_fraction,
        T,
    )
    config.electron_fraction < 1 && fraction < one(T) || throw(
        ArgumentError("impact recoil electron_fraction must remain strictly between zero and one"),
    )
    Q = _exact_rational
    m, M = Q(factors[1][2]), Q(factors[2][2])
    Mn = Q(mass)
    Mn == m + M || throw(
        ArgumentError(
            "impact recoil neutral mass must exactly equal represented electron plus ion mass",
        ),
    )
    frame = _IonizationImpactFrame(mass, fraction, map(Q, drift), m * Mn / (m + Mn))
    z = _ionizing_es_zero_impact()
    return _IonizingESImpactRecoil(frame, _IonizingESImpactWitness{T}[], z, z, nothing)
end

_ionizing_es_impact_config(impact) =
    (neutral_mass = impact.frame.neutral_mass, electron_fraction = impact.frame.electron_fraction)

function _ionizing_es_impact_frame(frame::_IonizationImpactFrame, drift::NTuple{3,_IonizingESQ})
    return _IonizationImpactFrame(
        frame.neutral_mass,
        frame.electron_fraction,
        drift,
        frame.reduced_mass,
    )
end

_ionization_event_frame(frame::_IonizationImpactFrame, k) = frame.drift
_ionization_event_frame(batch::_IonizationTabulatedImpact, k) = batch.frame.drift
_ionization_has_targets(batch::_IonizationTabulatedImpact, rate) = batch.density > 0

function _ionizing_es_impact_speed_squared(frame::_IonizationImpactFrame, velocity)
    return sum(abs2, map(-, map(_exact_rational, velocity), frame.drift))
end

function _ionizing_es_impact_probability(::Type{T}, speed_squared, rate, dt) where {T}
    depth = _exact_rational(rate) * _exact_rational(dt)
    return -expm1(-_sqrt_from_exact(T, depth^2 * speed_squared))
end

function _ionization_candidate_probability(
    frame::_IonizationImpactFrame{T},
    velocity,
    me,
    Eiz,
    rate,
    dt,
) where {T}
    speed_squared = _ionizing_es_impact_speed_squared(frame, velocity)
    frame.reduced_mass * speed_squared > 2 * _exact_rational(Eiz) || return nothing
    return _ionizing_es_impact_probability(T, speed_squared, rate, dt)
end

function _ionization_candidate_probability(
    batch::_IonizationTabulatedImpact{T},
    velocity,
    me,
    Eiz,
    rate,
    dt,
) where {T}
    frame = batch.frame
    speed_squared = _ionizing_es_impact_speed_squared(frame, velocity)
    frame.reduced_mass * speed_squared > 2 * _exact_rational(Eiz) || return nothing
    coefficient = _ionization_target_coefficient(batch.law, batch.density, speed_squared)
    coefficient === nothing && return nothing
    return _ionizing_es_impact_probability(T, speed_squared, coefficient, dt)
end

function _ionizing_es_impact_mode(::Type{T}, direction, energy, reduced_mass) where {T}
    all(isfinite, direction) ||
        throw(ArgumentError("impact recoil requires finite Jacobi directions"))
    draw = map(_exact_rational, direction)
    norm2 = sum(abs2, draw)
    norm2 > 0 || throw(ArgumentError("impact recoil requires nonzero Jacobi directions"))
    speed2 = 2energy / (reduced_mass * norm2)
    mode = map(direction, draw) do original, component
        copysign(_sqrt_from_exact(T, component^2 * speed2), original)
    end
    all(isfinite, mode) && any(!iszero, mode) ||
        throw(ArgumentError("impact recoil Jacobi motion exceeds its represented range"))
    return map(_exact_rational, mode)
end

function _ionizing_es_impact_outcome(
    frame::_IonizationImpactFrame{T},
    witness::_IonizingESImpactWitness{T},
    electron_mass,
    ion_mass,
    Eiz,
) where {T}
    Q = _exact_rational
    m, M, Mn = Q(electron_mass), Q(ion_mass), Q(frame.neutral_mass)
    mass = 2m + M
    Mn == m + M || throw(ArgumentError("impact recoil product mass differs from the target"))
    all(isfinite, witness.incoming) ||
        throw(ArgumentError("impact recoil requires finite incoming velocities"))
    incoming = map(Q, witness.incoming)
    available = frame.reduced_mass * sum(abs2, map(-, incoming, frame.drift)) / 2 - Q(Eiz)
    available > 0 || throw(ArgumentError("impact recoil event is below its strict CM threshold"))
    electron_energy = Q(frame.electron_fraction) * available
    ion_energy = available - electron_energy
    μe, μi = m / 2, 2m * M / mass
    # a = v_primary - v_secondary, b = (v_primary + v_secondary)/2 - v_ion.
    a = _ionizing_es_impact_mode(T, witness.electron_direction, electron_energy, μe)
    b = _ionizing_es_impact_mode(T, witness.ion_direction, ion_energy, μi)
    momentum_before = map((v, u) -> m * v + Mn * u, incoming, frame.drift)
    center = map(p -> p / mass, momentum_before)
    pair_center = map((u, v) -> u + (M / mass) * v, center, b)
    primary = map((u, v) -> _from_exact(T, u + v / 2), pair_center, a)
    secondary = map((u, v) -> _from_exact(T, u - v / 2), pair_center, a)
    ion = map((u, v) -> _from_exact(T, u - (2m / mass) * v), center, b)
    all(v -> all(isfinite, v), (primary, secondary, ion)) ||
        throw(ArgumentError("impact recoil lab velocities exceed their represented range"))
    p, e, i = map(Q, primary), map(Q, secondary), map(Q, ion)
    p != e && any(c -> (p[c] + e[c]) / 2 != i[c], 1:3) ||
        throw(ArgumentError("impact recoil lost a Jacobi mode in the represented lab velocities"))
    kinetic_before = (m * sum(abs2, incoming) + Mn * sum(abs2, frame.drift)) / 2
    kinetic_after = (m * (sum(abs2, p) + sum(abs2, e)) + M * sum(abs2, i)) / 2
    momentum_after = map((x, y, z) -> m * (x + y) + M * z, p, e, i)
    represented_e, represented_i = μe * sum(abs2, a) / 2, μi * sum(abs2, b) / 2
    exact_lab = sum(abs2, momentum_before) / (2mass) + represented_e + represented_i
    exchange = (
        kinetic_before = kinetic_before,
        kinetic_after = kinetic_after,
        momentum_before = momentum_before,
        momentum_after = momentum_after,
        available = available,
        electron_mode_rounding = represented_e - electron_energy,
        ion_mode_rounding = represented_i - ion_energy,
        lab_rounding = kinetic_after - exact_lab,
    )
    _ionizing_es_check_impact(exchange, Q(Eiz), 1)
    return (primary = primary, secondary = secondary, ion = ion), exchange
end

function _ionizing_es_check_impact(exchange, binding, count)
    exchange isa _IonizingESImpactExchange ||
        throw(ArgumentError("invalid impact recoil exchange types"))
    recoil = exchange
    finite = all(value -> value isa Tuple ? all(isfinite, value) : isfinite(value), recoil)
    finite &&
        recoil.kinetic_before >= 0 &&
        recoil.kinetic_after >= 0 &&
        recoil.kinetic_after - recoil.kinetic_before + binding ==
        recoil.electron_mode_rounding + recoil.ion_mode_rounding + recoil.lab_rounding &&
        (
            iszero(count) ? recoil == _ionizing_es_zero_impact() :
            0 < recoil.available <= recoil.kinetic_before - binding
        ) || throw(ArgumentError("impact recoil energy receipt does not balance"))
    return nothing
end

_ionizing_es_impact_directions(rng, ::Type{T}) where {T} =
    (ntuple(_ -> randn(rng, T), Val(3)), ntuple(_ -> randn(rng, T), Val(3)))

function _ionizing_es_impact_diagnostics(st, impact, remaining, stream_stock = nothing)
    ledger(exchange, ionization, debit) = merge(
        exchange,
        (
            binding = ionization.binding,
            neutral_debit = debit,
            momentum_rounding = map(-, exchange.momentum_after, exchange.momentum_before),
            birth_phase_energy = ionization.birth_phase_energy,
            birth_phase_momentum = ionization.birth_phase_momentum,
        ),
    )
    velocity, stock, last_debit, total_debit = if stream_stock === nothing
        (
            st.neutral_velocity,
            _ionizing_es_bulk(st, remaining),
            _ionizing_es_bulk(st, st.last.neutral),
            _ionizing_es_bulk(st, st.total.neutral),
        )
    else
        (
            stream_stock.velocity,
            stream_stock.remaining,
            stream_stock.last.neutral_debit,
            stream_stock.total.neutral_debit,
        )
    end
    return (
        configuration = _ionizing_es_impact_config(impact),
        velocity = velocity,
        remaining = stock,
        last = ledger(impact.last, st.last, last_debit),
        total = ledger(impact.total, st.total, total_debit),
    )
end

_ionization_prepare_events(target::_IonizationSingleTarget, work::_IonizingESImpactWork, rest...) =
    _ionization_prepare_events(target.source, work, rest...)

function _ionization_prepare_events(
    source::Union{
        _IonizationImpactFrame{T},
        _IonizationTabulatedImpact{T},
        _IonizationStreamBatch{T},
    },
    work::_IonizingESImpactWork{T},
    electrons,
    born,
    me,
    mi,
    Eiz,
    rng::Random.Xoshiro,
) where {T}
    sizehint!(work.witnesses, length(born))
    rows = Vector{_IonizingESImpactOutcome{T}}(undef, length(born))
    for (k, p) in enumerate(born)
        electron_direction, ion_direction = _ionizing_es_impact_directions(rng, T)
        details = (
            primary_id = electrons.id[p],
            incoming = ntuple(c -> electrons.v[c][p], 3),
            electron_direction = electron_direction,
            ion_direction = ion_direction,
        )
        frame =
            source isa _IonizationStreamBatch ?
            _ionizing_es_impact_frame(work.frame, _ionization_event_frame(source, k)) : work.frame
        outcome, exchange = _ionizing_es_impact_outcome(frame, details, me, mi, Eiz)
        work.exchange = _ionizing_es_impact_combine(
            +,
            work.exchange,
            _ionizing_es_impact_scale(exchange, _exact_rational(electrons.weight[p])),
        )
        push!(work.witnesses, details)
        rows[k] = outcome
    end
    return rows
end
