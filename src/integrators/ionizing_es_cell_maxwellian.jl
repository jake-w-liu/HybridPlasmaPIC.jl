# Independent cell Maxwellians store exact physical moments and the represented
# parameters derived from those moments for the next reaction batch.
const _IonizingESCellMaxwellRow{T} =
    @NamedTuple{inventory::_IonizingESQ, velocity::NTuple{3,T}, thermal_energy::_IonizingESQ}
const _IonizingESCellMaxwellTarget{T} = @NamedTuple{cell::Int, velocity::NTuple{3,T}}
const _IonizingESCellMaxwellState{T} =
    @NamedTuple{moments::_IonizingESMaxwellDebit, drift::NTuple{3,T}, thermal::T}

include("ionizing_es_cell_maxwellian_transport.jl")

mutable struct _IonizingESCellMaxwellBath{T}
    const rows::Vector{_IonizingESCellMaxwellRow{T}}
    const initial::Vector{_IonizingESMaxwellDebit}
    const unit_mass::_IonizingESQ
    const transport::Union{Nothing,_IonizingESCellMaxwellTransport}
    remaining::Vector{_IonizingESCellMaxwellState{T}}
    targets::Vector{_IonizingESCellMaxwellTarget{T}}
    last_debit::Dict{Int,_IonizingESMaxwellDebit}
    last_bath_work::_IonizingESQ
    bath_work::_IonizingESQ
    witnesses::Vector{_IonizingESMaxwellWitness{T}}
    batch_rng_before::Union{Nothing,Random.Xoshiro}

    function _IonizingESCellMaxwellBath{T}(
        rows::Vector{_IonizingESCellMaxwellRow{T}},
        initial::Vector{_IonizingESMaxwellDebit},
        unit_mass::_IonizingESQ,
        transport::Union{Nothing,_IonizingESCellMaxwellTransport},
        remaining::Vector{_IonizingESCellMaxwellState{T}},
        targets::Vector{_IonizingESCellMaxwellTarget{T}},
        last_debit::Dict{Int,_IonizingESMaxwellDebit},
        last_bath_work::_IonizingESQ,
        bath_work::_IonizingESQ,
        witnesses::Vector{_IonizingESMaxwellWitness{T}},
        batch_rng_before::Union{Nothing,Random.Xoshiro},
    ) where {T}
        return new{T}(
            rows,
            initial,
            unit_mass,
            transport,
            remaining,
            targets,
            last_debit,
            last_bath_work,
            bath_work,
            witnesses,
            batch_rng_before,
        )
    end
end

_ionizing_es_maxwell_exhaust_total(::_IonizingESCellMaxwellBath) = nothing

function _ionizing_es_cell_maxwell_state(::Type{T}, moments::_IonizingESMaxwellDebit) where {T}
    state = _ionizing_es_maxwell_realizable(moments.mass, moments.momentum, moments.energy)
    if iszero(state.mass)
        return (moments = moments, drift = ntuple(_ -> zero(T), Val(3)), thermal = zero(T))
    end
    parameters = _ionizing_es_maxwell_parameters(T, state)
    if iszero(state.thermal_energy)
        map(u -> _exact_rational(u) * state.mass, parameters.drift) == state.momentum ||
            throw(ArgumentError("cold cell Maxwellian drift must be exact at grid precision"))
    end
    return (moments = moments, drift = parameters.drift, thermal = parameters.thermal)
end

function _ionizing_es_cell_maxwell_setup(
    g::FourierGrid{D,T},
    config,
    factors,
    transport_policy,
) where {D,T}
    if config === nothing
        transport_policy === nothing ||
            throw(ArgumentError("neutral_cell_bath_transport requires neutral_cell_baths"))
        return nothing
    end
    count = foldl(Base.checked_mul, g.n; init = 1)
    ordered = _ionizing_es_cell_values(g, config, count, "neutral_cell_baths")
    Q = _exact_rational
    unit_mass = Q(factors[1][2]) + Q(factors[2][2])
    rows = _IonizingESCellMaxwellRow{T}[]
    initial = _IonizingESMaxwellDebit[]
    remaining = _IonizingESCellMaxwellState{T}[]
    for storage in (rows, initial, remaining)
        sizehint!(storage, count)
    end
    for row in ordered
        row isa NamedTuple && keys(row) == (:inventory, :velocity, :thermal_energy) || throw(
            ArgumentError("each neutral cell bath needs inventory, velocity and thermal_energy"),
        )
        inventory = _ionizing_es_maxwell_input(T, "neutral cell bath inventory", row.inventory)
        velocity = _ionizing_es_neutral_velocity(T, row.velocity)
        thermal =
            _ionizing_es_maxwell_input(T, "neutral cell bath thermal_energy", row.thermal_energy)
        mass = unit_mass * inventory
        drift = map(Q, velocity)
        moments = (
            mass = mass,
            energy = thermal + mass * sum(abs2, drift) / 2,
            momentum = map(u -> mass * u, drift),
        )
        push!(rows, (inventory = inventory, velocity = velocity, thermal_energy = thermal))
        push!(initial, moments)
        push!(remaining, _ionizing_es_cell_maxwell_state(T, moments))
    end
    z = zero(_IonizingESQ)
    transport = _ionizing_es_cell_maxwell_transport(initial, transport_policy)
    return _IonizingESCellMaxwellBath{T}(
        rows,
        initial,
        unit_mass,
        transport,
        remaining,
        _IonizingESCellMaxwellTarget{T}[],
        Dict{Int,_IonizingESMaxwellDebit}(),
        z,
        z,
        _IonizingESMaxwellWitness{T}[],
        nothing,
    )
end

function _ionizing_es_cell_maxwell_opening(bath::_IonizingESCellMaxwellBath, g, dt)
    bath.transport === nothing && return (stock = bath.remaining, before = nothing)
    before = map(row -> row.moments, bath.remaining)
    stock = _ionizing_es_translate_cell_maxwell(g, bath.remaining, dt)
    return (; stock, before)
end

struct _IonizationCellMaxwellBatch{T,D,C,B<:_IonizationTargetBounds} <:
       _IonizationSampledTargetBatch{T}
    opening::Vector{_IonizingESCellMaxwellState{T}}
    rate_per_mass::_IonizingESQ
    threshold_speed_squared::_IonizingESQ
    cross_section::C
    position::NTuple{D,Vector{T}}
    dimensions::NTuple{D,Int}
    inverse_cell_length::NTuple{D,_IonizingESQ}
    cells::Vector{Int}
    samples::Vector{NTuple{3,T}}
    frames::Vector{NTuple{3,_IonizingESQ}}
    primaries::Vector{Int}
    incoming::Vector{NTuple{3,T}}
    bounds::B
    cell_bounds::NTuple{D,_Enclosure}
    corrected::Base.RefValue{Union{Nothing,Bool}}

    function _IonizationCellMaxwellBatch(
        opening::Vector{_IonizingESCellMaxwellState{T}},
        rate_per_mass::_IonizingESQ,
        threshold_speed_squared::_IonizingESQ,
        cross_section::C,
        position::NTuple{D,Vector{T}},
        dimensions::NTuple{D,Int},
        inverse_cell_length::NTuple{D,_IonizingESQ},
        cells::Vector{Int},
        samples::Vector{NTuple{3,T}},
        frames::Vector{NTuple{3,_IonizingESQ}},
        primaries::Vector{Int},
        incoming::Vector{NTuple{3,T}},
        bounds::B,
    ) where {T,D,C,B<:_IonizationTargetBounds}
        return new{T,D,C,B}(
            opening,
            rate_per_mass,
            threshold_speed_squared,
            cross_section,
            position,
            dimensions,
            inverse_cell_length,
            cells,
            samples,
            frames,
            primaries,
            incoming,
            bounds,
            map(_enclose, inverse_cell_length),
            Ref{Union{Nothing,Bool}}(false),
        )
    end
end

function _ionizing_es_cell_maxwell_batch(
    st,
    bath::_IonizingESCellMaxwellBath{T},
    opening,
    position,
) where {T}
    g = st.inner.g
    scale, law = _ionizing_es_target_law(st, st.cross_section)
    rate_per_mass = length(opening) * scale / bath.unit_mass
    threshold = 2 * _exact_rational(st.E_iz) / _ionizing_es_relative_energy_mass(st)
    # Every electron draws its own target velocity, so only the rates are known before.
    rates = Iterators.map(target -> rate_per_mass * target.moments.mass, opening)
    return _IonizationCellMaxwellBatch(
        opening,
        rate_per_mass,
        threshold,
        law,
        position,
        g.n,
        map((cells, period) -> cells / _exact_rational(period), g.n, g.L),
        Int[],
        NTuple{3,T}[],
        NTuple{3,_IonizingESQ}[],
        Int[],
        NTuple{3,T}[],
        _ionization_target_bounds(threshold, law, NTuple{3,T}[], rates),
    )
end

# The step constructs a batch only with positive total opening inventory and
# an active cross section. Empty cells consume no target or Bernoulli draws.
_ionization_has_targets(::_IonizationCellMaxwellBatch, rate) = true
_ionization_sampled_rate(batch::_IonizationCellMaxwellBatch, j) =
    batch.rate_per_mass * batch.opening[j].moments.mass

function _ionization_select_target!(
    batch::_IonizationCellMaxwellBatch,
    velocity,
    me,
    Eiz,
    rate,
    dt,
    rng,
    p,
)
    (; position, dimensions, inverse_cell_length, cell_bounds) = batch
    j = _ionization_target_cell(position, dimensions, inverse_cell_length, cell_bounds, p)
    target = batch.opening[j]
    iszero(target.moments.mass) && return false
    (; drift, thermal) = target
    selected = _ionizing_es_sample_target(batch, j, drift, thermal, velocity, dt, rng)
    selected === nothing && return false
    push!(batch.cells, j)
    return _ionizing_es_record_sample!(batch, selected..., p, velocity)
end

function _ionizing_es_cell_maxwell_debits(unit_mass, ncell, targets, weights)
    length(targets) == length(weights) ||
        throw(ArgumentError("cell Maxwellian ionization requires one target for each birth pair"))
    Q = _exact_rational
    z = _ionizing_es_maxwell_zero_debit()
    by_cell = Dict{Int,_IonizingESMaxwellDebit}()
    for (target, weight) in zip(targets, weights)
        j, u = target.cell, target.velocity
        1 <= j <= ncell && all(isfinite, u) && isfinite(weight) && weight > 0 ||
            throw(ArgumentError("invalid cell Maxwellian ionization target or birth weight"))
        mass = unit_mass * Q(weight)
        v = map(Q, u)
        entry = (mass = mass, energy = mass * sum(abs2, v) / 2, momentum = map(c -> mass * c, v))
        by_cell[j] = _ionizing_es_maxwell_combine(+, get(by_cell, j, z), entry)
    end
    total = _ionizing_es_cell_maxwell_total(values(by_cell))
    return (; by_cell, total)
end

_ionizing_es_cell_maxwell_total(rows) = foldl(
    (a, b) -> _ionizing_es_maxwell_combine(+, a, b),
    rows;
    init = _ionizing_es_maxwell_zero_debit(),
)

function _ionizing_es_cell_maxwell_withdraw(::Type{T}, moments, debit) where {T}
    left = _ionizing_es_maxwell_combine(-, moments, debit)
    return _ionizing_es_cell_maxwell_state(T, left)
end

function _ionizing_es_cell_maxwell_candidate(
    bath::_IonizingESCellMaxwellBath{T},
    batch::_IonizationCellMaxwellBatch{T},
    weights,
) where {T}
    targets = map(eachindex(batch.cells, batch.samples)) do i
        (cell = batch.cells[i], velocity = batch.samples[i])
    end
    recent = _ionizing_es_cell_maxwell_debits(bath.unit_mass, length(bath.rows), targets, weights)
    updated = Dict{Int,_IonizingESCellMaxwellState{T}}(
        j => _ionizing_es_cell_maxwell_withdraw(T, batch.opening[j].moments, debit) for
        (j, debit) in recent.by_cell
    )
    return (; targets, recent.by_cell, recent.total, updated)
end

function _ionizing_es_cell_maxwell_phase(
    bath::_IonizingESCellMaxwellBath{T},
    opening,
    batch,
    recent,
    ids,
    before,
    work,
    active,
    events,
    total_events,
) where {T}
    if bath.transport !== nothing
        opening.before isa Vector{_IonizingESMaxwellDebit} ||
            throw(ArgumentError("cell Maxwellian transport lacks its opening moments"))
    end
    witnesses = if batch isa _IonizationCellMaxwellBatch{T}
        _ionizing_es_maxwell_witnesses(batch, ids)
    else
        _IonizingESMaxwellWitness{T}[]
    end
    (before !== nothing) == active &&
        length(witnesses) == events &&
        (recent === nothing ? iszero(events) : length(recent.targets) == events) ||
        throw(ArgumentError("cell Maxwellian source candidate differs from its births"))
    recent === nothing || sizehint!(bath.targets, total_events; shrink = false)
    transport = bath.transport
    cumulative = if transport === nothing || recent === nothing
        nothing
    else
        Dict{Int,_IonizingESMaxwellDebit}(
            j => _ionizing_es_maxwell_combine(+, transport.total_debit[j], debit) for
            (j, debit) in recent.by_cell
        )
    end
    return (;
        opening,
        recent,
        cumulative,
        witnesses,
        before,
        work,
        total_work = bath.bath_work + work,
    )
end

function _ionizing_es_cell_maxwell_publish!(bath::_IonizingESCellMaxwellBath, phase)
    transport = bath.transport
    if transport !== nothing
        bath.remaining = phase.opening.stock
        transport.before = phase.opening.before::Vector{_IonizingESMaxwellDebit}
        if phase.cumulative !== nothing
            for (j, debit) in phase.cumulative
                transport.total_debit[j] = debit
            end
        end
    end
    recent = phase.recent
    if recent === nothing
        empty!(bath.last_debit)
    else
        append!(bath.targets, recent.targets)
        for (j, row) in recent.updated
            bath.remaining[j] = row
        end
        bath.last_debit = recent.by_cell
    end
    bath.witnesses = phase.witnesses
    bath.batch_rng_before = phase.before
    bath.last_bath_work = phase.work
    bath.bath_work = phase.total_work
    return nothing
end

function _ionizing_es_cell_maxwell_boundary(st, bath::_IonizingESCellMaxwellBath)
    opening = st.total.neutral - st.last.neutral < st.initial_neutral
    active =
        _ionizing_es_cell_active(st, st.step, nparticles(st.species[1]) - st.last.events, opening)
    length(bath.targets) == st.total.events &&
        length(bath.witnesses) == st.last.events &&
        (bath.batch_rng_before !== nothing) == active &&
        _ionizing_es_cell_maxwell_total(values(bath.last_debit)).mass ==
        bath.unit_mass * st.last.neutral ||
        throw(ArgumentError("cell Maxwellian source phase differs from its accepted births"))
    return nothing
end

function _ionizing_es_cell_maxwell_diagnostics(st, bath::_IonizingESCellMaxwellBath)
    stock = bath.remaining
    z = _ionizing_es_maxwell_zero_debit()
    remaining = map(stock) do cell
        moments = cell.moments
        empty = iszero(moments.mass)
        state = _ionizing_es_maxwell_realizable(moments.mass, moments.momentum, moments.energy)
        return (
            weight = moments.mass / bath.unit_mass,
            moments...,
            thermal_energy = state.thermal_energy,
            bulk_velocity = empty ? nothing : cell.drift,
            thermal_speed = empty ? nothing : cell.thermal,
        )
    end
    latest = [get(bath.last_debit, j, z) for j in eachindex(stock)]
    transport = bath.transport
    cumulative = if transport === nothing
        [_ionizing_es_maxwell_combine(-, bath.initial[j], stock[j].moments) for j in eachindex(stock)]
    else
        copy(transport.total_debit)
    end
    g = st.inner.g
    result = (
        configuration = copy(bath.rows),
        cell_shape = g.n,
        cell_volume = prod(_exact_rational, g.L) / length(stock),
        remaining = remaining,
        last = (
            per_cell = latest,
            debit = _ionizing_es_cell_maxwell_total(values(bath.last_debit)),
            bath_work = bath.last_bath_work,
            primary_lab_loss = st.last.kinetic_loss + bath.last_bath_work,
        ),
        total = (
            per_cell = cumulative,
            debit = _ionizing_es_cell_maxwell_total(cumulative),
            bath_work = bath.bath_work,
            primary_lab_loss = st.total.kinetic_loss + bath.bath_work,
        ),
    )
    transport === nothing && return result
    return merge(
        result,
        (transport = _ionizing_es_cell_maxwell_transport_diagnostics(st, bath, transport),),
    )
end
