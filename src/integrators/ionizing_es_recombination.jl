const _IonizingESRecombinationEvent{T} =
    @NamedTuple{ids::NTuple{2,UInt64}, electron_velocity::NTuple{3,T}, ion_velocity::NTuple{3,T}}
const _IonizingESRecombinationExchange = @NamedTuple{
    events::Int,
    neutral::_IonizingESQ,
    removed_kinetic::_IonizingESQ,
    neutral_energy::_IonizingESQ,
    neutral_momentum::NTuple{3,_IonizingESQ},
    binding_release::_IonizingESQ,
    radiation::_IonizingESQ,
    field_work::_IonizingESQ,
}

function _zero_es_recombination()
    z = zero(_IonizingESQ)
    return (
        events = 0,
        neutral = z,
        removed_kinetic = z,
        neutral_energy = z,
        neutral_momentum = (z, z, z),
        binding_release = z,
        radiation = z,
        field_work = z,
    )
end

mutable struct _IonizingESRecombination{T}
    const rate::T
    const weight::T
    const rng::Random.Xoshiro
    const candidate_rng::Random.Xoshiro
    events::Vector{_IonizingESRecombinationEvent{T}}
    inventory::NTuple{2,Vector{UInt64}}
    last::_IonizingESRecombinationExchange
    total::_IonizingESRecombinationExchange
end

const _IonizingESPartialRecombinationEvent{T} = @NamedTuple{
    step::Int,
    ids::NTuple{2,UInt64},
    before::NTuple{2,T},
    debit::T,
    after::NTuple{2,T},
    electron_velocity::NTuple{3,T},
    ion_velocity::NTuple{3,T},
}
const _IonizingESBirthWeight{T} = @NamedTuple{step::Int, weight::T}
const _IonizingESWeightInventory{T} = NTuple{2,Vector{Pair{UInt64,T}}}

include("ionizing_es_ballistic_products.jl")

mutable struct _IonizingESPartialRecombination{T,P<:Union{Nothing,_IonizingESBallisticProducts}}
    const rate::T
    const rng::Random.Xoshiro
    const candidate_rng::Random.Xoshiro
    const transport::P
    events::Vector{_IonizingESPartialRecombinationEvent{T}}
    births::Vector{_IonizingESBirthWeight{T}}
    seeds::_IonizingESWeightInventory{T}
    inventory::_IonizingESWeightInventory{T}
    last::_IonizingESRecombinationExchange
    total::_IonizingESRecombinationExchange
end

_ionizing_es_weight_inventory(species) =
    ntuple(s -> map((id, weight) -> id => weight, species[s].id, species[s].weight), 2)

_ionizing_es_common_ids(species) = ntuple(s -> copy(species[s].id), 2)

function _ionizing_es_recombination_setup(::Type{T}, config, species) where {T}
    config === nothing && return nothing
    config isa NamedTuple &&
        haskey(config, :rate) &&
        haskey(config, :rng) &&
        config.rate isa Real &&
        config.rng isa Random.Xoshiro ||
        throw(ArgumentError("recombination requires a rate and an independent Xoshiro stream"))
    ballistic =
        keys(config) == (:rate, :policy, :rng, :neutral_transport) &&
        config.neutral_transport === :ballistic
    partial =
        (keys(config) == (:rate, :policy, :rng) || ballistic) && config.policy === :unequal_weight
    weight = get(config, :weight, nothing)
    partial ||
        (keys(config) == (:rate, :weight, :rng) && weight isa Real) ||
        throw(
            ArgumentError(
                "recombination requires (rate, weight, rng) or (rate, policy=:unequal_weight, rng)" *
                " with optional neutral_transport=:ballistic for unequal weights",
            ),
        )
    rate = _require_finite_positive_real("recombination rate", config.rate, T)
    rng = config.rng
    _validate_collisional_rng(rng)
    empty = _zero_es_recombination()
    if partial
        seeds = _ionizing_es_weight_inventory(species)
        transport = if ballistic
            _ionizing_es_ballistic_products(Val(length(first(species).x)), T)
        else
            nothing
        end
        return _IonizingESPartialRecombination(
            rate,
            deepcopy(rng),
            deepcopy(rng),
            transport,
            _IonizingESPartialRecombinationEvent{T}[],
            _IonizingESBirthWeight{T}[],
            seeds,
            map(copy, seeds),
            empty,
            empty,
        )
    end
    weight = _require_finite_positive_real("recombination marker weight", weight, T)
    return _IonizingESRecombination(
        rate,
        weight,
        deepcopy(rng),
        deepcopy(rng),
        _IonizingESRecombinationEvent{T}[],
        _ionizing_es_common_ids(species),
        empty,
        empty,
    )
end

_ionizing_es_recombination_config(rec::_IonizingESRecombination) =
    (rate = rec.rate, weight = rec.weight)
function _ionizing_es_recombination_config(rec::_IonizingESPartialRecombination)
    config = (rate = rec.rate, policy = :unequal_weight)
    rec.transport === nothing && return config
    return (; config..., neutral_transport = :ballistic)
end

_ionizing_es_recombination_transport(rec::_IonizingESPartialRecombination) = rec.transport
_ionizing_es_recombination_transport(::_IonizingESRecombination) = nothing

_ionizing_es_product_momentum(ve, vi, me, mi) = map((e, i) -> me * e + mi * i, ve, vi)

function _ionizing_es_recombination_rng(rec, ionization, trial, elastic)
    _validate_collisional_rng_pair(rec.rng, rec.candidate_rng, "ionizing ES recombination")
    for rng in (rec.rng, rec.candidate_rng)
        rng !== ionization &&
            rng !== trial &&
            (elastic === nothing || (rng !== elastic.rng && rng !== elastic.candidate_rng)) ||
            throw(ArgumentError("recombination RNG storage must be independent"))
    end
    return nothing
end

# For a batch of represented parents, accumulate three weighted scalar
# moments M_ab = Σ w (v_a ⋅ v_b), with a,b in {electron, ion}. Expanding
# |m_e v_e + m_i v_i|² moves every mass and the rational division outside
# the event loop. Even when momenta cancel, only the final exact rationals
# combine the moments. Replay and the live step use the same calculation.
function _ionizing_es_binary_removal(st, events, rec, ::Type{T}) where {T<:_IEEEFloat}
    ee, ei, ii = _ExactTripleSum(), _ExactTripleSum(), _ExactTripleSum()
    electrons = ntuple(_ -> _ExactProductSum(), 3)
    ions = ntuple(_ -> _ExactProductSum(), 3)
    neutral = _ExactProductSum()
    for event in events
        w = rec isa _IonizingESPartialRecombination ? event.debit : rec.weight
        _add_product!(neutral, w, one(T))
        for c = 1:3
            e, i = event.electron_velocity[c], event.ion_velocity[c]
            _add_product!(electrons[c], w, e)
            _add_product!(ions[c], w, i)
            _add_product!(ee, w, e, e)
            _add_product!(ei, w, e, i)
            _add_product!(ii, w, i, i)
        end
    end
    Q = _exact_rational
    me, mi = Q(st.factors[1][2]), Q(st.factors[2][2])
    e2, cross, i2 = Q(ee), Q(ei), Q(ii)
    return (
        neutral = Q(neutral),
        energy = (me * e2 + mi * i2) / 2,
        neutral_energy = (me^2 * e2 + 2 * me * mi * cross + mi^2 * i2) / (2 * (me + mi)),
        momentum = _ionizing_es_product_momentum(map(Q, electrons), map(Q, ions), me, mi),
    )
end

function _ionizing_es_removal_moments(
    st,
    events,
    rec::Union{_IonizingESRecombination{T},_IonizingESPartialRecombination{T}},
) where {T}
    # Small batches can use the per-event rational calculation directly.
    # Malformed records still take the checked path.
    if T <: _IEEEFloat && length(events) >= 16 && eltype(events) === eltype(rec.events)
        return _ionizing_es_binary_removal(st, events, rec, T)
    end
    Q = _exact_rational
    me, mi = Q(st.factors[1][2]), Q(st.factors[2][2])
    energy = neutral_energy = neutral = zero(_IonizingESQ)
    momentum = ntuple(_ -> zero(_IonizingESQ), 3)
    for event in events
        ve, vi = map(Q, event.electron_velocity), map(Q, event.ion_velocity)
        particle_momentum = _ionizing_es_product_momentum(ve, vi, me, mi)
        kinetic = (me * sum(abs2, ve) + mi * sum(abs2, vi)) / 2
        product_kinetic = sum(abs2, particle_momentum) / (2 * (me + mi))
        if rec isa _IonizingESPartialRecombination
            debit = get(event, :debit, nothing)
            debit isa AbstractFloat ||
                throw(ArgumentError("partial recombination requires its represented debit"))
            weight = Q(debit)
            momentum = map((p, q) -> p + weight * q, momentum, particle_momentum)
            energy += weight * kinetic
            neutral_energy += weight * product_kinetic
            neutral += weight
        else
            momentum = map(+, momentum, particle_momentum)
            energy += kinetic
            neutral_energy += product_kinetic
        end
    end
    if rec isa _IonizingESRecombination
        weight = Q(rec.weight)
        return (
            neutral = length(events) * weight,
            energy = energy * weight,
            neutral_energy = neutral_energy * weight,
            momentum = map(p -> p * weight, momentum),
        )
    end
    return (; neutral, energy, neutral_energy, momentum)
end

function _ionizing_es_removal_exchange(st, rec, events, field_work)
    moments = _ionizing_es_removal_moments(st, events, rec)
    binding = _exact_rational(st.E_iz) * moments.neutral
    return (
        events = length(events),
        neutral = moments.neutral,
        removed_kinetic = moments.energy,
        neutral_energy = moments.neutral_energy,
        neutral_momentum = moments.momentum,
        binding_release = binding,
        radiation = binding + moments.energy - moments.neutral_energy,
        field_work,
    )
end

function _ionizing_es_add_removal(a, b)
    return (
        events = Base.checked_add(a.events, b.events),
        neutral = a.neutral + b.neutral,
        removed_kinetic = a.removed_kinetic + b.removed_kinetic,
        neutral_energy = a.neutral_energy + b.neutral_energy,
        neutral_momentum = map(+, a.neutral_momentum, b.neutral_momentum),
        binding_release = a.binding_release + b.binding_release,
        radiation = a.radiation + b.radiation,
        field_work = a.field_work + b.field_work,
    )
end

function _ionizing_es_recombination_products(st)
    if st.product_stock !== nothing
        transport = _ionizing_es_recombination_transport(st.recombination)
        transport isa _IonizingESBallisticProducts ||
            throw(ArgumentError("neutral product reuse lost its ballistic trajectories"))
        snapshot = _ionizing_es_ballistic_snapshot(st, transport)
        stock = _ionizing_es_product_inventory(st, snapshot.particles)
        return (; stock..., transport = snapshot)
    end
    total = st.recombination.total
    mass = sum(k -> _exact_rational(k[2]), st.factors) * total.neutral
    bulk = iszero(mass) ? zero(mass) : sum(abs2, total.neutral_momentum) / (2mass)
    stock = (
        weight = total.neutral,
        mass,
        momentum = total.neutral_momentum,
        energy = total.neutral_energy,
        thermal_energy = total.neutral_energy - bulk,
    )
    transport = _ionizing_es_recombination_transport(st.recombination)
    transport === nothing && return stock
    return (; stock..., transport = _ionizing_es_ballistic_snapshot(st, transport))
end

# Contiguous birth IDs and ordinary seed populations fit a dense bitmap.
# Sparse user-assigned IDs must never size an allocation by their value.
function _ionizing_es_id_table(next, extent)
    if 1 <= next <= typemax(Int) && Int128(next) - 1 <= 32 * Int128(extent)
        return falses(Int(next) - 1)
    end
    return Set{UInt64}()
end

# The caller checks 0 < id < next before converting to a host index.
@inline function _ionizing_es_new_id!(seen::BitVector, id)
    i = Int(id)
    seen[i] && return false
    seen[i] = true
    return true
end
@inline function _ionizing_es_new_id!(seen::Set{UInt64}, id)
    id in seen && return false
    push!(seen, id)
    return true
end

function _ionizing_es_removed_history(
    st,
    e,
    i,
    counts,
    first,
    next,
    births,
    birth_debit,
    removed;
    full = false,
)
    rec = st.recombination
    length_removed = length(removed)
    all(>=(0), counts) &&
        next == _ionization_pairs_after(first, births) &&
        length(e.id) - counts[1] == length(i.id) - counts[2] == births - length_removed &&
        birth_debit == _exact_rational(rec.weight) * births &&
        all(ps -> all(==(rec.weight), ps.weight), (e, i)) || throw(
        ArgumentError(
            "recombination particle counts, marker weight or birth high-water mark differ",
        ),
    )

    # At construction the seed namespace is checked once. Every accepted
    # compaction and growth preserves survivor order and appends fresh IDs.
    # Comparing the live rows with that result also catches retired seeds
    # without walking an ever-growing removal history on every step.
    if !full
        for (s, ps) in enumerate((e, i))
            ps.id == rec.inventory[s] ||
                throw(ArgumentError("common-weight recombination live IDs changed"))
        end
        for group in (st.species, _espic_collection(st.inner).staged),
            ps in group,
            ids in rec.inventory

            _mightalias_particle_storage(ids, ps, _particle_backing_mightalias) &&
                throw(ArgumentError("recombination ID history must have independent storage"))
        end
    end

    # A file must establish the exact partition of surviving and retired IDs.
    extent = max(length(e.id), length(i.id), full ? length_removed : 0)
    seen = _ionizing_es_id_table(next, extent)
    seeds = [0, 0]
    high = zero(UInt64)
    function record_id(id, population, highest_seed)
        0 < id < next && _ionizing_es_new_id!(seen, id) || throw(
            ArgumentError(
                "recombination IDs must be globally unique and precede the high-water mark",
            ),
        )
        if id < first
            seeds[population] += 1
            return max(highest_seed, id)
        elseif (population == 1) == isodd(id - first)
            throw(ArgumentError("recombination birth ID belongs to the other population"))
        end
        return highest_seed
    end
    for (population, ps) in enumerate((e, i))
        # Deletion keeps the order of the survivors. Seeds may be unsorted,
        # but each new row was appended with an ID above every earlier one.
        previous = zero(UInt64)
        for id in ps.id
            high = record_id(id, population, high)
            previous < first ||
                id > previous ||
                throw(ArgumentError("recombination survivors violate birth order"))
            previous = id
        end
    end
    full || return nothing
    for event in removed
        high = record_id(event.ids[1], 1, high)
        high = record_id(event.ids[2], 2, high)
        all(isfinite, event.electron_velocity) && all(isfinite, event.ion_velocity) || throw(
            ArgumentError("recombination history contains an unrepresentable incoming velocity"),
        )
    end
    Tuple(seeds) == counts && high + one(UInt64) == first ||
        throw(ArgumentError("recombination seed IDs differ from their boundary counts"))
    return nothing
end

function _ionizing_es_recombination_depth(g, rate, h)
    Q = _exact_rational
    return Q(h) * Q(rate) * length(g.cbuf) / prod(Q, g.L)
end

_ionizing_es_recombination_probability(::Type{T}, depth) where {T} = -expm1(-_from_exact(T, depth))

function _ionizing_es_recombination_candidate!(
    st::IonizingElectrostaticPIC{D,T},
    rec::_IonizingESRecombination{T},
    work,
    h,
    ::Int,
    ::Nothing,
) where {D,T}
    e, i = work.staged
    rng = rec.candidate_rng
    copy!(rng, rec.rng)
    events = _IonizingESRecombinationEvent{T}[]
    (isempty(e.id) || isempty(i.id)) && return events, _zero_es_recombination()

    g = st.inner.g
    strides = _particle_cell_strides(g)
    occupied = Dict{Int,Vector{Int}}()
    for j in eachindex(i.id)
        cell = _particle_linear_cell(i, g, j, strides)
        bin = get!(() -> Int[], occupied, cell)
        push!(bin, j)
    end
    depth = _ionizing_es_recombination_depth(g, rec.rate, h) * _exact_rational(rec.weight)
    probabilities = Dict{Int,T}()
    electron_mask, ion_mask = falses(length(e.id)), falses(length(i.id))
    for p in eachindex(e.id)
        cell = _particle_linear_cell(e, g, p, strides)
        bin = get(occupied, cell, nothing)
        (bin === nothing || isempty(bin)) && continue
        count = length(bin)
        probability = get!(probabilities, count) do
            _ionizing_es_recombination_probability(T, depth * count)
        end
        !iszero(probability) && rand(rng, T) < probability || continue
        selected = count == 1 ? 1 : rand(rng, 1:count)
        j = bin[selected]
        bin[selected] = last(bin)
        pop!(bin)
        electron_mask[p], ion_mask[j] = true, true
        push!(
            events,
            (
                ids = (e.id[p], i.id[j]),
                electron_velocity = ntuple(c -> e.v[c][p], 3),
                ion_velocity = ntuple(c -> i.v[c][j], 3),
            ),
        )
    end
    return _ionizing_es_finish_recombination!(st, rec, work, events, electron_mask, ion_mask)
end

function _ionizing_es_finish_recombination!(st, rec, work, events, electron_mask, ion_mask)
    isempty(events) && return events, _zero_es_recombination()
    g = st.inner.g
    old_energy = _ionizing_es_field_energy(work.E, g)
    for (ps, mask) in zip(work.staged, (electron_mask, ion_mask))
        for component in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            deleteat!(component, mask)
        end
    end
    _espic_collection_fields!(st.inner, work.staged)
    field_work = _ionizing_es_field_energy(work.E, g) - old_energy
    return events, _ionizing_es_removal_exchange(st, rec, events, field_work)
end

function _ionizing_es_partial_weights(weights::NTuple{2,T}) where {T}
    all(w -> isfinite(w) && w > 0, weights) ||
        throw(ArgumentError("partial recombination needs finite positive incoming weights"))
    debit = min(weights...)
    Q = _exact_rational
    after = map(weights) do w
        residual = Q(w) - Q(debit)
        stored = _from_exact(T, residual)
        isfinite(stored) && Q(stored) == residual || throw(
            ArgumentError("partial recombination residual weight must be exactly representable"),
        )
        return stored
    end
    return debit, after
end

function _ionizing_es_partial_partner(rng, bin, ions, weight, bounded_total, pair_weights)
    length(bin) == 1 && return 1
    # A fixed 64-bit uniform quantile on the exact cumulative hazard.
    number = rand(rng, UInt64)
    quantile = Float64(number)
    place = _outward(quantile, quantile) * _enclose(0x1p-64) * bounded_total
    selected = _bounded_partition(pair_weights, eachindex(bin), place)
    iszero(selected) || return selected
    ticket = BigInt(number) * _ionizing_es_pair_sum(weight, ions, bin) / (BigInt(1) << 64)
    for (k, j) in enumerate(bin)
        ticket -= _exact_rational(max(weight, ions.weight[j]))
        ticket < 0 && return k
    end
    error("partial recombination partner quantile left its hazard interval")
end

_ionizing_es_pair_sum(weight, ions, bin) =
    sum(j -> _exact_rational(max(weight, ions.weight[j])), bin)

function _ionizing_es_recombination_candidate!(
    st::IonizingElectrostaticPIC{D,T},
    rec::_IonizingESPartialRecombination{T},
    work,
    h,
    step::Int,
    transport,
) where {D,T}
    e, i = work.staged
    rng = rec.candidate_rng
    copy!(rng, rec.rng)
    events = _IonizingESPartialRecombinationEvent{T}[]
    (isempty(e.id) || isempty(i.id)) && return events, _zero_es_recombination()

    g = st.inner.g
    strides = _particle_cell_strides(g)
    occupied = Dict{Int,Vector{Int}}()
    ion_weights = Dict{Int,_Enclosure}()
    for j in eachindex(i.id)
        cell = _particle_linear_cell(i, g, j, strides)
        push!(get!(() -> Int[], occupied, cell), j)
        ion_weights[cell] = get(ion_weights, cell, _NO_HAZARD) + _enclose(i.weight[j])
    end
    depth = _ionizing_es_recombination_depth(g, rec.rate, h)
    bounded_depth, pair_weights = _enclose(depth), _Enclosure[]
    electron_mask, ion_mask = falses(length(e.id)), falses(length(i.id))
    for p in eachindex(e.id)
        cell = _particle_linear_cell(e, g, p, strides)
        bin = get(occupied, cell, nothing)
        (bin === nothing || isempty(bin)) && continue
        weight = e.weight[p]
        # Multiplying this pair hazard by its minimum-weight debit gives
        # the physical first-order mass-action product of the two weights.
        # The sum lies between that of the electron alone and that with all ions of the cell.
        alone = _enclose(weight) * _enclose(Float64(length(bin)))
        choice = _ionization_open(T)
        if _surely_draws(T, bounded_depth * alone)
            limit = bounded_depth * (alone + ion_weights[cell])
            choice = _compare_ionization_draw(rand(rng, T), _Enclosure(0.0, limit.upper))
            choice.certain && continue
        end
        resize!(pair_weights, length(bin))
        bounded_total = _NO_HAZARD
        for (k, j) in enumerate(bin)
            pair_weights[k] = _enclose(max(weight, i.weight[j]))
            bounded_total += pair_weights[k]
        end
        if choice.drawn
            choice = _compare_ionization_draw(choice.draw, bounded_depth * bounded_total)
        end
        if choice.certain
            choice.reacts || continue
        else
            total = _ionizing_es_pair_sum(weight, i, bin)
            probability = _ionizing_es_recombination_probability(T, depth * total)
            !iszero(probability) && _ionization_draw(choice, rng) < probability || continue
        end
        selected = _ionizing_es_partial_partner(rng, bin, i, weight, bounded_total, pair_weights)
        j = bin[selected]
        bin[selected] = last(bin)
        pop!(bin)
        before = (weight, i.weight[j])
        debit, after = _ionizing_es_partial_weights(before)
        ids = (e.id[p], i.id[j])
        push!(
            events,
            (;
                step,
                ids,
                before,
                debit,
                after,
                electron_velocity = ntuple(c -> e.v[c][p], 3),
                ion_velocity = ntuple(c -> i.v[c][j], 3),
            ),
        )
        _ionizing_es_record_product!(transport, ids, e, i, p, j, cell)
        e.weight[p], i.weight[j] = after
        electron_mask[p], ion_mask[j] = map(iszero, after)
    end
    return _ionizing_es_finish_recombination!(st, rec, work, events, electron_mask, ion_mask)
end

function _ionizing_es_validate_partial_inventory(st, rec::_IonizingESPartialRecombination)
    length(rec.births) == st.total.events &&
        st.nextid == _ionization_pairs_after(st.initial_nextid, st.total.events) &&
        0 <= rec.last.events <= rec.total.events == length(rec.events) ||
        throw(ArgumentError("partial recombination receipts or birth namespace differ"))
    transport = rec.transport
    if transport !== nothing
        length(transport.origins) == length(rec.events) && (
            st.step == 0 ? isempty(transport.intervals) && iszero(transport.elapsed) :
            !isempty(transport.intervals) && transport.elapsed > 0
        ) || throw(ArgumentError("ballistic product phase differs from recombination history"))
    end
    for (ps, inventory) in zip(st.species, rec.inventory)
        length(ps.id) == length(inventory) ||
            throw(ArgumentError("partial recombination live count changed"))
        for k in eachindex(ps.id)
            row = inventory[k]
            ps.id[k] == row.first && isequal(ps.weight[k], row.second) ||
                throw(ArgumentError("partial recombination live IDs or weights changed"))
        end
    end
    return nothing
end

# Compaction deletes rows but preserves their relative order. Retain the
# electron's original position in the append-only sequence, even if its
# weight changes. An ion has no electron slot.
function _ionizing_es_partial_row!(live, order, s, id, weight)
    push!(order[s], id)
    live[id] = (; electron_slot = s == 1 ? length(order[1]) : 0, weight)
    return nothing
end

function _ionizing_es_partial_batch!(live, order, primaries, first_id, births, start)
    # Each birth needs a distinct surviving electron of the same weight.
    # Reserve the whole batch before admitting its electrons as primaries.
    k = start
    mixed = false
    while k <= length(births) && births[k].step == births[start].step
        weight = births[k].weight
        mixed |= weight != births[start].weight
        count = get(primaries, weight, 0)
        count > 0 || throw(
            ArgumentError("partial recombination birth lacks an available primary of its weight"),
        )
        primaries[weight] = count - 1
        k += 1
    end
    # Counts suffice for one weight. For a mixed batch the order of the
    # available primaries also matters, including earlier residuals.
    if mixed
        next = start
        for id in order[1]
            row = get(live, id, nothing)
            row === nothing && continue
            row.weight == births[next].weight || continue
            next += 1
            next == k && break
        end
        next == k ||
            throw(ArgumentError("partial recombination birth weights lack ordered primaries"))
    end
    for j = start:(k-1)
        weight = births[j].weight
        primaries[weight] += 2 # The primary survives and the secondary joins it.
        id = first_id + 2UInt64(j - 1)
        for s = 1:2
            _ionizing_es_partial_row!(live, order, s, id, weight)
            id += one(UInt64)
        end
    end
    return k
end

function _ionizing_es_partial_history(
    phase,
    e,
    i,
    seeds::_IonizingESWeightInventory{T},
    births,
    events,
) where {T}
    first_id = phase.initial_nextid
    map(length, seeds) == phase.initial_counts &&
        first_id == _ionizing_es_first_id(map(first, seeds[1]), map(first, seeds[2])) &&
        length(births) == phase.total.events &&
        phase.nextid == _ionization_pairs_after(first_id, phase.total.events) ||
        throw(ArgumentError("partial recombination seed and birth namespace differs"))
    Q = _exact_rational
    order = (UInt64[], UInt64[])
    live = Dict{UInt64,@NamedTuple{electron_slot::Int, weight::T}}()
    primaries = Dict{T,Int}()
    seed_charge = T <: _IEEEFloat ? _ExactProductSum() : zero(_IonizingESQ)
    for (s, population) in enumerate(seeds), (id, weight) in population
        isfinite(weight) && weight > 0 ||
            throw(ArgumentError("partial recombination seed weights must be finite and positive"))
        _ionizing_es_partial_row!(live, order, s, id, weight)
        if s == 1 && !isempty(births)
            primaries[weight] = get(primaries, weight, 0) + 1
        end
        if seed_charge isa _ExactProductSum
            _add_product!(seed_charge, weight, s == 1 ? -one(T) : one(T))
        else
            seed_charge += s == 1 ? -Q(weight) : Q(weight)
        end
    end
    iszero(seed_charge isa _ExactProductSum ? Q(seed_charge) : seed_charge) ||
        throw(ArgumentError("partial recombination seed charge is not exactly neutral"))

    birth_step = last_count = 0
    birth_weight = last_weight = zero(_IonizingESQ)
    for birth in births
        max(1, birth_step) <= birth.step <= phase.step &&
            isfinite(birth.weight) &&
            birth.weight > 0 ||
            throw(ArgumentError("partial recombination birth order or represented weight differs"))
        birth_step = birth.step
        weight = Q(birth.weight)
        birth_weight += weight
        if birth_step == phase.step
            last_count += 1
            last_weight += weight
        end
    end
    birth_weight == phase.total.neutral &&
        last_count == phase.last.events &&
        last_weight == phase.last.neutral || throw(
        ArgumentError("partial recombination birth weights disagree with ionization receipts"),
    )

    next_birth = 1
    reaction_step = 0
    previous_slot = 0
    used = Set{UInt64}()
    for event in events
        max(1, reaction_step) <= event.step <= phase.step &&
            all(isfinite, event.electron_velocity) &&
            all(isfinite, event.ion_velocity) || throw(
            ArgumentError("partial recombination reaction order or incoming velocity differs"),
        )
        if event.step != reaction_step
            reaction_step = event.step
            previous_slot = 0
            empty!(used)
            while next_birth <= length(births) && births[next_birth].step < reaction_step
                next_birth = _ionizing_es_partial_batch!(
                    live,
                    order,
                    primaries,
                    first_id,
                    births,
                    next_birth,
                )
            end
        end
        debit, after = _ionizing_es_partial_weights(event.before)
        isequal(debit, event.debit) && isequal(after, event.after) || throw(
            ArgumentError("partial recombination debit disagrees with the represented residual"),
        )
        for s = 1:2
            id = event.ids[s]
            row = get(live, id, nothing)
            row !== nothing &&
                (row.electron_slot > 0) == (s == 1) &&
                isequal(row.weight, event.before[s]) &&
                !(id in used) ||
                throw(ArgumentError("partial recombination reaction needs two live available IDs"))
            if s == 1
                row.electron_slot > previous_slot ||
                    throw(ArgumentError("partial recombination events violate electron order"))
                previous_slot = row.electron_slot
            end
            push!(used, id)
            if iszero(after[s])
                delete!(live, id)
            else
                live[id] = (; row.electron_slot, weight = after[s])
            end
        end
        if next_birth <= length(births)
            primaries[event.before[1]] -= 1
            remaining = after[1]
            if !iszero(remaining)
                primaries[remaining] = get(primaries, remaining, 0) + 1
            end
        end
    end
    while next_birth <= length(births)
        next_birth =
            _ionizing_es_partial_batch!(live, order, primaries, first_id, births, next_birth)
    end
    for (s, ps) in enumerate((e, i))
        k = 0
        for id in order[s]
            row = get(live, id, nothing)
            row === nothing && continue
            k += 1
            k <= length(ps.id) && ps.id[k] == id && isequal(ps.weight[k], row.weight) || throw(
                ArgumentError("partial recombination replay differs from saved live inventory"),
            )
        end
        k == length(ps.id) ||
            throw(ArgumentError("partial recombination replay has a different live count"))
    end
    return nothing
end
