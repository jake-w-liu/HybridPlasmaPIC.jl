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
    last::_IonizingESRecombinationExchange
    total::_IonizingESRecombinationExchange
end

function _ionizing_es_recombination_setup(::Type{T}, config, ionization_rng, elastic) where {T}
    config === nothing && return nothing
    config isa NamedTuple &&
        keys(config) == (:rate, :weight, :rng) &&
        config.rate isa Real &&
        config.weight isa Real &&
        config.rng isa Random.Xoshiro ||
        throw(ArgumentError("recombination requires (rate, weight, rng) with a Xoshiro stream"))
    rate = _require_finite_positive_real("recombination rate", config.rate, T)
    weight = _require_finite_positive_real("recombination marker weight", config.weight, T)
    rng = config.rng
    _validate_collisional_rng(rng)
    !isequal(rng, ionization_rng) && (elastic === nothing || !isequal(rng, elastic.rng)) ||
        throw(ArgumentError("recombination requires a distinct RNG starting state"))
    empty = _zero_es_recombination()
    return _IonizingESRecombination(
        rate,
        weight,
        deepcopy(rng),
        deepcopy(rng),
        _IonizingESRecombinationEvent{T}[],
        empty,
        empty,
    )
end

_ionizing_es_recombination_config(rec) = (rate = rec.rate, weight = rec.weight)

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

function _ionizing_es_removal_exchange(st, events, field_work)
    Q = _exact_rational
    weight = Q(st.recombination.weight)
    me, mi = Q(st.factors[1][2]), Q(st.factors[2][2])
    energy = neutral_energy = zero(_IonizingESQ)
    momentum = ntuple(_ -> zero(_IonizingESQ), 3)
    for event in events
        ve, vi = map(Q, event.electron_velocity), map(Q, event.ion_velocity)
        particle_momentum = map((e, i) -> me * e + mi * i, ve, vi)
        momentum = map(+, momentum, particle_momentum)
        energy += (me * sum(abs2, ve) + mi * sum(abs2, vi)) / 2
        neutral_energy += sum(abs2, particle_momentum) / (2 * (me + mi))
    end
    neutral = length(events) * weight
    binding = Q(st.E_iz) * neutral
    removed_kinetic = energy * weight
    neutral_energy *= weight
    return (
        events = length(events),
        neutral,
        removed_kinetic,
        neutral_energy,
        neutral_momentum = map(p -> p * weight, momentum),
        binding_release = binding,
        radiation = binding + removed_kinetic - neutral_energy,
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
    total = st.recombination.total
    mass = sum(k -> _exact_rational(k[2]), st.factors) * total.neutral
    bulk = iszero(mass) ? zero(mass) : sum(abs2, total.neutral_momentum) / (2mass)
    return (
        weight = total.neutral,
        mass,
        momentum = total.neutral_momentum,
        energy = total.neutral_energy,
        thermal_energy = total.neutral_energy - bulk,
    )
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
        next == _ionizing_es_pairs_after(first, births) &&
        length(e.id) - counts[1] == length(i.id) - counts[2] == births - length_removed &&
        birth_debit == _exact_rational(rec.weight) * births &&
        all(ps -> all(==(rec.weight), ps.weight), (e, i)) || throw(
        ArgumentError(
            "recombination particle counts, marker weight or birth high-water mark differ",
        ),
    )

    # Check the live ID space on every entry. The durable handoff additionally
    # checks its exact partition with IDs whose markers have been removed.
    seen = Set{UInt64}()
    seeds = [0, 0]
    high = zero(UInt64)
    function record_id(id, population, highest_seed)
        0 < id < next && !(id in seen) || throw(
            ArgumentError(
                "recombination IDs must be globally unique and precede the high-water mark",
            ),
        )
        push!(seen, id)
        if id < first
            seeds[population] += 1
            return max(highest_seed, id)
        elseif (population == 1) == isodd(id - first)
            throw(ArgumentError("recombination birth ID belongs to the other population"))
        end
        return highest_seed
    end
    for (population, ps) in enumerate((e, i)), id in ps.id
        high = record_id(id, population, high)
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

function _ionizing_es_recombination_candidate!(
    st::IonizingElectrostaticPIC{D,T},
    work,
    h,
) where {D,T}
    rec = st.recombination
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
    Q = _exact_rational
    depth = Q(h) * Q(rec.rate) * Q(rec.weight) * length(g.cbuf) / prod(Q, g.L)
    probabilities = Dict{Int,T}()
    electron_mask, ion_mask = falses(length(e.id)), falses(length(i.id))
    for p in eachindex(e.id)
        cell = _particle_linear_cell(e, g, p, strides)
        bin = get(occupied, cell, nothing)
        (bin === nothing || isempty(bin)) && continue
        count = length(bin)
        probability = get!(probabilities, count) do
            -expm1(-_from_exact(T, depth * count))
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
    isempty(events) && return events, _zero_es_recombination()

    old_energy = _ionizing_es_field_energy(work.E, g)
    for (ps, mask) in ((e, electron_mask), (i, ion_mask))
        for component in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            deleteat!(component, mask)
        end
    end
    _espic_collection_fields!(st.inner, work.staged)
    field_work = _ionizing_es_field_energy(work.E, g) - old_energy
    return events, _ionizing_es_removal_exchange(st, events, field_work)
end
