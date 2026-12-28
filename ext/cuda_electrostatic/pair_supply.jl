const _CESPairPhase = @NamedTuple{
    initial_counts::NTuple{2,Int},
    initial_max_id::UInt64,
    born::Int,
    last_born::Int,
    last_opening::Float64,
}
const _CESPairPrefix = Tuple{_CHF,_CHI,_CHT}
const _CES_PAIR_KEYS = (:rate, :capacity, :weight, :seed, :velocity, :birth_limit, :tag)

_ces_pair_supply(configuration) = get(configuration, :pair_supply, nothing)

function _ces_pair_configuration(settings, species, counts)
    settings === nothing && return nothing
    settings isa NamedTuple &&
        all(k -> k in _CES_PAIR_KEYS, keys(settings)) &&
        all(k -> haskey(settings, k), (:rate, :capacity, :weight)) ||
        throw(ArgumentError("CUDA electrostatic pair supply requires rate, capacity and weight"))
    length(species) == 2 && species[1].q < 0 && species[2].q == -species[1].q || throw(
        ArgumentError(
            "CUDA electrostatic pair supply requires equal opposite charges in negative/positive order",
        ),
    )
    settings.rate isa Real && settings.weight isa Real ||
        throw(ArgumentError("CUDA electrostatic pair rate and weight must be real"))
    rate = _ces_signed(settings.rate, "pair supply rate")
    rate >= 0 || throw(ArgumentError("CUDA electrostatic pair supply rate must be nonnegative"))
    weight = _ch_positive("pair supply weight", _ces_signed(settings.weight, "pair supply weight"))
    capacity = _CH._paired_empic_integer(settings.capacity, "CUDA electrostatic pair capacity", Int)
    limit = _CH._paired_empic_integer(
        get(settings, :birth_limit, capacity),
        "CUDA electrostatic pair birth limit",
        Int,
    )
    seed =
        _CH._paired_empic_integer(get(settings, :seed, 0), "CUDA electrostatic pair seed", UInt64)
    tag = _CH._paired_empic_integer(get(settings, :tag, 0), "CUDA electrostatic pair tag", UInt32)
    velocity = get(settings, :velocity, (0, 0, 0))
    velocity isa NTuple{3,Real} ||
        throw(ArgumentError("CUDA electrostatic pair supply needs three velocity components"))
    drift = map(v -> _ces_signed(v, "pair supply velocity"), velocity)
    _ces_pair_capacity(capacity, Tuple(counts))
    return (;
        rate,
        capacity,
        weight,
        seed,
        velocity = drift,
        birth_limit = limit,
        tag = tag,
        namespace = :shared_contiguous,
        clock = :represented_verlet_boundary,
        deposition = :omit_exactly_coincident_source_pairs,
    )
end

function _ces_pair_capacity(capacity, counts::NTuple{2,Int})
    all(n -> 0 <= n <= _CH_INDEX_LIMIT - capacity, counts) && sum(counts) <= _CH_INDEX_LIMIT ||
        throw(
            ArgumentError(
                "CUDA electrostatic pair prefix or final inventory exceeds the device index range",
            ),
        )
    return nothing
end

@inline _ces_pair_id(initial_max_id, pair, species) =
    initial_max_id + 2 * UInt64(pair - 1) + UInt64(species)

function _ces_pair_check_namespace(initial_max_id::UInt64, capacity)
    # Store the high-water mark so the final legal ID can be typemax(UInt64).
    BigInt(initial_max_id) + 2 * BigInt(capacity) <= typemax(UInt64) ||
        throw(ArgumentError("CUDA electrostatic pair reservoir exceeds its UInt64 ID namespace"))
    return nothing
end

function _ces_pair_due(cfg, time)
    Q = _CH._exact_rational
    return Int(min(cfg.capacity, floor(BigInt, Q(cfg.rate) * Q(time))))
end

function _ces_pair_phase(cfg, source, time, step, dt, counts)
    if cfg === nothing
        source === nothing ||
            throw(ArgumentError("CUDA electrostatic checkpoint has an unexpected pair source"))
        return nothing
    end
    source isa _CESPairPhase ||
        throw(ArgumentError("CUDA electrostatic pair phase has an invalid layout"))
    _ces_pair_capacity(cfg.capacity, source.initial_counts)
    _ces_pair_check_namespace(source.initial_max_id, cfg.capacity)
    source.born == _ces_pair_due(cfg, time) &&
        all(s -> counts[s] == source.initial_counts[s] + source.born, 1:2) ||
        throw(ArgumentError("CUDA electrostatic pair source counts differ from the accepted clock"))
    opened = source.last_opening
    if iszero(step)
        isequal(opened, 0.0) && iszero(source.last_born) ||
            throw(ArgumentError("CUDA electrostatic initial pair phase contains births"))
        return nothing
    end
    isequal(opened, Float64(_CH._fixed_step_replayed_time(dt, step - 1))) &&
        opened < time &&
        isequal(typeof(dt)(opened) + dt, time) &&
        source.last_born == source.born - _ces_pair_due(cfg, opened) <= cfg.birth_limit || throw(
        ArgumentError("CUDA electrostatic last pair batch differs from its accepted boundary"),
    )
    return nothing
end

function _ces_pair_sorted_ids!(status, ids, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            id = ids[p]
            if iszero(id) || (p > 1 && id <= ids[p-1])
                _ch_flag!(status, 4, p, 0)
            end
        end
    end
    return nothing
end

function _ces_pair_prefix(species, counts)
    return ntuple(2) do s
        ps = species[s]
        n = counts[s]
        weight, ids, tag = similar(ps.weight, n), _CHI(undef, n), _CHT(undef, n)
        if n > 0
            copyto!(weight, 1, ps.weight, 1, n)
            copyto!(ids, 1, ps.id, 1, n)
            copyto!(tag, 1, ps.tag, 1, n)
        end
        (weight, ids, tag)
    end
end

function _ces_pair_seed(st, species, counts)
    cfg = _ces_growth_config(st.configuration)
    cfg === nothing && return nothing, nothing
    originals = Tuple(counts)
    _ces_pair_capacity(cfg.capacity, originals)
    n = sum(originals)
    maximum_id = zero(UInt64)
    if n > 0
        sorted = _CHI(undef, n)
        start = 1
        for (ps, count) in zip(species, counts)
            count > 0 && copyto!(sorted, start, ps.id, 1, count)
            start += count
        end
        sort!(sorted)
        _ch_launch!(st, "pair supply original ID namespace", _ces_pair_sorted_ids!, n, sorted)
        maximum_id = maximum(sorted)
    end
    _ces_pair_check_namespace(maximum_id, cfg.capacity)
    phase = (
        initial_counts = originals,
        initial_max_id = maximum_id,
        born = 0,
        last_born = 0,
        last_opening = 0.0,
    )
    prefix = _ces_pair_prefix(species, originals)
    return phase, prefix
end

function _ces_pair_inventory!(
    status,
    x,
    v,
    weights,
    L,
    ids,
    tags,
    prefix,
    initial_max_id,
    weight,
    tag,
    species,
    before,
    schedule,
    count,
)
    _ch_particle_values!(status, x, v, weights, L, count)
    return _ces_pair_metadata!(
        status,
        weights,
        ids,
        tags,
        prefix,
        initial_max_id,
        weight,
        tag,
        species,
        before,
        schedule,
        count,
    )
end

function _ces_pair_metadata!(
    status,
    weights,
    ids,
    tags,
    prefix,
    initial_max_id,
    weight,
    tag,
    species,
    before,
    schedule,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds if p <= before
            isequal(weights[p], prefix[1][p]) &&
                ids[p] == prefix[2][p] &&
                tags[p] == prefix[3][p] || _ch_flag!(status, 4, p, 0)
        else
            slot = schedule === nothing ? p - before : schedule[p-before][2]
            isequal(weights[p], weight) &&
                ids[p] == _ces_pair_id(initial_max_id, slot, species) &&
                tags[p] == tag || _ch_flag!(status, 4, p, 1)
        end
    end
    return nothing
end

function _ces_pair_inventory(
    st,
    species,
    phase,
    prefix,
    schedule = st.photo_stock === nothing ? nothing : st.photo_stock.lifetimes,
)
    cfg = _ces_growth_config(st.configuration)
    for (s, ps) in enumerate(species)
        _ch_launch!(
            st,
            "pair supply immutable inventory",
            _ces_pair_inventory!,
            length(ps.weight),
            ps.x[1],
            ps.v,
            ps.weight,
            only(st.g.L),
            ps.id,
            ps.tag,
            prefix[s],
            phase.initial_max_id,
            cfg.weight,
            cfg.tag,
            s,
            phase.initial_counts[s],
            schedule,
        )
    end
    return nothing
end

function _ces_pair_proposal(st, time)
    source = st.pair_supply
    source === nothing && return nothing
    cfg = _ces_pair_supply(st.configuration)
    born = _ces_pair_due(cfg, time)
    count = born - source.born
    0 <= count <= cfg.birth_limit ||
        throw(ArgumentError("CUDA electrostatic pair batch exceeds its per-step birth limit"))
    return merge(source, (born = born, last_born = count, last_opening = Float64(st.time)))
end

@inline function _ces_pair_position(first_id, key, L, axis = UInt32(1))
    words =
        _CH._philox4x32_10((first_id % UInt32, (first_id >> 32) % UInt32, axis, 0x50414952), key)
    unit = _CH._counter_unit((UInt64(words[1]) << 32) | UInt64(words[2]), Float64)
    raw = CUDA.mul_rn(unit, L)
    valid = _ch_supported(raw) && !_CH._deposition_product_lost(unit, L, raw)
    return (raw == L ? 0.0 : raw), valid
end

@inline function _ces_pair_birth_row!(leaves, i, x, v, weight, id, tag, ::Val{false})
    @inbounds begin
        leaves[1][i] = x
        leaves[2][i], leaves[3][i], leaves[4][i] = v
        leaves[5][i], leaves[6][i], leaves[7][i] = weight, id, tag
    end
    return true
end

@inline function _ces_pair_birth_row!(leaves, i, x, v, weight, id, tag, ::Val{true})
    @inbounds return (
        isequal(leaves[1][i], x) &&
        isequal(leaves[2][i], v[1]) &&
        isequal(leaves[3][i], v[2]) &&
        isequal(leaves[4][i], v[3]) &&
        isequal(leaves[5][i], weight) &&
        leaves[6][i] == id &&
        leaves[7][i] == tag
    )
end

function _ces_pair_births!(
    status,
    negative,
    positive,
    openings,
    initial_max_id,
    first_pair,
    key,
    weight,
    velocity,
    tag,
    L,
    dx,
    n,
    shape,
    ::Val{replay},
    count,
) where {replay}
    p = _ch_index()
    if p <= count
        pair = first_pair + p - 1
        id = _ces_pair_id(initial_max_id, pair, 1)
        position, represented = _ces_pair_position(id, key, L)
        _, valid = _ces_stencil(shape, position, L, dx, n)
        if !(represented && 0 <= position < L && valid)
            _ch_flag!(status, 4, p, 2)
            return nothing
        end
        left = _ces_pair_birth_row!(
            negative,
            openings[1] + p,
            position,
            velocity,
            weight,
            id,
            tag,
            Val(replay),
        )
        right = _ces_pair_birth_row!(
            positive,
            openings[2] + p,
            position,
            velocity,
            weight,
            id + one(UInt64),
            tag,
            Val(replay),
        )
        left && right || _ch_flag!(status, 4, p, 3)
    end
    return nothing
end

function _ces_pair_apply!(st, binding, phase, openings, mode::Val)
    iszero(phase.last_born) && return nothing
    cfg = _ces_pair_supply(st.configuration)
    key = (cfg.seed % UInt32, (cfg.seed >> 32) % UInt32)
    _ch_launch!(
        st,
        "pair supply endpoint birth",
        _ces_pair_births!,
        phase.last_born,
        binding[1],
        binding[2],
        openings,
        phase.initial_max_id,
        phase.born - phase.last_born + 1,
        key,
        cfg.weight,
        cfg.velocity,
        cfg.tag,
        only(st.g.L),
        only(st.g.dx),
        only(st.g.n),
        st.shape,
        mode,
    )
    return nothing
end

function _ces_grown_leaves(ps, w, added)
    current = (w.x, w.vx, ps.v[2], ps.v[3], ps.weight, ps.id, ps.tag)
    n = length(ps.weight)
    return map(current) do field
        out = similar(field, n + added)
        n > 0 && copyto!(out, 1, field, 1, n)
        out
    end
end

function _ces_pair_grow!(st, species, phase)
    added = phase.last_born
    counts = [count + added for count in st.counts]
    binding = [_ces_grown_leaves(ps, w, added) for (ps, w) in zip(species, st.motion)]
    motion = _ces_allocate_motion(st.configuration, counts)
    arrays = Any[_ces_owned(st)...]
    for (leaves, w) in zip(binding, motion)
        append!(arrays, leaves)
        append!(arrays, _ces_arrays(w))
    end
    _ch_independent(arrays)
    if st.photo_stock === nothing
        _ces_pair_apply!(st, binding, phase, Tuple(st.counts), Val(false))
    else
        _ces_photo_apply!(st, binding, phase, Tuple(st.counts), st.photo_stock, Val(false))
    end
    return binding, motion, counts
end

function _ces_pair_transfer(cfg, species, count)
    Q = _CH._exact_rational
    weight = Q(cfg.weight) * count
    mass = weight * sum(ps -> Q(ps.m), species)
    v = map(Q, cfg.velocity)
    return (
        weight_per_species = weight,
        kinetic_energy = mass * sum(abs2, v) / 2,
        momentum = map(u -> mass * u, v),
    )
end
