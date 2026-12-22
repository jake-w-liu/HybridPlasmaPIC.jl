const _MESPairPhase = @NamedTuple{
    initial_counts::NTuple{2,Int},
    initial_max_id::UInt64,
    born::Int,
    last_born::Int,
    last_opening::Float32,
}
const _MESPairPrefix = Tuple{_MESF,_MESI,_MEST}
const _MES_PAIR_KEYS = (:rate, :capacity, :weight, :seed, :velocity, :birth_limit, :tag)

_mes_pair_config(cfg) = get(cfg, :pair_supply, nothing)

function _mes_pair_configuration(settings, species, counts)
    settings === nothing && return nothing
    settings isa NamedTuple &&
        all(k -> k in _MES_PAIR_KEYS, keys(settings)) &&
        all(k -> haskey(settings, k), (:rate, :capacity, :weight)) ||
        throw(ArgumentError("Metal electrostatic pair supply requires rate, capacity and weight"))
    length(species) == 2 && species[1].q < 0.0f0 && species[2].q == -species[1].q || throw(
        ArgumentError(
            "Metal electrostatic pair supply requires equal opposite charges in negative/positive order",
        ),
    )
    settings.rate isa Real && settings.weight isa Real ||
        throw(ArgumentError("Metal electrostatic pair rate and weight must be real"))
    rate = _mes_scalar(settings.rate, "pair supply rate")
    weight = _mes_scalar(settings.weight, "pair supply weight")
    settings.rate >= 0 && weight > 0.0f0 || throw(
        ArgumentError("Metal electrostatic pair rate must be nonnegative and weight positive"),
    )
    capacity = _MES._paired_empic_integer(settings.capacity, "Metal pair capacity", Int)
    seed = _MES._paired_empic_integer(get(settings, :seed, 0), "Metal pair seed", UInt64)
    tag = _MES._paired_empic_integer(get(settings, :tag, 0), "Metal pair tag", UInt32)
    limit = _MES._paired_empic_integer(
        get(settings, :birth_limit, capacity),
        "Metal pair birth limit",
        Int,
    )
    velocity = get(settings, :velocity, (0, 0, 0))
    velocity isa NTuple{3,Real} ||
        throw(ArgumentError("Metal electrostatic pair supply requires three velocity components"))
    drift = map(v -> _mes_scalar(v, "pair supply velocity"), velocity)
    _mes_pair_capacity(capacity, Tuple(counts))
    return (;
        rate,
        weight,
        capacity,
        seed,
        tag,
        velocity = drift,
        birth_limit = limit,
        namespace = :shared_contiguous,
        clock = :represented_verlet_boundary,
        deposition = :omit_coincident_charge_and_identical_path_impulse,
    )
end

function _mes_pair_capacity(capacity, counts::NTuple{2,Int})
    all(n -> 0 <= n <= _MES_PARTICLE_LIMIT - capacity, counts) &&
        sum(counts) <= _MES_PARTICLE_LIMIT || throw(
        ArgumentError("Metal electrostatic pair prefix or grown inventory exceeds its index range"),
    )
    return nothing
end

@inline _mes_pair_id(origin, pair, species) = origin + (UInt64(pair - 1) << 1) + UInt64(species)

function _mes_pair_namespace(origin::UInt64, capacity)
    BigInt(origin) + 2 * BigInt(capacity) <= typemax(UInt64) ||
        throw(ArgumentError("Metal electrostatic pair supply exceeds the UInt64 ID namespace"))
    return nothing
end

function _mes_pair_due(cfg, time)
    Q = _MES._exact_rational
    return Int(min(cfg.capacity, floor(BigInt, Q(cfg.rate) * Q(time))))
end

function _mes_pair_phase(cfg, source, time, step, dt, counts)
    if cfg === nothing
        source === nothing ||
            throw(ArgumentError("Metal electrostatic received an unexpected pair phase"))
        return nothing
    end
    source isa _MESPairPhase ||
        throw(ArgumentError("Metal electrostatic pair source phase differs"))
    _mes_pair_capacity(cfg.capacity, source.initial_counts)
    _mes_pair_namespace(source.initial_max_id, cfg.capacity)
    source.born == _mes_pair_due(cfg, time) &&
        all(s -> counts[s] == source.initial_counts[s] + source.born, 1:2) ||
        throw(ArgumentError("Metal electrostatic pair counts differ from the accepted clock"))
    opened = source.last_opening
    if iszero(step)
        isequal(opened, 0.0f0) && iszero(source.last_born) ||
            throw(ArgumentError("Metal electrostatic initial pair phase contains births"))
    else
        isequal(opened, _MES._fixed_step_replayed_time(dt, step - 1)) &&
            opened < time &&
            isequal(opened + dt, time) &&
            source.last_born == source.born - _mes_pair_due(cfg, opened) <= cfg.birth_limit ||
            throw(ArgumentError("Metal electrostatic latest pair batch differs from its interval"))
    end
    return nothing
end

function _mes_pair_sorted_ids!(flag, count, ids, highest)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            id = ids[p]
            if iszero(id) || (p > 1 && ids[p-1] >= id)
                _mes_mark!(flag)
            elseif p == count
                highest[1] = id % UInt32
                highest[2] = (id >> 32) % UInt32
            end
        end
    end
    return nothing
end

function _mes_pair_prefix(species, counts)
    return ntuple(2) do s
        ps = species[s]
        n = counts[s]
        weight, ids, tag = _mes_float(n), _MESI(undef, n), _MEST(undef, n)
        if n > 0
            copyto!(weight, 1, ps.weight, 1, n)
            copyto!(ids, 1, ps.id, 1, n)
            copyto!(tag, 1, ps.tag, 1, n)
        end
        (weight, ids, tag)
    end
end

function _mes_pair_seed(st, species, counts)
    cfg = _mes_growth_config(st.configuration)
    cfg === nothing && return nothing, nothing
    prefix_counts = Tuple(counts)
    _mes_pair_capacity(cfg.capacity, prefix_counts)
    n = sum(counts)
    origin = zero(UInt64)
    if n > 0
        ids = _MESI(undef, n)
        start = 1
        for (ps, count) in zip(species, counts)
            count > 0 && copyto!(ids, start, ps.id, 1, count)
            start += count
        end
        sorted = if n == 1
            ids
        else
            out = _MESI(undef, n)
            Metal.synchronize()
            _mes_coulomb_sort!(out, ids, _mes_coulomb_sort_backend())
            Metal.synchronize()
            out
        end
        highest = _MESFlag(undef, 2)
        _mes_launch!(st, _mes_pair_sorted_ids!, n, sorted, highest)
        _mes_ready!(st, "pair supply shared ID namespace")
        lo, hi = Array(highest)
        origin = (UInt64(hi) << 32) | UInt64(lo)
    end
    _mes_pair_namespace(origin, cfg.capacity)
    phase = (
        initial_counts = prefix_counts,
        initial_max_id = origin,
        born = 0,
        last_born = 0,
        last_opening = 0.0f0,
    )
    return phase, _mes_pair_prefix(species, prefix_counts)
end

function _mes_pair_inventory!(
    flag,
    count,
    weights,
    ids,
    tags,
    prefix,
    origin,
    weight,
    tag,
    species,
    base,
    lifetimes,
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds if p <= base
            same =
                isequal(weights[p], prefix[1][p]) &&
                ids[p] == prefix[2][p] &&
                tags[p] == prefix[3][p]
            same || _mes_mark!(flag)
        else
            rank = p - base
            slot = lifetimes === nothing ? rank : _mes_photo_slot(lifetimes[rank])
            same =
                isequal(weights[p], weight) &&
                ids[p] == _mes_pair_id(origin, slot, species) &&
                tags[p] == tag
            same || _mes_mark!(flag)
        end
    end
    return nothing
end

function _mes_pair_inventory(st, species)
    source, prefix = st.pair_supply, st.pair_prefix
    cfg = _mes_growth_config(st.configuration)
    stock = st.photo_stock
    lifetimes = stock === nothing ? nothing : stock.lifetimes
    for (s, ps) in enumerate(species)
        _mes_launch!(
            st,
            _mes_pair_inventory!,
            length(ps.id),
            ps.weight,
            ps.id,
            ps.tag,
            prefix[s],
            source.initial_max_id,
            cfg.weight,
            cfg.tag,
            s,
            source.initial_counts[s],
            lifetimes,
        )
    end
    return nothing
end

function _mes_pair_proposal(st, time)
    phase = st.pair_supply
    phase === nothing && return nothing
    st.photo_stock === nothing || return _mes_photo_proposal(st, time)
    cfg = _mes_pair_config(st.configuration)
    born = _mes_pair_due(cfg, time)
    batch = born - phase.born
    0 <= batch <= cfg.birth_limit ||
        throw(ArgumentError("Metal electrostatic pair batch exceeds its per-step birth limit"))
    return merge(phase, (born = born, last_born = batch, last_opening = st.time))
end

@inline function _mes_pair_position(id, key, L)
    words = _MES._philox4x32_10((id % UInt32, (id >> 32) % UInt32, 0x00000001, 0x50414952), key)
    # The high 24 bits of the first word give exactly the Float32 [0,1)
    # grid. The device path contains no Float64 values or division.
    draw = words[1] >> 8
    raw = Float32(draw) * 5.960464477539063f-8 * L
    # Asks the integer whether the product may be zero, for the reason given at `_mes_bath_weighted`.
    resolved = _mes_supported(raw) && (!_mes_zero(raw) || iszero(draw))
    return (raw == L ? 0.0f0 : raw), resolved
end

@inline function _mes_pair_birth_row!(leaves, previous, i, x, v, weight, id, tag, ::Val{false})
    @inbounds begin
        leaves[1][i] = x
        leaves[2][i], leaves[3][i], leaves[4][i] = v
        leaves[5][i], leaves[6][i], leaves[7][i] = weight, id, tag
        previous[i] = v[1]
    end
    return true
end

@inline function _mes_pair_birth_row!(leaves, previous, i, x, v, weight, id, tag, ::Val{true})
    @inbounds return (
        isequal(leaves[1][i], x) &&
        isequal(leaves[2][i], v[1]) &&
        isequal(leaves[3][i], v[2]) &&
        isequal(leaves[4][i], v[3]) &&
        isequal(leaves[5][i], weight) &&
        leaves[6][i] == id &&
        leaves[7][i] == tag &&
        isequal(previous[i], v[1])
    )
end

@inline _mes_pair_located(::_MES.CIC, x, dx, n) = last(_mes_location(x, dx, n))
@inline _mes_pair_located(::_MES.TSC, x, dx, n) = last(_mes_tsc_location(x, dx, n))

function _mes_pair_births!(
    flag,
    count,
    left,
    right,
    previous,
    opening,
    origin,
    first,
    key,
    weight,
    v,
    tag,
    L,
    dx,
    n,
    shape,
    mode,
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        id = _mes_pair_id(origin, first + p - 1, 1)
        x, resolved = _mes_pair_position(id, key, L)
        if !(resolved && 0.0f0 <= x < L && _mes_pair_located(shape, x, dx, n))
            _mes_mark!(flag)
            return nothing
        end
        one_ok =
            _mes_pair_birth_row!(left, previous[1], opening[1] + p, x, v, weight, id, tag, mode)
        two_ok = _mes_pair_birth_row!(
            right,
            previous[2],
            opening[2] + p,
            x,
            v,
            weight,
            id + one(UInt64),
            tag,
            mode,
        )
        one_ok && two_ok || _mes_mark!(flag)
    end
    return nothing
end

function _mes_pair_apply!(st, binding, previous, phase, opening, mode)
    iszero(phase.last_born) && return nothing
    cfg, policy = st.configuration, _mes_pair_config(st.configuration)
    key = (policy.seed % UInt32, (policy.seed >> 32) % UInt32)
    _mes_launch!(
        st,
        _mes_pair_births!,
        phase.last_born,
        binding[1],
        binding[2],
        Tuple(previous),
        opening,
        phase.initial_max_id,
        phase.born - phase.last_born + 1,
        key,
        policy.weight,
        policy.velocity,
        policy.tag,
        only(cfg.L),
        only(cfg.dx),
        only(cfg.n),
        st.shape,
        mode,
    )
    return nothing
end

function _mes_apply_growth!(st, binding, previous, phase, opening, stock, mode)
    if stock === nothing
        return _mes_pair_apply!(st, binding, previous, phase, opening, mode)
    end
    return _mes_photo_apply!(st, binding, previous, phase, opening, stock, mode)
end

function _mes_grow_pairs!(st, species, source)
    nnew = source.last_born
    counts = [k + nnew for k in st.counts]
    binding = _MESBinding[]
    previous_vx = _MESF[]
    for (s, ps) in enumerate(species)
        w, n = st.motion[s], st.counts[s]
        current = (w.x, w.vx, ps.v[2], ps.v[3], ps.weight, ps.id, ps.tag)
        replacement = map(current) do leaf
            out = similar(leaf, counts[s])
            n > 0 && copyto!(out, 1, leaf, 1, n)
            out
        end
        before = _mes_float(counts[s])
        n > 0 && copyto!(before, 1, ps.v[1], 1, n)
        push!(binding, replacement)
        push!(previous_vx, before)
    end
    motion = map(_mes_motion, counts)
    arrays = Any[_mes_owned(st)..., previous_vx...]
    for (leaves, work) in zip(binding, motion)
        append!(arrays, leaves)
        append!(arrays, _mes_arrays(work))
    end
    _mes_independent(arrays)
    _mes_apply_growth!(
        st,
        binding,
        previous_vx,
        source,
        Tuple(st.counts),
        st.photo_stock,
        Val(false),
    )
    _mes_ready!(st, "paired closing birth")
    return binding, previous_vx, motion, counts
end

function _mes_pair_transfer(cfg, species, count)
    Q = _MES._exact_rational
    weight = Q(cfg.weight) * count
    mass = weight * sum(ps -> Q(ps.m), species)
    v = map(Q, cfg.velocity)
    return (
        weight_per_species = weight,
        kinetic_energy = mass * sum(abs2, v) / 2,
        momentum = map(u -> mass * u, v),
    )
end

function _mes_pair_charge!(
    flag,
    count,
    rho,
    x,
    weight,
    other,
    prefix,
    other_prefix,
    q,
    dx,
    n,
    shape,
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            position = x[p]
            if p <= prefix || position != other[other_prefix+(p-prefix)]
                _mes_charge_shape!(shape, flag, rho, position, weight[p], q, dx, n)
            end
        end
    end
    return nothing
end

function _mes_pair_drift!(
    flag,
    count,
    left,
    right,
    old_left,
    old_right,
    opening,
    impulse,
    Ex,
    weight,
    negative_charge,
    kicks,
    dt,
    L,
    dx,
    n,
    shape,
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        i, j = opening[1] + p, opening[2] + p
        @inbounds begin
            xleft, xright = old_left[1][i], old_right[1][j]
            xnew_left, half_left, displacement_left, winding_left, valid_left =
                _mes_drift_row(old_left[2][i], Ex, xleft, kicks[1], dt, L, dx, n, shape)
            xnew_right, half_right, displacement_right, winding_right, valid_right =
                _mes_drift_row(old_right[2][j], Ex, xright, kicks[2], dt, L, dx, n, shape)
            if !(valid_left && valid_right)
                _mes_mark!(flag)
                return nothing
            end
            left[1][i], left[2][i] = xnew_left, half_left
            right[1][j], right[2][j] = xnew_right, half_right
        end
        if xleft == xright &&
           xnew_left == xnew_right &&
           displacement_left == displacement_right &&
           winding_left == winding_right
            return nothing
        end
        amplitude, valid = _mes_mul(negative_charge, weight)
        if !valid
            _mes_mark!(flag)
            return nothing
        end
        _mes_current_path!(
            shape,
            flag,
            impulse,
            xleft,
            xnew_left,
            winding_left,
            displacement_left,
            amplitude,
            dx,
            n,
        )
        _mes_current_path!(
            shape,
            flag,
            impulse,
            xright,
            xnew_right,
            winding_right,
            displacement_right,
            -amplitude,
            dx,
            n,
        )
    end
    return nothing
end

function _mes_pair_paths!(st, species, impulse, h)
    source = st.pair_supply
    cfg = st.configuration
    policy = _mes_growth_config(cfg)
    _mes_launch!(
        st,
        _mes_pair_drift!,
        source.born,
        _mes_arrays(st.motion[1]),
        _mes_arrays(st.motion[2]),
        (only(species[1].x), species[1].v[1]),
        (only(species[2].x), species[2].v[1]),
        source.initial_counts,
        impulse,
        st.fields.Ex,
        policy.weight,
        species[1].q,
        cfg.half_kick,
        h,
        only(cfg.L),
        only(cfg.dx),
        only(cfg.n),
        st.shape,
    )
    return nothing
end
