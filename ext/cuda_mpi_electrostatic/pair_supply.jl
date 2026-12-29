const _DCPPairPhase{T} = @NamedTuple{
    initial_counts::NTuple{2,Int64},
    initial_max_id::UInt64,
    born::Int,
    last_born::Int,
    last_opening::T,
}

function _dcp_pair_configuration(settings, species)
    cfg = _ces_pair_configuration(settings, species, (0, 0))
    cfg === nothing && return nothing
    cfg.capacity <= _DCP_LIMIT ||
        throw(ArgumentError("MPI/CUDA pair reservoir exceeds the ordinal packet range"))
    T = typeof(first(species).q)
    weight = _cex_scalar(T, settings.weight, "pair supply weight")
    velocity =
        map(x -> _cex_scalar(T, x, "pair supply drift"), get(settings, :velocity, cfg.velocity))
    return merge(cfg, (; weight, velocity, routing = :distributed_philox_ordinal_owner))
end

function _dcp_pair_phase(cfg, phase, time, step, dt)
    if cfg === nothing
        phase === nothing || throw(ArgumentError("MPI/CUDA slab has an unexpected pair phase"))
        return nothing
    end
    phase isa _DCPPairPhase{typeof(dt)} &&
        all(n -> 0 <= n <= typemax(Int64) - cfg.capacity, phase.initial_counts) ||
        throw(ArgumentError("MPI/CUDA pair supply phase or global count differs"))
    _ces_pair_check_namespace(phase.initial_max_id, cfg.capacity)
    photo = haskey(cfg, :optical_policy)
    0 <= phase.born <= cfg.capacity && 0 <= phase.last_born <= min(phase.born, cfg.birth_limit) ||
        throw(ArgumentError("MPI/CUDA pair supply exceeds the admitted source inventory"))
    photo ||
        phase.born == _ces_pair_due(cfg, time) ||
        throw(ArgumentError("MPI/CUDA pair supply differs from the accepted rate clock"))
    opened = phase.last_opening
    if iszero(step)
        isequal(opened, zero(dt)) && iszero(phase.born) && iszero(phase.last_born) ||
            throw(ArgumentError("MPI/CUDA initial pair phase contains births"))
    else
        isequal(opened, _CH._fixed_step_replayed_time(dt, step - 1)) &&
            opened < time &&
            isequal(opened + dt, time) &&
            (photo || phase.last_born == phase.born - _ces_pair_due(cfg, opened)) ||
            throw(ArgumentError("MPI/CUDA latest pair batch differs from its accepted interval"))
    end
    return nothing
end

function _dcp_pair_seed(comm, cfg, species)
    cfg === nothing && return nothing
    counts, max_id = _dcp_stage(comm, "pair supply original inventory") do
        (
            Int64[length(ps.weight) for ps in species],
            maximum(ps -> maximum(ps.id; init = zero(UInt64)), species),
        )
    end
    _dcp_bath_require_ids(comm, (ps.id for ps in species); source = "pair supply")
    totals = _DCPMPI.Allreduce(counts, +, comm)
    highest = _DCPMPI.Allreduce(max_id, max, comm)
    return _dcp_stage(comm, "pair supply shared namespace") do
        _ces_pair_check_namespace(highest, cfg.capacity)
        (
            initial_counts = (totals[1], totals[2]),
            initial_max_id = highest,
            born = 0,
            last_born = 0,
            last_opening = zero(cfg.weight),
        )
    end
end

function _dcp_pair_proposal(st, time)
    current = st.pair_supply
    current === nothing && return nothing
    cfg = _ces_pair_supply(st.configuration)
    born = _ces_pair_due(cfg, time)
    count = born - current.born
    0 <= count <= cfg.birth_limit ||
        throw(ArgumentError("MPI/CUDA pair batch exceeds its per-step birth limit"))
    return merge(current, (born = born, last_born = count, last_opening = st.time))
end

@inline function _dcp_pair_slot(id, origin, born, species)
    id <= origin && return 0
    gap = id - origin
    slot = ((gap - one(UInt64)) >>> 1) + one(UInt64)
    slot <= UInt64(born) && isodd(gap) == (species == 1) || return -1
    return Int(slot)
end

function _dcp_pair_sealed!(
    status,
    ids,
    accepted,
    weight,
    tag,
    origin,
    born,
    expected_weight,
    expected_tag,
    species,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            id = ids[p]
            slot = _dcp_pair_slot(id, origin, born, species)
            id == accepted[p] &&
                !iszero(id) &&
                slot >= 0 &&
                (iszero(slot) || (isequal(weight[p], expected_weight) && tag[p] == expected_tag)) ||
                _ch_flag!(status, 4, p, 0)
        end
    end
    return nothing
end

_dcp_pair_slot_limit(cfg, phase) =
    _ces_photo_config(cfg) === nothing ? phase.born : _ces_photo_config(cfg).capacity

function _dcp_pair_seal(st, rows, species, phase)
    cfg = st.configuration
    policy = _ces_growth_config(cfg)
    for (i, (ps, witness)) in enumerate(zip(species, rows))
        _ch_launch!(
            st,
            "accepted pair supply IDs",
            _dcp_pair_sealed!,
            length(ps.id),
            ps.id,
            witness.accepted_id,
            ps.weight,
            ps.tag,
            phase.initial_max_id,
            _dcp_pair_slot_limit(cfg, phase),
            policy.weight,
            policy.tag,
            i,
        )
    end
    return nothing
end

# Compact only issued source slots. The migration scans can be reused once
# packets, settled populations and winding receipts have been prepared.
function _dcp_pair_marks!(status, mask, ids, origin, born, species, count)
    p = _ch_index()
    if p <= count
        @inbounds slot = _dcp_pair_slot(ids[p], origin, born, species)
        slot >= 0 || _ch_flag!(status, 4, p, 0)
        @inbounds mask[p] = Int32(slot > 0)
    end
    return nothing
end

function _dcp_pair_keys!(status, keys, ids, mask, scan, origin, born, species, count)
    p = _ch_index()
    if p <= count
        @inbounds if mask[p] != 0
            slot = _dcp_pair_slot(ids[p], origin, born, species)
            keys[scan[p]] = (UInt64(slot) << 32) | UInt64(p)
        end
    end
    return nothing
end

function _dcp_pair_local_keys(st, ps, workspace, source, species)
    count = length(ps.id)
    iszero(count) && return _CHI(undef, 0)
    mask, scan = workspace.masks[1], workspace.scan[1]
    limit = _dcp_pair_slot_limit(st.configuration, source)
    _ch_launch!(
        st,
        "local source charge keys",
        _dcp_pair_marks!,
        count,
        mask,
        ps.id,
        source.initial_max_id,
        limit,
        species,
    )
    accumulate!(+, scan, mask)
    slots = Int(_dcp_scalar(scan, count, st))
    iszero(slots) && return _CHI(undef, 0)
    keys = _CHI(undef, slots)
    _ch_launch!(
        st,
        "packed source charge keys",
        _dcp_pair_keys!,
        count,
        keys,
        ps.id,
        mask,
        scan,
        source.initial_max_id,
        limit,
        species,
    )
    sort!(keys)
    return keys
end

@inline function _dcp_pair_find(keys, slot)
    code = UInt64(slot) << 32
    lo, hi = 1, length(keys) + 1
    while lo < hi
        mid = (lo + hi) >>> 1
        if @inbounds(keys[mid]) < code
            lo = mid + 1
        else
            hi = mid
        end
    end
    if lo <= length(keys)
        @inbounds key = keys[lo]
        (key >>> 32) == UInt64(slot) && return Int(key % UInt32)
    end
    return 0
end

function _dcp_pair_charge!(
    status,
    rho,
    x,
    weight,
    ids,
    other_x,
    keys,
    origin,
    born,
    species,
    q,
    L,
    dx,
    n,
    lower,
    upper,
    shape,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            position = x[p]
            slot = _dcp_pair_slot(ids[p], origin, born, species)
            if slot > 0
                matched = _dcp_pair_find(keys, slot)
                matched > 0 && position == other_x[matched] && return nothing
            end
            _dcp_charge_marker!(
                status,
                rho,
                position,
                weight[p],
                p,
                q,
                L,
                dx,
                n,
                lower,
                upper,
                shape,
            )
        end
    end
    return nothing
end

_dcp_pair_key(seed) = (seed % UInt32, (seed >> 32) % UInt32)

function _dcp_pair_targets!(
    status,
    targets,
    slots,
    uppers,
    origin,
    first,
    rank,
    ranks,
    records,
    key,
    L,
    dx,
    n,
    shape,
    mode,
    count,
)
    p = _ch_index()
    if p <= count
        slot = _dcp_source_slots(mode, p, first, rank, ranks, records)
        position, represented = _dcp_source_position(mode, origin, slot, key, L)
        cell, _, valid = _dcp_cell(position, L, dx, n)
        if !(represented && valid && _dcp_shape_position(shape, position, L, dx, n))
            _ch_flag!(status, 4, p, 0)
            return nothing
        end
        @inbounds begin
            targets[p] = Int32(_dcp_layout_rank(uppers, cell))
            mode isa Val{true} && (slots[p] = slot)
        end
    end
    return nothing
end

function _dcp_pair_ordinal_send(st, targets, slots, first)
    counts = zeros(Cint, st.size)
    for rank in targets
        0 <= rank < st.size || throw(ArgumentError("MPI/CUDA pair route has an invalid owner"))
        counts[Int(rank)+1] += one(Cint)
    end
    offsets, n = _CH._mpi_byte_displacements(counts)
    words = Vector{Int64}(undef, n)
    cursors = Int.(offsets) .+ 1
    for (p, rank) in enumerate(targets)
        i = Int(rank) + 1
        words[cursors[i]] = slots === nothing ? first + st.rank + (p - 1) * st.size : slots[p]
        cursors[i] += 1
    end
    return counts, offsets, words
end

function _dcp_pair_ordinals(st, phase, settled, optical_prefixes)
    cfg = st.configuration
    policy = _ces_growth_config(cfg)
    photo = optical_prefixes !== nothing
    count = phase.last_born
    first = photo ? optical_prefixes[1] + 1 : phase.born - count + 1
    length_here =
        photo ? optical_prefixes[2] - optical_prefixes[1] :
        _dcp_photo_local_count(count, st.rank, st.size)
    mode = Val(photo)
    targets, slots = _dcp_gpu(st, "resident birth owner classification") do
        device_targets = _DCPMask(undef, length_here)
        device_slots = photo ? _CHStatus(undef, length_here) : nothing
        records = photo ? st.photo_stock.lifetimes : nothing
        _ch_launch!(
            st,
            "pair owner classification",
            _dcp_pair_targets!,
            length_here,
            device_targets,
            device_slots,
            st.owners,
            phase.initial_max_id,
            first,
            st.rank,
            st.size,
            records,
            _dcp_pair_key(policy.seed),
            only(cfg.L),
            only(cfg.dx),
            only(cfg.n),
            _dcp_shape(cfg),
            mode,
        )
        Array(device_targets), photo ? Array(device_slots) : nothing
    end
    counts, offsets, send = _dcp_stage(st, "pair ordinal send preparation") do
        _dcp_pair_ordinal_send(st, targets, slots, first)
    end
    received = _DCPMPI.Alltoall(_DCPMPI.UBuffer(counts, 1), st.comm)
    recv_offsets, receive = _dcp_stage(st, "pair ordinal arrival capacity") do
        displacements, n = _CH._mpi_byte_displacements(received)
        0 <= n <= count && all(ps -> length(ps.weight) <= _DCP_LIMIT - n, settled.particles) ||
            throw(ArgumentError("MPI/CUDA pair arrivals exceed resident row capacity"))
        displacements, Vector{Int64}(undef, n)
    end
    _DCPMPI.Alltoallv!(
        _DCPMPI.VBuffer(send, counts, offsets),
        _DCPMPI.VBuffer(receive, received, recv_offsets),
        st.comm,
    )
    _DCPMPI.Allreduce(length(receive), +, st.comm) == count ||
        throw(ArgumentError("MPI/CUDA pair ordinal routing lost a birth"))
    return _dcp_stage(st, "owned pair ordinal interval") do
        lo, hi = photo ? (1, policy.capacity) : (first, phase.born)
        all(i -> lo <= i <= hi, receive) && allunique(receive) ||
            throw(ArgumentError("MPI/CUDA pair ordinal arrival is duplicated or out of range"))
        receive
    end
end

function _dcp_pair_births!(
    status,
    left,
    right,
    openings,
    ordinals,
    origin,
    key,
    weight,
    velocity,
    tag,
    lower,
    upper,
    L,
    dx,
    n,
    shape,
    mode,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds slot = ordinals[p]
        id = _ces_pair_id(origin, slot, 1)
        position, represented = _dcp_source_position(mode, origin, slot, key, L)
        left_v, right_v, sampled = _dcp_source_velocities(mode, slot, key, velocity)
        cell, _, valid = _dcp_cell(position, L, dx, n)
        if !(
            represented &&
            sampled &&
            valid &&
            lower <= cell <= upper &&
            _dcp_shape_position(shape, position, L, dx, n)
        )
            _ch_flag!(status, 4, p, 1)
            return nothing
        end
        _ces_pair_birth_row!(left, openings[1] + p, position, left_v, weight, id, tag, Val(false))
        _ces_pair_birth_row!(
            right,
            openings[2] + p,
            position,
            right_v,
            weight,
            id + one(UInt64),
            tag,
            Val(false),
        )
    end
    return nothing
end

function _dcp_grow_pair_supply(st, settled, phase, optical_prefixes)
    phase === nothing && return settled.particles, settled.workspace
    iszero(phase.last_born) && return settled.particles, settled.workspace
    ordinals = _dcp_pair_ordinals(st, phase, settled, optical_prefixes)
    cfg, slab = st.configuration, st.slab
    policy = _ces_growth_config(cfg)
    photo = optical_prefixes !== nothing
    velocity = photo ? policy.speeds : policy.velocity
    return _dcp_gpu(st, "pair births and grown resident replacements") do
        isempty(ordinals) && return settled.particles, settled.workspace
        added = length(ordinals)
        counts = Tuple(length(ps.weight) for ps in settled.particles)
        T = typeof(cfg.dt)
        particles = _CXParticle{1,T}[]
        for (ps, n) in zip(settled.particles, counts)
            dest = _dcp_particles(n + added, ps.q, ps.m)
            if n > 0
                for (out, input) in zip(_cx_binding(dest), _cx_binding(ps))
                    copyto!(out, 1, input, 1, n)
                end
            end
            push!(particles, dest)
        end
        _ch_launch!(
            st,
            "resident paired endpoint injection",
            _dcp_pair_births!,
            added,
            _cx_binding(particles[1]),
            _cx_binding(particles[2]),
            counts,
            _ch_device_vector(ordinals),
            phase.initial_max_id,
            _dcp_pair_key(policy.seed),
            policy.weight,
            velocity,
            policy.tag,
            slab.lower,
            slab.upper,
            only(cfg.L),
            only(cfg.dx),
            only(cfg.n),
            _dcp_shape(cfg),
            Val(photo),
        )
        workspace = [_dcp_motion(length(ps.weight), _dcp_is_arbitrary(cfg), T) for ps in particles]
        _dcp_validate_particles(st, particles)
        particles, workspace
    end
end

function _dcp_pair_host_counts(species, policy, phase)
    originals = zeros(Int64, 2)
    born = zeros(Int64, 2)
    highest = zero(UInt64)
    limit = haskey(policy, :optical_policy) ? policy.capacity : phase.born
    for (s, ps) in enumerate(species)
        for (i, id) in enumerate(ps.id)
            slot = _dcp_pair_slot(id, phase.initial_max_id, limit, s)
            !iszero(id) && slot >= 0 ||
                throw(ArgumentError("MPI/CUDA saved particle is outside the pair ID namespace"))
            if iszero(slot)
                originals[s] += 1
                highest = max(highest, id)
            else
                isequal(ps.weight[i], policy.weight) && ps.tag[i] == policy.tag ||
                    throw(ArgumentError("MPI/CUDA restored pair metadata differs"))
                born[s] += 1
            end
        end
    end
    return vcat(originals, born), highest
end

function _dcp_pair_checkpoint_global(st, species, phase; admitted_ids)
    policy = _ces_growth_config(st.configuration)
    counts, highest = _dcp_stage(st, "checkpoint pair inventory") do
        _dcp_pair_host_counts(species, policy, phase)
    end
    # Rebalance has already checked the accepted device ID witnesses and
    # transported each complete row once. Disk records receive a fresh check.
    admitted_ids ||
        _dcp_bath_require_ids(st.comm, (ps.id for ps in species); source = "pair supply")
    totals = _DCPMPI.Allreduce(counts, +, st.comm)
    maximum_id = _DCPMPI.Allreduce(highest, max, st.comm)
    Tuple(totals) == (phase.initial_counts..., phase.born, phase.born) &&
        maximum_id == phase.initial_max_id ||
        throw(ArgumentError("MPI/CUDA checkpoint global pair namespace or counts differ"))
    return nothing
end

function _dcp_pair_birth_replay!(
    status,
    leaves,
    origin,
    born,
    first,
    species,
    key,
    L,
    weight,
    velocity,
    tag,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds id = leaves[6][p]
        slot = _dcp_pair_slot(id, origin, born, species)
        if slot >= first
            position, represented = _dcp_source_position(Val(false), origin, slot, key, L)
            represented &&
                _ces_pair_birth_row!(leaves, p, position, velocity, weight, id, tag, Val(true)) ||
                _ch_flag!(status, 4, p, 2)
        end
    end
    return nothing
end

function _dcp_pair_replay(st, particles, phase)
    iszero(phase.last_born) && return nothing
    cfg = st.configuration
    policy = _ces_pair_supply(cfg)
    first = phase.born - phase.last_born + 1
    for (s, ps) in enumerate(particles)
        _ch_launch!(
            st,
            "latest committed pair device replay",
            _dcp_pair_birth_replay!,
            length(ps.weight),
            _cx_binding(ps),
            phase.initial_max_id,
            phase.born,
            first,
            s,
            _dcp_pair_key(policy.seed),
            only(cfg.L),
            policy.weight,
            policy.velocity,
            policy.tag,
        )
    end
    return nothing
end
