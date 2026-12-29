function _dcp_photo_configuration(settings, species)
    cfg = _ces_photo_configuration(settings, species, (0, 0))
    cfg === nothing && return nothing
    cfg.capacity <= _DCP_LIMIT ||
        throw(ArgumentError("MPI/CUDA neutral stock exceeds the ordinal packet range"))
    T = typeof(first(species).q)
    weight = _cex_scalar(T, settings.weight, "neutral marker weight")
    # Round toward zero to keep the stored recoil below the photon budget.
    speeds = map(cfg.speeds) do u
        v = _cex_scalar(T, u, "photoionization recoil")
        v > u && (v = prevfloat(v))
        _ch_supported(v) && (iszero(u) || v > 0) ||
            throw(ArgumentError("MPI/CUDA photoionization recoil cannot stay normal"))
        v
    end
    return merge(cfg, (; weight, speeds, routing = :cyclic_neutral_ordinals_to_slab_owner))
end

_dcp_photo_local_count(capacity, rank, ranks) =
    capacity <= rank ? 0 : 1 + (capacity - rank - 1) ÷ ranks

function _dcp_photo_lifetimes!(status, records, key, rank, ranks, count)
    p = _ch_index()
    if p <= count
        slot = UInt64(rank + 1 + (p - 1) * ranks)
        depth = _ces_photo_optical_depth(slot, key)
        _ch_supported(depth) && depth >= 0x1p-54 || _ch_flag!(status, 4, p, 0)
        @inbounds records[p] = (depth, slot)
    end
    return nothing
end

function _dcp_photo_stock(st, cfg)
    cfg === nothing && return nothing
    n = _dcp_photo_local_count(cfg.capacity, st.rank, st.size)
    records = _CESPhotoRecords(undef, n)
    _ch_launch!(
        st,
        "neutral optical lifetimes",
        _dcp_photo_lifetimes!,
        n,
        records,
        _ces_photo_key(cfg),
        st.rank,
        st.size,
    )
    if n > 1
        sort!(records; lt = _ces_photo_order)
        _ch_launch!(st, "ordered neutral optical lifetimes", _ces_photo_sorted!, n, records)
    end
    return _CESPhotoStock(records, _CHStatus(undef, 2))
end

# Every admissible ordinal has one reproducible depth. Strict order then
# excludes duplicates, and the checked shard length proves completeness.
function _dcp_photo_native_depths!(status, records, key, capacity, rank, ranks, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            record = records[p]
            depth, slot = record
            1 <= slot <= capacity &&
                rem(slot - one(UInt64), UInt64(ranks)) == UInt64(rank) &&
                isequal(depth, _ces_photo_optical_depth(slot, key)) &&
                (p == 1 || _ces_photo_order(records[p-1], record)) || _ch_flag!(status, 4, p, 0)
        end
    end
    return nothing
end

function _dcp_photo_native_stock(st, fields = nothing)
    records = st.photo_stock.lifetimes
    cfg = _ces_photo_config(st.configuration)
    # Share the ready field status transfer. No optical rows leave the GPU.
    label =
        fields === nothing ? "native neutral optical depths" :
        "slab fields and native neutral optical depths"
    fill!(st.status, Int64(0))
    if fields !== nothing
        _ch_enqueue!(st, label, _ch_vector_values!, length(fields.Ex), _ces_arrays(fields))
    end
    _ch_enqueue!(
        st,
        label,
        _dcp_photo_native_depths!,
        length(records),
        records,
        _ces_photo_key(cfg),
        cfg.capacity,
        st.rank,
        st.size,
    )
    return _ch_status!(st.status, st.stream, label)
end

function _dcp_photo_prefixes(st, opening, closing)
    cfg = _ces_photo_config(st.configuration)
    local_counts = _dcp_gpu(st, "local neutral optical prefixes") do
        collect(_ces_photo_counts(st, st.photo_stock, cfg, opening, closing))
    end
    return local_counts, _DCPMPI.Allreduce(local_counts, +, st.comm)
end

function _dcp_photo_proposal(st, time)
    phase = st.pair_supply
    cfg = _ces_photo_config(st.configuration)
    local_counts, global_counts = _dcp_photo_prefixes(st, st.time, time)
    proposed = _dcp_stage(st, "global photoionization birth limit") do
        opening, born = global_counts
        added = born - opening
        opening == phase.born && 0 <= added <= cfg.birth_limit && born <= cfg.capacity || throw(
            ArgumentError("MPI/CUDA reaction prefix or global birth count violates admission"),
        )
        merge(phase, (born = Int(born), last_born = Int(added), last_opening = st.time))
    end
    return proposed, (Int(local_counts[1]), Int(local_counts[2]))
end

function _dcp_photo_verify_clock(st, phase, time)
    _, totals = _dcp_photo_prefixes(st, phase.last_opening, time)
    totals[2] == phase.born && totals[1] == phase.born - phase.last_born ||
        throw(ArgumentError("MPI/CUDA reaction phase differs from the authoritative optical clock"))
    return nothing
end

# Classification, injection and replay all use the rounded position.
@inline function _dcp_source_position(::Val{photo}, origin, slot, key, L::T) where {photo,T}
    draw = photo ? UInt64(slot) : _ces_pair_id(origin, slot, 1)
    x, valid = _ces_pair_position(draw, key, Float64(L))
    y, represented = _cye_store(x, T)
    return y == L ? zero(T) : y, valid && represented
end

@inline _dcp_source_slots(::Val{false}, p, first, rank, ranks, records) =
    first + rank + (p - 1) * ranks
@inline _dcp_source_slots(::Val{true}, p, first, rank, ranks, records) =
    @inbounds Int(records[first+p-1][2])

@inline _dcp_source_velocities(::Val{false}, slot, key, velocity) = (velocity, velocity, true)
@inline function _dcp_source_velocities(::Val{true}, slot, key, speeds::NTuple{2,T}) where {T}
    left, right, sampled = _ces_photo_recoil(UInt64(slot), key, map(Float64, speeds))
    return map(T, left), map(T, right), sampled
end

# Checkpoint records retain optical depths as well as ordinals so a changed
# rank count verifies every new shard against the saved represented clock.
function _dcp_photo_check_shard(records, cfg, rank, ranks)
    n = _dcp_photo_local_count(cfg.capacity, rank, ranks)
    records isa Vector{_CESPhotoRecord} && length(records) == n ||
        throw(ArgumentError("MPI/CUDA checkpoint neutral optical shard has an invalid shape"))
    seen = falses(n)
    for (i, record) in enumerate(records)
        depth, slot = record
        _ch_supported(depth) &&
            depth >= 0x1p-54 &&
            1 <= slot <= cfg.capacity &&
            mod(slot - 1, ranks) == rank &&
            (i == 1 || _ces_photo_order(records[i-1], record)) ||
            throw(ArgumentError("MPI/CUDA checkpoint has an invalid native optical record"))
        index = Int((slot - 1) ÷ ranks) + 1
        seen[index] && throw(ArgumentError("MPI/CUDA checkpoint repeats a neutral ordinal"))
        seen[index] = true
    end
    return nothing
end

function _dcp_photo_exchange(st, counts, offsets, send, limit, label)
    received = _DCPMPI.Alltoall(_DCPMPI.UBuffer(counts, 1), st.comm)
    recv_offsets, data = _dcp_stage(st, label) do
        displacements, total = _CH._mpi_byte_displacements(received)
        total <= limit ||
            throw(ArgumentError("MPI/CUDA $label exceeds the expected stock allocation"))
        displacements, similar(send, total)
    end
    _DCPMPI.Alltoallv!(
        _DCPMPI.VBuffer(send, counts, offsets),
        _DCPMPI.VBuffer(data, received, recv_offsets),
        st.comm,
    )
    return data, received, recv_offsets
end

# Several cyclic stock owners can contribute to the same batch. Assign
# each earlier step to one validator, sending one word per expiration
# only when the configured limit could have been exceeded.
function _dcp_photo_history(st, phase, records)
    policy = _ces_photo_config(st.configuration)
    source = phase.photoionization
    earlier = source.born - source.last_born
    earlier <= policy.birth_limit && return nothing
    counts, offsets, send = _dcp_stage(st, "earlier reaction intervals") do
        local_steps = _des_photo_steps(policy, records, first, st.configuration.dt, phase.step)
        _dcp_pair_ordinal_send(st, mod.(local_steps .- 1, st.size), local_steps, 0)
    end
    steps, _, _ =
        _dcp_photo_exchange(st, counts, offsets, send, earlier, "earlier reaction step exchange")
    return _dcp_stage(st, "earlier reaction birth limit") do
        _des_check_photo_batches(sort!(steps), policy.birth_limit)
    end
end

function _dcp_photo_remap!(st, dest, saved)
    send_counts, send_offsets, send = _dcp_stage(st, "neutral optical remap send") do
        records = saved === nothing ? () : saved.optical_stock
        counts = zeros(Cint, st.size)
        for (_, slot) in records
            rank = Int(mod(slot - 1, st.size)) + 1
            counts[rank] += 2
        end
        offsets, total = _CH._mpi_byte_displacements(counts)
        data = Vector{UInt64}(undef, total)
        cursors = Int.(offsets) .+ 1
        for (depth, slot) in records
            rank = Int(mod(slot - 1, st.size)) + 1
            index = cursors[rank]
            data[index], data[index+1] = reinterpret(UInt64, depth), slot
            cursors[rank] += 2
        end
        counts, offsets, data
    end
    remaining = length(st.photo_stock.lifetimes) - length(dest)
    data, received, _ = _dcp_photo_exchange(
        st,
        send_counts,
        send_offsets,
        send,
        2 * remaining,
        "neutral optical remap receive",
    )
    return _dcp_stage(st, "neutral optical remap arrivals") do
        all(iseven, received) ||
            throw(ArgumentError("MPI/CUDA checkpoint optical remap has a partial record"))
        for p = 1:2:length(data)
            push!(dest, (reinterpret(Float64, data[p]), data[p+1]))
        end
        nothing
    end
end

function _dcp_photo_cutoff(hazard, time)
    Q = _CH._exact_rational
    exact = Q(hazard) * Q(time)
    represented = _CH._from_exact(Float64, exact)
    # Every saved depth is finite. Return the largest native threshold at or
    # below the exact product when rounding to nearest could include a tie.
    return isfinite(represented) && Q(represented) > exact ? prevfloat(represented) : represented
end

function _dcp_photo_issued(st, species, phase, records, time)
    policy = _ces_photo_config(st.configuration)
    counts, offsets, requests, rows = _dcp_stage(st, "saved reaction ID requests") do
        # Keep the temporary vectors local to this closure. Capturing
        # the outer bindings boxes each indexed request and mask row.
        local counts, offsets, rows
        counts = zeros(Cint, st.size)
        for (s, ps) in enumerate(species), id in ps.id
            slot = _dcp_pair_slot(id, phase.initial_max_id, policy.capacity, s)
            slot > 0 || continue
            counts[mod(slot - 1, st.size)+1] += 1
        end
        offsets, n = _CH._mpi_byte_displacements(counts)
        cursors = Int.(offsets) .+ 1
        data = Vector{UInt64}(undef, n)
        rows = Vector{Tuple{Int,Int}}(undef, n)
        for (s, ps) in enumerate(species), (i, id) in enumerate(ps.id)
            slot = _dcp_pair_slot(id, phase.initial_max_id, policy.capacity, s)
            slot > 0 || continue
            owner = mod(slot - 1, st.size) + 1
            p = cursors[owner]
            data[p], rows[p] = UInt64(slot), (s, i)
            cursors[owner] += 1
        end
        counts, offsets, data, rows
    end
    slots, received, recv_offsets = _dcp_photo_exchange(
        st,
        counts,
        offsets,
        requests,
        2 * length(records),
        "saved reaction ID arrivals",
    )
    replies = _dcp_stage(st, "issued neutral optical membership") do
        closed = _dcp_photo_cutoff(policy.hazard, time)
        opened = _dcp_photo_cutoff(policy.hazard, phase.last_opening)
        depths = Vector{Float64}(undef, length(records))
        for (depth, slot) in records
            depths[Int((slot - 1) ÷ st.size)+1] = depth
        end
        map(slots) do slot
            1 <= slot <= policy.capacity && mod(slot - 1, st.size) == st.rank || throw(
                ArgumentError("MPI/CUDA checkpoint reaction ID request has a wrong shard"),
            )
            depth = depths[Int((slot - 1) ÷ st.size)+1]
            depth <= closed || throw(
                ArgumentError("MPI/CUDA checkpoint contains a product from an unspent neutral"),
            )
            UInt8(depth > opened)
        end
    end
    latest = _dcp_stage(st, "reaction membership reply allocation") do
        similar(replies, length(requests))
    end
    _DCPMPI.Alltoallv!(
        _DCPMPI.VBuffer(replies, received, recv_offsets),
        _DCPMPI.VBuffer(latest, counts, offsets),
        st.comm,
    )
    return _dcp_stage(st, "latest local reaction replay masks") do
        masks = map(p -> zeros(UInt8, length(p.id)), species)
        for ((s, i), active) in zip(rows, latest)
            masks[s][i] = active
        end
        masks
    end
end

function _dcp_photo_birth_replay!(
    status,
    leaves,
    latest,
    origin,
    capacity,
    species,
    key,
    L,
    weight,
    speeds,
    tag,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds active = latest[p]
        iszero(active) && return nothing
        @inbounds id = leaves[6][p]
        slot = _dcp_pair_slot(id, origin, capacity, species)
        if slot <= 0
            _ch_flag!(status, 4, p, 2)
            return nothing
        end
        position, represented = _dcp_source_position(Val(true), origin, slot, key, L)
        left, right, sampled = _dcp_source_velocities(Val(true), slot, key, speeds)
        v = species == 1 ? left : right
        represented &&
            sampled &&
            _ces_pair_birth_row!(leaves, p, position, v, weight, id, tag, Val(true)) ||
            _ch_flag!(status, 4, p, 2)
    end
    return nothing
end

function _dcp_photo_directions!(status, receipt, records, opening, key, count)
    p = _ch_index()
    if p <= count
        @inbounds slot = records[p][2]
        axis, sign = _ces_photo_direction(slot, key)
        if iszero(axis)
            _ch_flag!(status, 4, p, 0)
            return nothing
        end
        CUDA.atomic_add!(pointer(receipt, axis + 3), Int64(sign))
        p > opening && CUDA.atomic_add!(pointer(receipt, axis), Int64(sign))
    end
    return nothing
end

function _dcp_photo_diagnostics(st, species)
    cfg, phase = _ces_photo_config(st.configuration), st.pair_supply
    Q = _CH._exact_rational
    mass = (Q(species[1].m), Q(species[2].m))
    speeds = map(Q, cfg.speeds)
    weight = Q(cfg.weight)
    kinetic = weight * sum(mass .* (speeds .^ 2)) / 2
    imbalance = weight * (mass[1] * speeds[1] - mass[2] * speeds[2])
    directions = zeros(Int64, 6)
    if !iszero(imbalance) && phase.born > 0
        local_counts, totals = _dcp_photo_prefixes(st, phase.last_opening, st.time)
        totals[2] == phase.born && totals[1] == phase.born - phase.last_born || throw(
            ArgumentError("MPI/CUDA optical diagnostics differ from the accepted reaction phase"),
        )
        local_directions = _dcp_gpu(st, "resident signed reaction directions") do
            receipt = _ch_device_vector(directions)
            _ch_launch!(
                st,
                "reaction recoil diagnostic",
                _dcp_photo_directions!,
                Int(local_counts[2]),
                receipt,
                st.photo_stock.lifetimes,
                Int(local_counts[1]),
                _ces_photo_key(cfg),
            )
            Array(receipt)
        end
        directions = _DCPMPI.Allreduce(local_directions, +, st.comm)
    end
    function transfer(count, offset)
        number = weight * count
        absorbed, binding = Q(cfg.photon_energy) * number, Q(cfg.binding_energy) * number
        return (
            neutral_number_removed = number,
            neutral_mass_removed = number * sum(mass),
            neutral_kinetic_removed = zero(kinetic),
            photons_absorbed = number,
            photon_energy_absorbed = absorbed,
            binding_energy = binding,
            kinetic_energy = kinetic * count,
            recoil_energy_rounding = absorbed - binding - kinetic * count,
            recoil_momentum_rounding = ntuple(i -> imbalance * directions[offset+i], 3),
        )
    end
    return merge(
        phase,
        (
            remaining = cfg.capacity - phase.born,
            last_transfer = transfer(phase.last_born, 0),
            total_transfer = transfer(phase.born, 3),
        ),
    )
end
