# Each old shard has exactly one reader. Every round assigns at most one
# shard to a reader, including when the new communicator is larger.
function _dcp_restart_rank(reader, round, quotient, remainder)
    width = quotient + Int(reader < remainder)
    return round < width ? reader * quotient + min(reader, remainder) + round : nothing
end

function _dcp_restart_overlap(source, target)
    first = max(source[1], target[1])
    last = min(source[2], target[2])
    first <= last || return (Cint(0), Cint(0), Cint(0))
    return Cint(last - first + 1), Cint(first - source[1]), Cint(first - target[1])
end

# Saved and target layouts are explicit, so the same overlap exchange serves
# a uniform or nonuniform checkpoint and a live occupancy rebalance.
function _dcp_restart_fields!(
    st,
    fields,
    saved,
    round,
    quotient,
    remainder,
    saved_layout,
    target_layout,
)
    owned = _dcp_layout_bounds(target_layout, st.rank)
    send_counts, send_offsets, receive_counts, receive_offsets =
        _dcp_stage(st, "checkpoint field overlap preparation") do
            send_counts, send_offsets = zeros(Cint, st.size), zeros(Cint, st.size)
            receive_counts, receive_offsets = zeros(Cint, st.size), zeros(Cint, st.size)
            for rank = 0:(st.size-1)
                i = rank + 1
                if saved !== nothing
                    target = _dcp_layout_bounds(target_layout, rank)
                    send_counts[i], send_offsets[i], _ = _dcp_restart_overlap(saved.owned, target)
                end
                source_rank = _dcp_restart_rank(rank, round, quotient, remainder)
                if source_rank !== nothing
                    source = _dcp_layout_bounds(saved_layout, source_rank)
                    receive_counts[i], _, receive_offsets[i] = _dcp_restart_overlap(source, owned)
                end
            end
            length(fields.rho) == length(fields.Ex) == owned[2] - owned[1] + 1 ||
                throw(DimensionMismatch("MPI/CUDA slab field remap target differs from its slab"))
            expected = saved === nothing ? 0 : length(saved.fields.rho)
            sum(send_counts) == expected ||
                throw(ArgumentError("MPI/CUDA slab checkpoint field send overlap is incomplete"))
            return send_counts, send_offsets, receive_counts, receive_offsets
        end
    for name in (:rho, :Ex)
        source = saved === nothing ? similar(fields.rho, 0) : getproperty(saved.fields, name)
        _DCPMPI.Alltoallv!(
            _DCPMPI.VBuffer(source, send_counts, send_offsets),
            _DCPMPI.VBuffer(getproperty(fields, name), receive_counts, receive_offsets),
            st.comm,
        )
    end
    return sum(receive_counts)
end

function _dcp_restart_cell(x, cfg)
    n = only(cfg.n)
    # Match the widened device chart, especially just to the left of a cut.
    s = _CH._periodic_cell_position(Float64(x), Float64(only(cfg.L)), Float64(only(cfg.dx)))
    base = floor(s)
    fraction = s - base
    resolved = isfinite(s) && (!iszero(s) || iszero(x))
    resolved && 0 <= base <= n && _ch_supported(fraction) && 0 <= fraction < 1 || throw(
        ArgumentError("MPI/CUDA slab checkpoint particle has an unsupported logical position"),
    )
    return _CH._wrapped_cell(Int(base), n)
end

function _dcp_restart_population(q::T, m::T) where {T}
    return (
        x = (T[],),
        v = ntuple(_ -> T[], 3),
        weight = T[],
        id = UInt64[],
        tag = UInt32[],
        q = q,
        m = m,
    )
end

function _dcp_append_restart_row!(p, x, vx, v2, v3, weight, id, tag)
    length(p.weight) < _DCP_LIMIT ||
        throw(ArgumentError("MPI/CUDA slab checkpoint arrivals exceed local capacity"))
    push!(only(p.x), x)
    push!(p.v[1], vx)
    push!(p.v[2], v2)
    push!(p.v[3], v3)
    push!(p.weight, weight)
    push!(p.id, id)
    push!(p.tag, tag)
    return nothing
end

function _dcp_restart_particle_send!(st, target, saved, index, target_layout)
    counts = zeros(Cint, st.size)
    saved === nothing && return counts, zeros(Cint, st.size), UInt64[]

    cfg = st.configuration
    stride = _dcp_words(typeof(cfg.dt))
    p = saved.species[index]
    lo, hi = saved.owned
    x = only(p.x)
    v1, v2, v3 = p.v
    destinations = Vector{Int32}(undef, length(x))
    for i in eachindex(x)
        cell = _dcp_restart_cell(x[i], cfg)
        lo <= cell <= hi ||
            throw(ArgumentError("MPI/CUDA slab checkpoint particle is outside its saved slab"))
        rank = _dcp_layout_owner(target_layout, cell)
        destinations[i] = Int32(rank)
        if rank == st.rank
            _dcp_append_restart_row!(
                target,
                x[i],
                v1[i],
                v2[i],
                v3[i],
                p.weight[i],
                p.id[i],
                p.tag[i],
            )
        else
            counts[rank+1] =
                _CH._check_mpi_count(Int(counts[rank+1]) + stride, "checkpoint particle send words")
        end
    end
    offsets, total = _CH._mpi_byte_displacements(counts)
    words = Vector{UInt64}(undef, total)
    cursors = Int.(offsets)
    for i in eachindex(destinations)
        rank = Int(destinations[i])
        rank == st.rank && continue
        record = _dcp_record(x[i], v1[i], v2[i], v3[i], p.weight[i], p.id[i], p.tag[i])
        _dcp_store_record!(words, cursors[rank+1], record)
        cursors[rank+1] += stride
    end
    return counts, offsets, words
end

# Returns the number of particle records this rank sent to other ranks.
function _dcp_restart_particles!(st, targets, saved, target_layout)
    T = typeof(st.configuration.dt)
    stride = _dcp_words(T)
    sent = 0
    for i in eachindex(targets)
        target = targets[i]
        counts, offsets, words = _dcp_stage(st, "checkpoint particle route preparation") do
            _dcp_restart_particle_send!(st, target, saved, i, target_layout)
        end
        sent = Base.checked_add(sent, length(words) ÷ stride)
        received = _dcp_exchange_routed(st, counts, offsets, words, length(target.weight))
        _dcp_stage(st, "checkpoint particle route arrival") do
            for offset = 0:stride:length(received)-1
                x, v1, v2, v3, weight, id, tag = _dcp_read_record(received, offset, T)
                tag <= typemax(UInt32) || throw(
                    ArgumentError("MPI/CUDA slab checkpoint particle tag is outside its range"),
                )
                _dcp_append_restart_row!(target, x, v1, v2, v3, weight, id, UInt32(tag))
            end
        end
    end
    return sent
end

# All reads and exchanges build a host candidate. Leave the resident arrays
# and phase untouched until every reader has accepted the full inventory.
function _dcp_remapped_state(st, base, manifest, saved_layout)
    cfg = manifest.configuration
    quotient, remainder = divrem(cfg.ranks, st.size)
    fields, species, original_counts, optical_stock =
        _dcp_stage(st, "changed-layout checkpoint candidate allocation") do
            _CH._boris_accuracy_mode() || throw(
                ArgumentError(
                    "MPI/CUDA slab checkpoint routing requires nearest host rounding and gradual underflow",
                ),
            )
            n = _dcp_count(st.slab)
            T = typeof(cfg.dt)
            fields = (rho = Vector{T}(undef, n), Ex = Vector{T}(undef, n))
            species = [_dcp_restart_population(q, m) for (q, m) in cfg.species]
            stock = st.photo_stock === nothing ? nothing : _CESPhotoRecord[]
            return fields, species, zeros(Int64, length(species)), stock
        end
    winding = nothing
    field_count = 0
    for round = 0:(cld(cfg.ranks, st.size)-1)
        saved = _dcp_stage(st, "changed-layout checkpoint shard validation") do
            rank = _dcp_restart_rank(st.rank, round, quotient, remainder)
            rank === nothing && return nothing
            shard =
                _dcp_read_shard(base, manifest, rank, _dcp_layout_bounds(saved_layout, rank))
            for (i, p) in enumerate(shard.species)
                original_counts[i] += length(p.weight)
            end
            return shard
        end
        if _dcp_is_arbitrary(cfg)
            if iszero(round)
                # New rank zero owns old shard zero in the first round.
                winding = _DCPMPI.bcast(st.rank == 0 ? saved.winding : nothing, 0, st.comm)
            end
            _dcp_stage(st, "changed-layout checkpoint winding agreement") do
                (saved === nothing || isequal(saved.winding, winding)) ||
                    throw(ArgumentError("MPI/CUDA slab checkpoint winding receipts differ"))
            end
        end
        field_count += _dcp_restart_fields!(
            st,
            fields,
            saved,
            round,
            quotient,
            remainder,
            saved_layout,
            st.layout,
        )
        _dcp_restart_particles!(st, species, saved, st.layout)
        optical_stock === nothing || _dcp_photo_remap!(st, optical_stock, saved)
    end
    balance = _dcp_stage(st, "changed-layout checkpoint inventory") do
        field_count == length(fields.rho) ||
            throw(ArgumentError("MPI/CUDA slab checkpoint target field coverage is incomplete"))
        original_counts .- [length(p.weight) for p in species]
    end
    all(iszero, _DCPMPI.Allreduce(balance, +, st.comm)) || throw(
        ArgumentError("MPI/CUDA slab checkpoint particle inventory changed during repartition"),
    )
    return _dcp_stage(st, "changed-layout checkpoint optical order") do
        state = (; fields, species, transfer = (0, 0), winding)
        optical_stock === nothing && return state
        sort!(optical_stock; lt = _ces_photo_order)
        return merge(state, (; optical_stock))
    end
end

function _dcp_restore_remapped!(st, base, manifest, saved_layout)
    state = _dcp_remapped_state(st, base, manifest, saved_layout)
    return _dcp_restore!(st, state, manifest.phase)
end
