# Host payload of one owned particle (x, three velocities, weight, id and tag)
# and of one owned cell (rho and Ex), as copied by the rank-local snapshot.
_dcp_particle_host_bytes(T) = 5 * sizeof(T) + sizeof(UInt64) + sizeof(UInt32)
_dcp_cell_host_bytes(T) = 2 * sizeof(T)

function _dcp_layout_widths(layout)
    widths = Vector{Cint}(undef, length(layout))
    previous = 0
    for r in eachindex(layout)
        widths[r] = _CH._check_mpi_count(layout[r] - previous, "MPI/CUDA slab width")
        previous = layout[r]
    end
    return widths
end

"""
    _dcp_balanced_layout(counts, ranks, width) -> Vector{Int}

Plan contiguous rank slabs from global per-cell marker counts. With total
`T = sum(counts)` and prefix `C(c) = sum(counts[1:c])`, cut `k` is the smallest
`c` with `ranks*C(c) >= k*T`, clamped to `[cut[k-1]+width, n-(ranks-k)*width]`
with `cut[0] = 0`. The last upper cell is `n = length(counts)`. A zero total
returns the uniform layout. Without clamping, every slab load is strictly
below `T/ranks + maximum(counts)`.
"""
function _dcp_balanced_layout(counts::Vector{Int64}, ranks::Int, width::Int)
    n = length(counts)
    ranks >= 1 && width >= 1 && Int128(n) >= Int128(ranks) * width ||
        throw(ArgumentError("MPI/CUDA slab rebalance needs the minimum width on every rank"))
    total = Int64(0)
    for c in counts
        c >= 0 || throw(ArgumentError("MPI/CUDA slab rebalance cell occupancy is negative"))
        total = Base.checked_add(total, c)
    end
    iszero(total) && return _dcp_uniform_layout(n, ranks)
    layout = Vector{Int}(undef, ranks)
    T, P = Int128(total), Int128(ranks)
    prefix = Int128(0)
    cell = 0
    previous = 0
    for k = 1:(ranks-1)
        # k*T < P*T = P*C(n), so the scan stops at or before cell n.
        while P * prefix < Int128(k) * T
            cell += 1
            prefix += counts[cell]
        end
        # previous <= n-(ranks-k+1)*width, so the clamp interval is nonempty.
        previous = clamp(cell, previous + width, n - (ranks - k) * width)
        layout[k] = previous
    end
    layout[ranks] = n
    return layout
end

# Per-rank marker loads of `counts` over a checked layout.
function _dcp_layout_loads(counts, layout)
    length(counts) == last(layout) ||
        throw(DimensionMismatch("MPI/CUDA slab occupancy differs from its layout"))
    loads = zeros(Int64, length(layout))
    rank = 1
    for cell in eachindex(counts)
        while cell > layout[rank]
            rank += 1
        end
        loads[rank] = Base.checked_add(loads[rank], Int64(counts[cell]))
    end
    return loads
end

# Loads of the current and planned layouts over the same global occupancy.
# The quantile planner can raise the maximum per-rank load, so the planned
# layout is adopted only when it strictly lowers that maximum.
function _dcp_rebalance_loads(counts, previous, layout)
    before = _dcp_layout_loads(counts, previous)
    after = _dcp_layout_loads(counts, layout)
    total = reduce(Base.checked_add, before; init = Int64(0))
    total == reduce(Base.checked_add, after; init = Int64(0)) ||
        throw(ArgumentError("MPI/CUDA slab rebalance load accounting differs"))
    previous_max, planned_max = maximum(before), maximum(after)
    return (
        previous_max = previous_max,
        max = planned_max,
        total = total,
        adopt = layout != previous && planned_max < previous_max,
    )
end

function _dcp_device_occupancy(st)
    return _dcp_gpu(st, "rebalance owned occupancy") do
        total = reduce(
            Base.checked_add,
            (Int64(length(ps.weight)) for ps in st.species);
            init = Int64(0),
        )
        n = _dcp_count(st.slab)
        1 <= n <= only(st.configuration.n) ||
            throw(ArgumentError("MPI/CUDA slab occupancy width is outside its grid"))
        marker_counts = _CHStatus(undef, n)
        fill!(marker_counts, Int64(0))
        # Each validated marker contributes one to exactly one cell. No cell
        # can exceed the checked local total, regardless of contention.
        _dcp_ready(st; marker_counts)
        counts = Array(marker_counts)
        all(>=(0), counts) && reduce(Base.checked_add, counts; init = Int64(0)) == total ||
            throw(ArgumentError("MPI/CUDA slab device occupancy differs from its particle count"))
        return counts
    end
end

function _dcp_rebalance_plan(st, local_counts, previous, width)
    n, ranks = only(st.configuration.n), st.size
    gathered, receive = _dcp_stage(st, "rebalance occupancy gather preparation") do
        widths = _dcp_layout_widths(previous)
        length(local_counts) == widths[st.rank+1] ||
            throw(DimensionMismatch("MPI/CUDA slab occupancy differs from its width"))
        st.rank == 0 || return nothing, nothing
        counts = Vector{Int64}(undef, n)
        return counts, _DCPMPI.VBuffer(counts, widths)
    end
    _DCPMPI.Gatherv!(local_counts, receive, 0, st.comm)
    proposed = _dcp_stage(st, "rebalance layout planning") do
        st.rank == 0 || return nothing
        layout = _dcp_balanced_layout(gathered, ranks, width)
        loads = _dcp_rebalance_loads(gathered, previous, layout)
        return (; layout, loads)
    end
    plan = _DCPMPI.bcast(proposed, 0, st.comm)
    _dcp_stage(st, "rebalance layout admission") do
        _dcp_check_layout(plan.layout, n, ranks, width)
    end
    return plan
end

function _dcp_host_particle_bytes(species)
    markers = sum(p -> BigInt(length(p.weight)), species; init = BigInt(0))
    return _dcp_particle_host_bytes(eltype(first(species).weight)) * markers
end

"""
    cuda_mpi_electrostatic_rebalance!(st)

Collectively move the slab boundaries of an initialized MPI/CUDA electrostatic
state to balance the global marker count per rank. The ranks count markers
by owned cell on the GPU and gather those counts to rank zero. The planner
places cut `k` at the first cell whose global marker prefix reaches `k/P`
of the total, subject to the shape's minimum slab width. The planned layout
is adopted only when it strictly lowers the maximum per-rank marker load.
Otherwise `changed` is false and the call downloads the histogram only.
Field values keep their bits and move by geometric overlap. Particle records
move through checked host buffers. The per-rank migration receipt starts at
zero with the existing clock and winding receipt. All ranks admit the new
layout before any rank publishes it.

Returns `(changed, previous_layout, layout, previous_max_load, max_load,
total_markers, local_host_staging, local_host_staged_bytes)`, where `layout`
and `max_load` describe the layout in effect after the call. The staging
receipt counts this rank's device-to-host histogram and any snapshot, its host
MPI payload sent to other ranks, and its host-to-device upload in bytes.
"""
function _CH.cuda_mpi_electrostatic_rebalance!(st::_ResidentCUDAMPIES)
    return _dcp_operation(st, :rebalance) do
        _dcp_agree(st.comm, "rebalance current layout", st.layout)
        cfg = st.configuration
        ranks = st.size
        width = _dcp_minimum_slab_width(_dcp_shape(cfg))
        previous = copy(st.layout)
        phase = _dcp_agree(st.comm, "rebalance phase", _dcp_phase(st))
        if _dcp_is_arbitrary(cfg)
            _dcp_agree(st.comm, "rebalance global winding receipt", st.winding)
        end
        counts = _dcp_device_occupancy(st)
        (; layout, loads) = _dcp_rebalance_plan(st, counts, previous, width)
        histogram_bytes = sizeof(Int64) * BigInt(length(counts))
        histogram_sent = st.rank == 0 ? BigInt(0) : histogram_bytes
        function receipt(changed, download, exchange, upload)
            return (
                changed = changed,
                previous_layout = Tuple(previous),
                layout = Tuple(changed ? layout : previous),
                previous_max_load = loads.previous_max,
                max_load = changed ? loads.max : loads.previous_max,
                total_markers = loads.total,
                local_host_staging = (download = download, exchange = exchange, upload = upload),
                local_host_staged_bytes = download + exchange + upload,
            )
        end
        loads.adopt || return receipt(false, histogram_bytes, histogram_sent, BigInt(0))

        saved = _dcp_snapshot_locked(st; include_stock = false)
        T = typeof(cfg.dt)
        cell_bytes = _dcp_cell_host_bytes(T) * BigInt(length(saved.fields.rho))
        download = histogram_bytes + _dcp_host_particle_bytes(saved.species) + cell_bytes
        fields, species = _dcp_stage(st, "rebalance candidate allocation") do
            lower, upper = _dcp_layout_bounds(layout, st.rank)
            count = upper - lower + 1
            candidate = (rho = Vector{T}(undef, count), Ex = Vector{T}(undef, count))
            (candidate, [_dcp_restart_population(q, m) for (q, m) in cfg.species])
        end
        # Each rank reads only its own snapshot: one round, one shard per reader.
        field_count = _dcp_restart_fields!(st, fields, saved, 0, 1, 0, previous, layout)
        routed = _dcp_restart_particles!(st, species, saved, layout)
        balance, field_sent = _dcp_stage(st, "rebalance inventory") do
            field_count == length(fields.rho) ||
                throw(ArgumentError("MPI/CUDA slab rebalance field coverage is incomplete"))
            sent = 0
            for rank = 0:(ranks-1)
                rank == st.rank && continue
                overlap = _dcp_restart_overlap(saved.owned, _dcp_layout_bounds(layout, rank))
                sent += Int(overlap[1])
            end
            before = Int64[length(p.weight) for p in saved.species]
            after = Int64[length(p.weight) for p in species]
            (before .- after, sent)
        end
        all(iszero, _DCPMPI.Allreduce(balance, +, st.comm)) ||
            throw(ArgumentError("MPI/CUDA slab particle inventory changed during rebalance"))
        field_bytes = _dcp_cell_host_bytes(T) * BigInt(field_sent)
        record_bytes = _dcp_words(T) * sizeof(UInt64) * BigInt(routed)
        exchange = histogram_sent + field_bytes + record_bytes
        owned_bytes = _dcp_cell_host_bytes(T) * BigInt(length(fields.rho))
        upload = _dcp_host_particle_bytes(species) + owned_bytes + sizeof(Int64) * BigInt(ranks)
        state = (; fields, species, transfer = (0, 0), winding = st.winding)
        # The ready snapshot validated accepted ID witnesses. Routing copies
        # each record to exactly one owner and preserves its immutable ID.
        _dcp_restore!(st, state, phase, layout; admitted_ids = true)
        receipt(true, download, exchange, upload)
    end
end
