# Host payload of one owned particle (x, three velocities, weight, id and tag)
# and of one owned cell (rho and Ex), as copied by the rank-local snapshot.
const _DCP_PARTICLE_HOST_BYTES = 5 * sizeof(Float64) + sizeof(UInt64) + sizeof(UInt32)
const _DCP_CELL_HOST_BYTES = 2 * sizeof(Float64)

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

# Owned per-cell marker counts of a rank-local snapshot, summed over species.
# Ownership uses the same represented floor cell as checkpoint routing.
function _dcp_occupancy(saved, cfg)
    lower, upper = saved.owned
    counts = zeros(Int64, upper - lower + 1)
    for p in saved.species, x in only(p.x)
        cell = _dcp_restart_cell(x, cfg)
        lower <= cell <= upper ||
            throw(ArgumentError("MPI/CUDA slab rebalance particle is outside its slab"))
        i = cell - lower + 1
        counts[i] = Base.checked_add(counts[i], Int64(1))
    end
    return counts
end

function _dcp_host_particle_bytes(species)
    markers = sum(p -> BigInt(length(p.weight)), species; init = BigInt(0))
    return _DCP_PARTICLE_HOST_BYTES * markers
end

"""
    cuda_mpi_electrostatic_rebalance!(st)

Collectively move the slab boundaries of an initialized MPI/CUDA electrostatic
state to balance the global marker count per rank. The planner places the
`k`-th cut at the first cell whose global marker prefix reaches `k/P` of the
total, subject to the particle shape's minimum slab width. The planned layout
is adopted only when it strictly lowers the maximum per-rank marker load;
otherwise nothing moves and `changed` is false. Fields keep their
bits and move by geometric overlap; particle records move to their new owners
through checked host buffers. The clock and winding receipt are unchanged and
the per-rank migration receipt restarts at zero. All ranks admit the new
layout before any rank publishes it.

Returns `(changed, previous_layout, layout, previous_max_load, max_load,
total_markers, local_host_staging, local_host_staged_bytes)`, where `layout`
and `max_load` describe the layout in effect after the call. The staging
receipt counts this rank's device-to-host snapshot, its host MPI payload sent
to other ranks and its host-to-device upload in bytes.
"""
function _CH.cuda_mpi_electrostatic_rebalance!(st::_ResidentCUDAMPIES)
    return _dcp_operation(st, :rebalance) do
        _dcp_agree(st.comm, "rebalance current layout", st.layout)
        saved = _dcp_snapshot_locked(st)
        cfg = st.configuration
        n, ranks = only(cfg.n), st.size
        width = _dcp_minimum_slab_width(_dcp_shape(cfg))
        previous = copy(st.layout)
        phase = _dcp_phase(st)
        local_counts, widths, gathered = _dcp_stage(st, "rebalance owned occupancy") do
            counts = _dcp_occupancy(saved, cfg)
            slab_widths = _dcp_layout_widths(previous)
            length(counts) == slab_widths[st.rank+1] ||
                throw(DimensionMismatch("MPI/CUDA slab occupancy differs from its width"))
            (counts, slab_widths, Vector{Int64}(undef, n))
        end
        _DCPMPI.Allgatherv!(local_counts, _DCPMPI.VBuffer(gathered, widths), st.comm)
        planned = _dcp_stage(st, "rebalance layout planning") do
            _dcp_balanced_layout(gathered, ranks, width)
        end
        layout = _dcp_agree(st.comm, "rebalance layout", planned)
        loads = _dcp_stage(st, "rebalance layout admission") do
            _dcp_check_layout(layout, n, ranks, width)
            _dcp_rebalance_loads(gathered, previous, layout)
        end
        cell_bytes = _DCP_CELL_HOST_BYTES * BigInt(length(saved.fields.rho))
        download = _dcp_host_particle_bytes(saved.species) + cell_bytes
        occupancy = sizeof(Int64) * BigInt(length(local_counts))
        function receipt(changed, exchange, upload)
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
        # Every rank holds the same occupancy and agreed layouts, so this
        # decision is collective.
        loads.adopt || return receipt(false, occupancy, BigInt(0))

        fields, species = _dcp_stage(st, "rebalance candidate allocation") do
            lower, upper = _dcp_layout_bounds(layout, st.rank)
            count = upper - lower + 1
            candidate =
                (rho = Vector{Float64}(undef, count), Ex = Vector{Float64}(undef, count))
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
        field_bytes = _DCP_CELL_HOST_BYTES * BigInt(field_sent)
        record_bytes = _DCP_WORDS * sizeof(UInt64) * BigInt(routed)
        exchange = occupancy + field_bytes + record_bytes
        owned_bytes = _DCP_CELL_HOST_BYTES * BigInt(length(fields.rho))
        upload = _dcp_host_particle_bytes(species) + owned_bytes + sizeof(Int64) * BigInt(ranks)
        state = (; fields, species, transfer = (0, 0), winding = st.winding)
        _dcp_restore!(st, state, phase, layout)
        receipt(true, exchange, upload)
    end
end
