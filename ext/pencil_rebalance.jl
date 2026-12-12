# A physical pencil ending at floor(n*p/P) is the first whose end
# contains cell i exactly when p >= i*P/n. Widen before multiplying.
@inline _pencil_rebalance_coordinate(i, p, n) = Int(cld(Int128(i) * p, n))

function _pencil_rebalance_candidates(ranks, n)
    limits = (min(n[2], n[1]), min(n[3], n[2]))
    return sort!(_fft_fitting_process_grids(ranks, limits))
end

function _pencil_rebalance_current_grid(layout, n)
    length(layout.partitions[1]) == 1 ||
        throw(ArgumentError("pencil rebalancing requires the first axis to be undecomposed"))
    previous = (length(layout.partitions[2]), length(layout.partitions[3]))
    for d = 2:3
        axis = layout.partitions[d]
        count = length(axis)
        for (p, range) in enumerate(axis)
            lo = fld(Int128(n[d]) * (p - 1), count) + 1
            hi = fld(Int128(n[d]) * p, count)
            first(range) == lo && last(range) == hi ||
                throw(ArgumentError("physical pencil ranges differ from the FFT block partition"))
        end
    end
    return previous
end

function _pencil_rebalance_local_loads(g, species, owned, candidates, ranks)
    count = BigInt(ranks) * length(candidates)
    HybridPlasmaPIC._check_mpi_count(count, "pencil rebalance occupancy reduction")
    loads = zeros(Int64, ranks, length(candidates))
    total = Int64(0)
    Base.require_one_based_indexing(species)
    for ps in species
        Base.require_one_based_indexing(ps.weight, ps.x...)
        markers = length(ps.weight)
        all(x -> length(x) == markers, ps.x) ||
            throw(DimensionMismatch("pencil rebalance particle positions differ in length"))
        total = Base.checked_add(total, Int64(markers))
        for i in eachindex(ps.weight)
            all(d -> _pencil_position_in_domain(ps.x[d][i], g.L[d], d, Val(:periodic)), 1:3) ||
                throw(ArgumentError("pencil rebalance requires canonical particle positions"))
            anchor = _pencil_particle_anchor(ps, g, i)
            _pencil_contains(owned, anchor) ||
                throw(ArgumentError("pencil rebalance requires particles on their anchor owners"))
            for (j, (p, q)) in enumerate(candidates)
                y = _pencil_rebalance_coordinate(anchor[2], p, g.n[2])
                z = _pencil_rebalance_coordinate(anchor[3], q, g.n[3])
                # Every marker contributes once per candidate, so the
                # checked local total bounds all the bin additions.
                @inbounds loads[y+(z-1)*p, j] += 1
            end
        end
    end
    return loads, total
end

"""
    pencil_rebalance_plan(grid, species)

Collectively count owned markers for every process grid supported by a
periodic three-dimensional distributed Fourier grid on the same ranks.
The returned `process_grid` minimizes the largest pencil marker count. It
retains the current layout on a tie and otherwise chooses the first
minimizer in lexicographic order. Results include `previous_process_grid`,
`previous_max_markers`, `max_markers`, `total_markers` and `changed`.

Pass the local populations at a completed, owned particle phase. The
planner communicates one count per candidate pencil and leaves particles,
fields and the grid untouched. Use the chosen process grid to construct a
destination for `repartition_espic!`, `repartition_empic!` or
`repartition_hybrid!`.
"""
function HybridPlasmaPIC.pencil_rebalance_plan(
    g::DistributedFourierGrid{T},
    species::AbstractVector{<:HybridPlasmaPIC.ParticleSet{3,T}},
) where {T}
    comm = g.fft.comm
    context = "Distributed pencil rebalance"
    ranks = Int(MPI.Comm_size(comm))
    previous, candidates, _, _ = _agree_configuration(comm, context) do
        layout = _pencil_particle_layout(g)
        current = _pencil_rebalance_current_grid(layout, g.n)
        candidates = _pencil_rebalance_candidates(ranks, g.n)
        current in candidates || throw(
            ArgumentError("current process grid is absent from the admissible candidates"),
        )
        return current, candidates, g.n, g.L
    end
    local_loads, local_total =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "owned marker counts") do
            owned = PencilArrays.range_local(
                PencilArrays.pencil(g.physical),
                PencilArrays.LogicalOrder(),
            )
            _pencil_rebalance_local_loads(g, species, owned, candidates, ranks)
        end
    peak_local = MPI.Allreduce(local_total, max, comm)
    if Int128(peak_local) * ranks > typemax(Int64)
        total = _pencil_exact_sum(comm, context, "marker count", "marker total", BigInt(0), +) do
            BigInt(local_total)
        end
        total <= typemax(Int64) ||
            throw(ArgumentError("pencil rebalance marker total exceeds Int64 range"))
    end
    loads = MPI.Allreduce(local_loads, +, comm)
    existing = findfirst(==(previous), candidates)::Int
    previous_max = maximum(view(loads, :, existing))
    best = existing
    peak = previous_max
    for j in eachindex(candidates)
        value = maximum(view(loads, :, j))
        if value < peak
            best, peak = j, value
        end
    end
    return (
        process_grid = candidates[best],
        previous_process_grid = previous,
        previous_max_markers = previous_max,
        max_markers = peak,
        total_markers = sum(view(loads, :, existing)),
        changed = best != existing,
    )
end
