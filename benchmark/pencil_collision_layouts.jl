# Included by pencil_family_steps.jl for `layouts NAME`. Launch on 2, 4 or 8 ranks.
# Compare the two-sided Philox split on a fixed 16³ grid and at 8³ cells per rank.
# All cases use the same cell width, number of markers per cell and represented intervals.
# Measure all services on the original communicator. Cross-rank replay is an untimed check.

const PENCIL = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
const TRANSFER = (
    electrostatic = repartition_espic!,
    electromagnetic = repartition_empic!,
    hybrid = repartition_hybrid!,
)

function carried_fields(name, inner)
    name === :electrostatic && return (inner.E..., inner.rho)
    if name === :electromagnetic
        return (inner.E..., inner.B..., inner.J..., inner.rho_n, inner.rho_np1)
    end
    return PENCIL._pencil_hybrid_field_arrays(inner.fields)
end

# Each remote field sample and each migrating particle is counted once at its sender.
# These are logical payload bytes, excluding MPI and serialization overhead, the deposition
# witness and reductions. No extra communication runs inside the timed transfers.
function payload(name, source, target, comm)
    original, next = source.inner._layout, target.inner._layout
    here, there = original.by_rank[original.rank], next.by_rank[next.rank]
    overlap = prod(length, map(intersect, here, there))
    width = sum(sizeof ∘ eltype, carried_fields(name, source.inner))
    fields = width * (prod(length, here) - overlap)
    markers, bytes = 0, 0
    for ps in source.species
        moved = count(eachindex(ps.id)) do i
            PENCIL._pencil_particle_owner(ps, target.g, next, i) != next.rank
        end
        markers += moved
        bytes += moved * sum(sizeof ∘ eltype, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    rows, particles, samples = MPI.Allreduce([markers, bytes, fields], +, comm)
    return (migrants = rows, particle_bytes = particles, field_bytes = samples)
end

# The fixture tags each marker with its original one-based index within the species.
# Count the issued IDs across ranks even when the two paths under comparison agree.
function check_population(model, counts, comm)
    for (s, ps) in enumerate(model.species)
        n = counts[s]
        seen = zeros(Int, n + 1) # The last slot counts unknown IDs.
        for i in eachindex(ps.id)
            j = Int(ps.tag[i])
            valid = 1 <= j <= n && ps.id[i] == global_particle_id(j; species = s)
            slot = valid ? j : n + 1
            seen[slot] += 1
        end
        total = MPI.Allreduce(seen, +, comm)
        iszero(last(total)) && all(isone, view(total, 1:n)) ||
            error("lost, unknown or repeated ID in species $s")
    end
    return nothing
end

function array_error(a, b, exact)
    exact && return isequal(a, b) ? 0.0 : Inf
    return maximum(abs, a - b; init = 0.0)
end

# Compare on identical destination pencils after sorting the local records by stable ID.
# Every transfer must be exact. Only recomputation of a coupled step may round differently.
function layout_error(name, a, b, exact)
    phase(m) = (m.source_count, m.source_time, m.collision_epoch, m.inner.last_dt[])
    phase(a) == phase(b) || return Inf
    if exact
        clock(m) =
            name === :hybrid ? PENCIL._pencil_hybrid_saved_clock(m.inner, m) :
            PENCIL._pencil_collision_checkpoint_phase(m)
        isequal(clock(a), clock(b)) || return Inf
    end
    worst = 0.0
    for (x, y) in zip(carried_fields(name, a.inner), carried_fields(name, b.inner))
        scale = maximum(abs, parent(x))
        delta = array_error(parent(x), parent(y), exact)
        worst = max(worst, iszero(scale) ? delta : delta / scale)
    end
    for (p, q) in zip(a.species, b.species)
        i, j = sortperm(p.id), sortperm(q.id)
        allunique(p.id) && p.id[i] == q.id[j] || return Inf
        p.weight[i] == q.weight[j] && p.tag[i] == q.tag[j] || return Inf
        for (x, y) in zip((p.x..., p.v...), (q.x..., q.v...))
            worst = max(worst, array_error(x[i], y[j], exact))
        end
    end
    return worst
end

function compare_layouts(name, a, b, comm; exact = false)
    delta = layout_error(name, a, b, exact)
    worst = MPI.Allreduce(isfinite(delta) ? delta : Inf, max, comm)
    # Same accuracy contract as test/mpi/pencil_collisional_*.jl.
    worst <= (exact ? 0.0 : 1024eps()) || error("inconsistent $name continuation: $worst")
    return worst
end

function measure_layout(name, build, split, comm, scale)
    ranks, rank = Int(MPI.Comm_size(comm)), Int(MPI.Comm_rank(comm))
    cells = scale === :strong ? N : (8, 8, 8ranks)
    function setup(group, process_grid)
        grid = distributed_fourier_grid(cells, cells ./ 2; comm = group, process_grid)
        return build(group, split; grid, step_policy = :variable)
    end
    source, report = setup(comm, (ranks, 1))
    counts = MPI.Allreduce(map(nparticles, source.species), +, comm)
    # Concentrate charge in the lower half of y. In the hybrid, keep the protons uniform
    # so that the electron fluid has positive density throughout the domain.
    for (s, ps) in enumerate(source.species)
        (name !== :hybrid || s == 2) && (ps.x[2] ./= 2)
        ps.tag .= ps.id .& typemax(UInt32)
    end
    sample(f) = observe(f, comm; samples = SAMPLES)
    start = sample(() -> init!(source, source.species))
    step = sample(() -> step!(source, source.species, STEP))
    diagnostics = sample(() -> report(source, source.species))
    plan = pencil_rebalance_plan(source.g, source.species)
    plan.changed || error("the imbalanced fixture must move to another process grid")
    moved, _ = setup(comm, plan.process_grid)
    loaded, _ = setup(comm, plan.process_grid)
    traffic = payload(name, source, moved, comm)
    transfer! = TRANSFER[name]
    live = sample(() -> transfer!(moved, source))
    root = MPI.bcast(rank == 0 ? mktempdir() : nothing, comm)
    original, later = joinpath(root, "original"), joinpath(root, "later")
    save = sample(() -> save_mpi_checkpoint(original, source))
    restore = sample(() -> load_mpi_checkpoint!(loaded, original; repartition = true))
    peak_bytes = MPI.Allreduce(Int(Sys.maxrss()), max, comm)
    check_population(moved, counts, comm)
    compare_layouts(name, moved, loaded, comm; exact = true)

    # Resume on half the ranks, then restore the advanced generation on the new grid.
    # The two-rank row instead uses both ranks, with the pencils turned from y to z.
    relay = max(2, ranks ÷ 2)
    group = MPI.Comm_split(comm, rank < relay ? 0 : nothing, rank)
    advance!(m) = step!(m, m.species, STEP / 2)
    if rank < relay
        middle, _ = setup(group, (1, relay))
        load_mpi_checkpoint!(middle, original; repartition = true)
        advance!(middle)
        save_mpi_checkpoint(later, middle)
        MPI.free(group)
    end
    MPI.Barrier(comm)
    load_mpi_checkpoint!(loaded, later; repartition = true)
    advance!(moved)
    check_population(loaded, counts, comm)
    replay_error = compare_layouts(name, loaded, moved, comm)
    advance!(source)
    transfer!(loaded, source)
    live_error = compare_layouts(name, loaded, moved, comm)
    show_row(
        comm;
        name,
        split,
        scale,
        cells,
        ranks,
        relay,
        plan,
        start,
        step,
        diagnostics,
        save,
        restore,
        live,
        peak_bytes,
        traffic...,
        replay_error,
        live_error,
    )
    rank == 0 && rm(root; recursive = true)
    return nothing
end

function measure_layouts(name)
    ranks = MPI.Comm_size(MPI.COMM_WORLD)
    ranks in (2, 4, 8) || error("layouts requires 2, 4 or 8 ranks")
    _, build, splits = only(row for row in FAMILIES if first(row) == name)
    for_rank_counts() do comm
        MPI.Comm_size(comm) == 1 && return
        for scale in (:strong, :weak)
            measure_layout(name, build, last(splits), comm, scale)
        end
    end
end
