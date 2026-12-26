# Included by pencil_family_steps.jl for `layouts NAME` and `weak NAME`. Use 2, 4 or 8 ranks.
# Compare the two-sided Philox split on a fixed 16³ grid and at 8³ cells per rank.
# All cases use the same cell width, number of markers per cell and represented intervals.
# Measure all services on the original communicator. Cross-rank replay is an untimed check.

const PENCIL = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
const TRANSFER = (
    electrostatic = repartition_espic!,
    electromagnetic = repartition_empic!,
    hybrid = repartition_hybrid!,
)

# Each rank generates one z slab. Its global lattice ordinals are contiguous because x
# varies fastest. Seed by slab and species so extending the box leaves earlier slabs intact.
function slab_plasma(grid, recipe)
    comm = grid.fft.comm
    slab, ranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    nx, ny, nz = grid.n
    nz % ranks == 0 || error("weak scaling requires whole z slabs")
    depth = grid.L[3] / ranks
    lo = (0.0, 0.0, slab * depth)
    hi = (grid.L[1], grid.L[2], (slab + 1) * depth)
    return map(enumerate(recipe)) do (s, (q, m, per_cell))
        shape = (per_cell * nx, ny, nz ÷ ranks)
        count = prod(shape)
        ps = ParticleSet{3,Float64}(count; q, m)
        load_lattice!(ps, lo, hi, shape)
        rng = Xoshiro(length(recipe) * slab + s)
        foreach(v -> v .= randn(rng, count) ./ 4sqrt(m), ps.v)
        ps.weight .= prod(grid.dx) / per_cell
        assign_global_particle_ids!(ps, slab * count + 1; species = s)
    end
end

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

# A marker may cross a pencil boundary. Only the global count of each species is fixed.
function marker_loads(model, recipe, comm)
    MPI.Allreduce(Int(length(model.species) == length(recipe)), min, comm) == 1 ||
        error("wrong number of species")
    totals = zeros(Int, MPI.Comm_size(comm))
    for (s, (_, _, per_cell)) in enumerate(recipe)
        counts = MPI.Allgather(nparticles(model.species[s]), comm)
        sum(counts) == prod(model.g.n) * per_cell || error("incorrect count in species $s")
        totals .+= counts
    end
    return totals
end

# The fixture tags each marker with its original one-based index within the species.
# Derive counts and charge from the input deck, independently of either transfer. These
# boxes, weights and charges are small dyadic numbers, so even the charge sum is exact.
function check_population(model, recipe, comm)
    loads = marker_loads(model, recipe, comm)
    ranks = Int(MPI.Comm_size(comm))
    volume = prod(model.g.L)
    for (s, (q, m, per_cell)) in enumerate(recipe)
        ps = model.species[s]
        n = prod(model.g.n) * per_cell
        valid = (ps.q, ps.m) == (q, m) && all(==(volume / n), ps.weight)
        for i in eachindex(ps.id)
            j = Int(ps.tag[i])
            valid = valid && 1 <= j <= n && ps.id[i] == global_particle_id(j; species = s)
        end
        MPI.Allreduce(Int(valid), min, comm) == 1 ||
            error("wrong ID, tag, weight, mass or charge in species $s")
        MPI.Allreduce(ps.q * sum(ps.weight), +, comm) == q * volume ||
            error("incorrect represented charge in species $s")
        # Count every ID once. Check one slab at a time to bound per-rank storage.
        seen = zeros(Int, cld(n, ranks))
        for offset = 0:length(seen):(n-1)
            fill!(seen, 0)
            for tag in ps.tag
                j = Int(tag) - offset
                1 <= j <= length(seen) && (seen[j] += 1)
            end
            MPI.Allreduce!(seen, +, comm)
            all(isone, view(seen, 1:min(n - offset, length(seen)))) ||
                error("lost or repeated ID in species $s")
        end
    end
    return loads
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

# Read actual local populations independently of the planner's predicted counts.
function check_balance(plan, source, moved, recipe, comm)
    ranks = Int(MPI.Comm_size(comm))
    before = check_population(source, recipe, comm)
    after = check_population(moved, recipe, comm)
    plan.previous_process_grid == (ranks, 1) && plan.process_grid == (1, ranks) ||
        error("unexpected pencil choice for the compressed y load")
    sum(before) == sum(after) == plan.total_markers &&
        maximum(before) == plan.previous_max_markers &&
        maximum(after) == plan.max_markers < plan.previous_max_markers ||
        error("predicted and measured loads differ: $plan, $before, $after")
    return (; before, after)
end

# The preceding half step warmed both paths. Time the same subsequent intervals on both
# layouts, alternating which one runs first. Keep the slowest rank of every trial in the log.
function paired_steps(name, source, moved, loaded, report, recipe, comm)
    trial(m) = observe(() -> step!(m, m.species, STEP), comm; samples = 1, warmup = false)
    loads() = (
        before = marker_loads(source, recipe, comm),
        after = marker_loads(moved, recipe, comm),
    )
    boundaries = [loads()]
    rows = map(1:SAMPLES) do i
        row = isodd(i) ? (trial(source), trial(moved)) : reverse((trial(moved), trial(source)))
        push!(boundaries, loads())
        row
    end
    function summary(samples)
        ms = sort!(getproperty.(samples, :ms))[(end+1)÷2]
        return (; ms, samples)
    end
    # init! ran once for warm-up and once per sample. One accepted interval was half length.
    count = 1 + SAMPLES + 1 + SAMPLES
    time = (count - 0.5) * STEP
    for m in (source, moved)
        valid =
            m.collision_seed == RATES.collision_seed &&
            m.stream_policy === :philox4x32_10_cell_channel_counter_v1 &&
            m.collision_epoch == SAMPLES &&
            m.source_count == count &&
            m.source_time == time
        MPI.Allreduce(Int(valid), min, comm) == 1 || error("incorrect Philox stream or phase")
        check_population(m, recipe, comm)
    end
    TRANSFER[name](loaded, source)
    check_population(loaded, recipe, comm)
    delta = compare_layouts(name, loaded, moved, comm)
    diagnostics = observe(() -> report(moved, moved.species), comm; samples = SAMPLES)
    peaks = MPI.Allgather(Int(Sys.maxrss()), comm)
    return (;
        before = summary(first.(rows)),
        after = summary(last.(rows)),
        boundaries,
        count,
        time,
        delta,
        diagnostics,
        peaks,
    )
end

function measure_layout(name, build, split, comm, scale; paired = false)
    ranks, rank = Int(MPI.Comm_size(comm)), Int(MPI.Comm_rank(comm))
    cells = scale === :strong ? N : (8, 8, 8ranks)
    recipe = name === :hybrid ? ION_PLASMA : ELECTRON_PLASMA
    function setup(group, process_grid; initial = false)
        grid = distributed_fourier_grid(cells, cells ./ 2; comm = group, process_grid)
        if paired
            species =
                initial ? slab_plasma(grid, recipe) :
                [ParticleSet{3,Float64}(0; q, m) for (q, m, _) in recipe]
            return build(group, split; grid, species, step_policy = :variable)
        end
        return build(group, split; grid, step_policy = :variable)
    end
    MPI.Barrier(comm)
    first_build = @timed setup(comm, (ranks, 1); initial = true)
    source, report = first_build.value
    ms, kb = MPI.Allreduce([first_build.time * 1e3, first_build.bytes / 1e3], max, comm)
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
    loads = check_balance(plan, source, moved, recipe, comm)
    check_population(loaded, recipe, comm)
    compare_layouts(name, moved, loaded, comm; exact = true)
    all(>(0), traffic) || error("expected remote particles and fields")

    # Resume on half the ranks, then restore the advanced generation on the new grid.
    # The two-rank row instead uses both ranks, with the pencils turned from y to z.
    relay = max(2, ranks ÷ 2)
    group = MPI.Comm_split(comm, rank < relay ? 0 : nothing, rank)
    advance!(m) = step!(m, m.species, STEP / 2)
    try
        if rank < relay
            try
                middle, _ = setup(group, (1, relay))
                load_mpi_checkpoint!(middle, original; repartition = true)
                check_population(middle, recipe, group)
                advance!(middle)
                save_mpi_checkpoint(later, middle)
            finally
                MPI.free(group)
            end
        end
    catch err
        # Tell the idle ranks about a rejected restart before they try to open its files.
        HybridPlasmaPIC._mpi_report_failure(err, comm)
        rethrow()
    end
    HybridPlasmaPIC._mpi_require_success(comm, "Pencil layout benchmark", "restart")
    load_mpi_checkpoint!(loaded, later; repartition = true)
    advance!(moved)
    check_population(loaded, recipe, comm)
    replay_error = compare_layouts(name, loaded, moved, comm)
    advance!(source)
    transfer!(loaded, source)
    check_population(loaded, recipe, comm)
    live_error = compare_layouts(name, loaded, moved, comm)
    comparison = paired ? paired_steps(name, source, moved, loaded, report, recipe, comm) : nothing
    show_row(
        comm;
        name,
        split,
        scale,
        cells,
        ranks,
        relay,
        plan,
        loads,
        construction = (; ms, kb),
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
        comparison,
    )
    rank == 0 && rm(root; recursive = true)
    return nothing
end

function measure_layouts(name; paired = false)
    ranks = MPI.Comm_size(MPI.COMM_WORLD)
    ranks in (2, 4, 8) || error("layouts requires 2, 4 or 8 ranks")
    _, build, splits = only(row for row in FAMILIES if first(row) == name)
    if paired
        return measure_layout(name, build, last(splits), MPI.COMM_WORLD, :weak; paired)
    end
    for_rank_counts() do comm
        MPI.Comm_size(comm) == 1 && return
        for scale in (:strong, :weak)
            measure_layout(name, build, last(splits), comm, scale)
        end
    end
end
