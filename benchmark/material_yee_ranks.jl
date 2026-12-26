# The plasmas of material_yee_walls.jl on MPI particle slabs. Every snapshot, including the
# order and ownership of markers, and every common diagnostic must match the serial result
# bit for bit. Continue a raw checkpoint on the CPU and on half the ranks, then bring the
# archive of that smaller group back to the original ranks. A birth occurs during the relay.
#
#   mpiexec -n RANKS julia --project=. benchmark/material_yee_ranks.jl NAME...
#   mpiexec -n 8 julia --project=. benchmark/material_yee_ranks.jl layouts NAME...
#
# The names are those of material_yee_walls.jl. With layouts, the same launch measures 2, 4
# and 8 ranks. Otherwise use all ranks, at most eight. Times and memory are observations.
using MPI
MPI.Init()
include("material_yee_walls.jl")

const RANK_STEP, RANK_STEPS = 1 / 32, 16

# All active ranks use the new communicator, including the ones doing file I/O.
# Reversing the order also changes which process writes the global file.
function on_ranks(f, parent, count)
    rank = MPI.Comm_rank(parent)
    group = MPI.Comm_split(parent, rank < count ? 0 : nothing, -rank)
    HybridPlasmaPIC._mpi_collective_stage(parent, "material Yee benchmark", "rank change") do
        rank < count || return
        f(group)
        MPI.free(group)
    end
    return nothing
end

# The first cell of slab k begins at plane ceil(k * cells / ranks). A marker
# exactly on the internal cut goes right. The final slab owns the far wall.
function owns(x, rank, ranks)
    cut(k) = cld(k * CELLS, ranks) * (LENGTH / CELLS)
    return cut(rank) <= x && (x < cut(rank + 1) || (rank == ranks - 1 && x == LENGTH))
end

function agree(comm, condition, message)
    ranks = MPI.Comm_size(comm)
    failed = MPI.Allreduce(condition ? ranks : MPI.Comm_rank(comm), min, comm)
    require(failed == ranks, "rank $failed of $ranks: $message")
end

function compare(comm, model, serial)
    rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    part, whole = material_yee_snapshot(model), material_yee_snapshot(serial)
    owned, known = material_yee_diagnostics(model), material_yee_diagnostics(serial)
    expected = state_values(whole, x -> owns(x, rank, ranks))
    same =
        (part.rank, part.ranks, part.ownership) == (rank, ranks, :x_slab) &&
        all(ps -> allunique(ps.id), whole.species) &&
        isequal(state_values(part[keys(whole)]), expected)
    agree(comm, same, "fields, charges, ordered rows or ownership differ at step $(whole.step)")
    same =
        isequal(owned[keys(known)], known) &&
        owned.counts_by_rank[rank+1] == map(nparticles, part.species)
    agree(comm, same, "diagnostics differ at step $(whole.step)")
    return part, owned
end

# Count actual changes of owner. Births on this slab already belong to the
# opening inventory. Byte counts cover the migrating rows only, excluding
# the field exchange, local copies, serialization and protocol overhead.
function migration(comm, before, after, report)
    rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    origin = map(ps -> Set(ps.id), before.species)
    for e in report.events
        if e.kind === :birth && owns(e.point[1], rank, ranks)
            push!(origin[e.population], e.id)
        end
    end
    moved = bytes = 0
    for (ps, ids) in zip(after.species, origin)
        arrivals = count(id -> !(id in ids), ps.id)
        moved += arrivals
        bytes += arrivals * sum(sizeof ∘ eltype, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    return MPI.Allreduce([moved, bytes], +, comm)
end

# Record the median of the slowest rank times, and the largest allocation
# seen on any rank in any sample. Exclude warm-up operations from both.
function sample(f, comm)
    MPI.Barrier(comm)
    row = @timed f()
    return MPI.Allreduce([1e3 * row.time, Float64(row.bytes)], max, comm)
end

function cost(rows)
    ms = sort!(first.(rows))[(end+1)÷2]
    return (; ms, max_bytes = Int(maximum(last, rows)))
end

function service(f, comm)
    f()
    return cost([sample(f, comm) for _ = 1:3])
end

function run_ranks(name, comm)
    rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    D, collecting, relativistic = RUNS[name]
    fresh() = build(D, collecting, relativistic, RANK_STEP)
    start() = distributed_material_yee_pic(fresh(); comm)
    serial, model = fresh(), start()
    before, _ = compare(comm, model, serial)
    alone, together = Float64[], Vector{Float64}[]
    moved = bytes = peak_count = 0
    for _ = 1:RANK_STEPS
        # Time the serial run on the first rank while its peers wait.
        HybridPlasmaPIC._mpi_collective_stage(comm, "material Yee benchmark", "serial run") do
            rank == 0 && push!(alone, @elapsed step!(serial))
        end
        rank == 0 || step!(serial)
        push!(together, sample(() -> step!(model), comm))
        after, report = compare(comm, model, serial)
        arrivals, traffic = migration(comm, before, after, report)
        moved += arrivals
        bytes += traffic
        peak_count = max(peak_count, maximum(sum, report.counts_by_rank))
        before = after
    end
    require(ranks == 1 || moved > 0, "no particle changed rank")
    root = HybridPlasmaPIC._mpi_root_record(comm, "material Yee benchmark") do
        (; directory = mktempdir())
    end
    directory = root.directory
    path, archive = joinpath.(directory, ("ranks", "relay"))
    setup = service(start, comm)
    diagnostics = service(() -> material_yee_diagnostics(model), comm)
    save = service(() -> save_checkpoint(path, model), comm)
    restored = start()
    restore = service(() -> load_checkpoint!(restored, path), comm)
    compare(comm, restored, serial)

    # The fine steps at 1/32 emit a particle every second step.
    again = load_checkpoint!(fresh(), path)
    agree(comm, same_run(again, serial), "the serial restart differs")
    foreach(step!, (again, serial))
    agree(comm, same_run(again, serial), "the serial continuation differs")
    relay = max(1, ranks ÷ 2)
    on_ranks(comm, relay) do group
        subset = distributed_material_yee_pic(fresh(); comm = group)
        load_checkpoint!(subset, path)
        compare(group, step!(subset), serial)
        step!(subset)
        archive_run(archive, subset)
    end
    step!(serial)
    load_archive!(restored, archive)
    _, report = compare(comm, restored, serial)
    require(any(e -> e.kind === :birth, report.events), "no birth during rank change")
    foreach(step!, (serial, restored))
    compare(comm, restored, serial)

    # Process high-water marks include compilation and all preceding cases.
    peak_rss = MPI.Allreduce(Int(Sys.maxrss()), max, comm)
    HybridPlasmaPIC._mpi_collective_stage(comm, "material Yee benchmark", "report") do
        rank == 0 || return
        serial_ms = 1e3 * sort!(alone[2:end])[(end+1)÷2]
        step = cost(together[2:end])
        println((; name, ranks, relay, serial_ms, step, setup, diagnostics, save, restore))
        println((; moved, bytes, peak_count, peak_rss, file_bytes = filesize(path)))
        println("Ordered snapshots, diagnostics and continuations agree bit for bit.")
        flush(stdout)
        rm(directory; recursive = true)
    end
    return nothing
end

function main(args)
    world = MPI.COMM_WORLD
    layouts = !isempty(args) && first(args) == "layouts"
    selected = layouts ? args[2:end] : args
    names = isempty(selected) ? keys(RUNS) : Symbol.(selected)
    if layouts
        require(MPI.Comm_size(world) == 8, "layouts needs eight ranks")
        for ranks in (2, 4, 8)
            on_ranks(world, ranks) do comm
                foreach(name -> run_ranks(name, comm), names)
            end
        end
    else
        foreach(name -> run_ranks(name, world), names)
    end
    return nothing
end

main(ARGS)
