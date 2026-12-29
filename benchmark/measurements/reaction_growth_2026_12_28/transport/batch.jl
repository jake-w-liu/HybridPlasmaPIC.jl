# Run as its own module in the MPI test harness.
using HybridPlasmaPIC, MPI, Test, LinearAlgebra
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert startswith(pathof(HybridPlasmaPIC), pwd())
const sequence = Ref(0)

function timed_migrations!(batch, line, ctx)
    return map(p -> mpi_migrate_particles!(p, line, ctx), batch)
end

function handoff!(part, line, ctx, ps, source)
    sequence[] += 1
    comm = ctx.comm
    local_rank = ctx.logical_rank
    groups = MPI.Comm_size(comm)
    dest(x) = floor(Int, groups * x) + 1
    kept = findall(x -> dest(x) == local_rank, ps.x[1])
    ref = sort(kept; by = i -> ps.id[i])
    moved = count(x -> dest(x) != source, ps.x[1])
    sent = local_rank == source ? moved : 0
    received = local_rank == source ? 0 : length(ref)
    columns(p) = (p.id, p.tag, p.weight, p.x..., p.v...)
    payload = moved * sum(a -> sizeof(eltype(a)), columns(ps))
    n = 16
    for block = 0:9
        batch = [deepcopy(part) for _ = 1:n]
        MPI.Barrier(comm)
        result = @timed timed_migrations!(batch, line, ctx)
        time = MPI.Allreduce(result.time, max, comm) / n
        bytes = MPI.Allreduce(result.bytes, +, comm) / n
        gc = MPI.Allreduce(result.gctime, max, comm) / n
        peak = MPI.Allreduce(Int(Sys.maxrss()), max, comm)
        if local_rank == 1
            println(
                join(
                    ("sample", groups, sequence[], block, moved, payload, time, bytes, gc, peak),
                    ',',
                ),
            )
        end
        for (p, report) in zip(batch, result.value)
            @test report == (; moved, lost = 0, sent, received)
            order = sortperm(p.id)
            @test all(isequal(x[order], y[ref]) for (x, y) in zip(columns(p), columns(ps)))
        end
        if block == 1
            println((;
                groups,
                call = sequence[],
                local_rank,
                source,
                sent,
                received,
                moved,
                payload,
            ))
        end
    end
    flush(stdout)
    return mpi_migrate_particles!(part, line, ctx)
end

# Keep all the original assertions, including the two restart paths.
const entry =
    joinpath(pwd(), "benchmark", "measurements", "ionization_history_2026_12_27", "migration.jl")
const body = read(entry, String)
const target_call = "report = mpi_migrate_particles!(part, LINE, CTX)"
@assert count(target_call, body) == 1
Base.include_string(
    @__MODULE__,
    replace(body, target_call => "report = handoff!(part, LINE, CTX, ps, source)"),
    entry,
)
@test sequence[] == 12
