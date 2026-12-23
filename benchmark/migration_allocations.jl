# Bytes and allocations of one migration on two ranks, compared with an older revision, which
# must produce the same particles.
#
#   mpiexec -n 2 julia --project=. benchmark/migration_allocations.jl BASELINE
#
# The baseline is commit 89657ff2.
using HybridPlasmaPIC
import MPI

const BASE = realpath(only(ARGS))
# Packages that only older revisions load come from the environment that shared_environment.jl
# prepares in the baseline.
push!(LOAD_PATH, BASE)
const BEFORE = "89657ff2f604ac49aa7a466cff69df1c862a4a21"
readchomp(`git -C $BASE rev-parse HEAD`) == BEFORE || error("Wrong migration baseline")
run(`git -C $BASE diff --exit-code --quiet HEAD -- src`)
module MigrationBaseline
include(joinpath(Main.BASE, "src", "HybridPlasmaPIC.jl"))
end

function fixture(h, ::Type{T}, rank, n, stride) where {T}
    ps = h.ParticleSet{3,T}(n)
    for i = 1:n
        # Only x is partitioned. Exercising y and z wraps protects the
        # detached source arrays during both retained and outbound gathers.
        target = iszero(i % stride) ? 3 - rank : rank
        ps.x[1][i] = (2target - 1) / 4
        ps.x[2][i], ps.x[3][i] = -0.125, 1.625
        ps.id[i] = i + (rank - 1) * n
        ps.tag[i] = i
        ps.v[1][i], ps.v[2][i], ps.v[3][i] = rank, -i, i
    end
    return ps
end

function sample(h, T, n, stride)
    g = h.FourierGrid((4, 4, 4), (one(T), one(T), one(T)))
    ctx = h.create_cartesian_communicator(h.LogicalRankLayout((2, 1, 1)))
    try
        ps = fixture(h, T, ctx.logical_rank, n, stride)
        t = @timed h.mpi_migrate_particles!(ps, g, ctx)
        data = (ps.x, ps.v, ps.weight, ps.id, ps.tag, t.value)
        return (; data, t.bytes, allocations = Base.gc_alloc_count(t.gcstats))
    finally
        h.free_mpi_communicator!(ctx)
    end
end

cost(r) = (r.bytes, r.allocations)
ensure_mpi_initialized!()
world = MPI.COMM_WORLD
MPI.Comm_size(world) == 2 || error("Migration comparison requires exactly two ranks")
for T in (Float32, Float64), stride in (8, 1)
    old, new = MigrationBaseline.HybridPlasmaPIC, HybridPlasmaPIC
    sample(old, T, 16, stride)
    sample(new, T, 16, stride)
    n = 32768
    # Now and then a sample of either revision holds 10,120 further allocations, so take the
    # smallest of three.
    before, after = map((old, new)) do h
        return argmin(cost, [sample(h, T, n, stride) for _ = 1:3])
    end
    same = isequal(before.data, after.data) && last(after.data).moved == 2 * (n ÷ stride)
    smaller = after.bytes < before.bytes && after.allocations < before.allocations
    result = (; T, n, stride, before = cost(before), after = cost(after), same, smaller)
    results = MPI.gather(result, world)
    foreach(println, something(results, ())) # Only rank 0 receives them.
    flush(stdout)
    MPI.Allreduce(Int(same && smaller), min, world) == 1 || error("Migration comparison failed")
end
