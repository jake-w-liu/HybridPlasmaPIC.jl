# The plasmas of material_yee_walls.jl on several MPI ranks. After every step each rank compares
# its fields, charges and particles with a serial run, which must agree in every bit. A serial
# model then continues from the file of the ranks. The times are those of the slowest rank, and
# the serial run is timed while the other ranks wait.
#
#   mpiexec -n RANKS julia --project=. benchmark/material_yee_ranks.jl NAME...
#
# The names are those of material_yee_walls.jl. At most eight ranks fit into the box.
using MPI
MPI.Init()
include("material_yee_walls.jl")

const COMM = MPI.COMM_WORLD
const RANK, RANKS = MPI.Comm_rank(COMM), MPI.Comm_size(COMM)
const RANK_STEP, RANK_STEPS = 1 / 32, 16

# Rows of the identifier, tag, weight, place and velocity of each particle.
particle_rows(ps) = Dict(
    ps.id[i] =>
        (ps.tag[i], ps.weight[i], map(x -> x[i], ps.x)..., map(v -> v[i], ps.v)...) for
    i in eachindex(ps.id)
)

function compare(step, model, serial)
    part, whole = material_yee_snapshot(model), material_yee_snapshot(serial)
    for name in (:time, :step, :charge, :surface, :current)
        same = isequal(getproperty(part, name), getproperty(whole, name))
        require(same, "rank $RANK differs from the serial run in step $step: $name")
    end
    same = isequal((part.fields.E, part.fields.B), (whole.fields.E, whole.fields.B))
    require(same, "rank $RANK differs from the serial run in step $step: fields")
    for (mine, everyone) in zip(part.species, whole.species)
        known = particle_rows(everyone)
        same = all(isequal(row, get(known, id, nothing)) for (id, row) in particle_rows(mine))
        require(same, "rank $RANK differs from the serial run in step $step: particles")
        total = MPI.Allreduce(length(mine.id), +, COMM)
        require(total == length(everyone.id), "the ranks hold $total particles in step $step")
    end
    return nothing
end

function run_ranks(name)
    D, collecting, relativistic = RUNS[name]
    serial = build(D, collecting, relativistic, RANK_STEP)
    model = distributed_material_yee_pic(build(D, collecting, relativistic, RANK_STEP); comm = COMM)
    compare(0, model, serial)
    alone, together = Float64[], Float64[]
    for step = 1:RANK_STEPS
        # Every rank needs the serial result, but only the first one measures it alone.
        RANK == 0 && push!(alone, @elapsed step!(serial))
        MPI.Barrier(COMM)
        RANK == 0 || step!(serial)
        MPI.Barrier(COMM)
        seconds = @elapsed step!(model)
        push!(together, MPI.Allreduce(seconds, max, COMM))
        compare(step, model, serial)
    end
    path = joinpath(MPI.bcast(RANK == 0 ? mktempdir() : "", COMM), "ranks")
    save_checkpoint(path, model)
    if RANK == 0
        again = load_checkpoint!(build(D, collecting, relativistic, RANK_STEP), path)
        foreach(step!, (again, serial))
        a, b = material_yee_snapshot(again), material_yee_snapshot(serial)
        same = isequal((a.fields.E, a.fields.B, a.charge), (b.fields.E, b.fields.B, b.charge))
        require(same, "a serial run differs after it continues from the file of the ranks")
        # The first step compiles.
        middle(times) = 1e3 * sort(times[2:end])[end÷2]
        @printf("%s on %d ranks: every bit agrees", name, RANKS)
        @printf("  serial %.1f ms  ranks %.1f ms per step\n", middle(alone), middle(together))
        flush(stdout)
    end
    MPI.Barrier(COMM)
    return nothing
end

foreach(run_ranks, isempty(ARGS) ? keys(RUNS) : Symbol.(ARGS))
