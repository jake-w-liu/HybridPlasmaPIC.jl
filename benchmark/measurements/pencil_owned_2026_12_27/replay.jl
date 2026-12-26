# Read the parent and candidate files in fresh processes. Use either two
# ranks on the original layout or four on a different physical partition.
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, SHA
ensure_mpi_initialized!()
const P = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
const COMM = MPI.COMM_WORLD
const RANK = MPI.Comm_rank(COMM)
const RANKS = MPI.Comm_size(COMM)
RANKS in (2, 4) || error("Use two or four ranks")
const GRID = distributed_fourier_grid(
    (8, 24, 8),
    (8.0, 24.0, 8.0);
    process_grid = RANKS == 2 ? (2, 1) : (1, 4),
)

function resume(label, shape, scatter)
    ions = [ParticleSet{3,Float64}(0; q = 1, m = 1)]
    model =
        distributed_hybrid(GRID, ions, HybridModel(IsothermalElectrons(0.0); nfloor = 1 / 4); shape)
    root = joinpath(ARGS[1], "$label-$shape-$scatter")
    return load_mpi_checkpoint!(model, root; repartition = RANKS == 4)
end

function check_signature(model, steps)
    io = IOBuffer()
    for ps in model.owners, a in (ps.x..., ps.v..., ps.id, ps.weight, ps.tag)
        write(io, a)
    end
    for a in P._pencil_hybrid_field_arrays(model.fields)
        write(io, parent(a))
    end
    name = steps == 1 ? "initial_digest" : "continuation"
    sample = string(name, " = \"", bytes2hex(sha256(take!(io))), "\"")
    return all(ARGS[2:3]) do label
        occursin(sample, read(joinpath(ARGS[1], "$label.$RANK.txt"), String))
    end
end

function compare(a, b, expected, elapsed, steps)
    physical(m) = map(parent, P._pencil_hybrid_field_arrays(m.fields))
    markers(ps) = (ps.x..., ps.v..., ps.id, ps.weight, ps.tag, ps.q, ps.m)
    phase(m) = (m.initialized[], m.primed[], m.last_dt[], m.time[], m.step[])
    valid =
        isequal(physical(a), physical(b)) &&
        isequal(markers(only(a.owners)), markers(only(b.owners))) &&
        phase(a) == phase(b) == (true, true, steps == 1 ? 1.0 : 0.5, elapsed, steps)
    RANKS == 2 && (valid &= check_signature(a, steps))
    # Each writer issued a separate range of consecutive IDs. Count each
    # one after restore and after another migration, outside the timed calls.
    ps = only(a.owners)
    left = expected == 1536 ? 768 : 794
    sizes = (left, expected - left)
    seen = zeros(Int, expected)
    for i in eachindex(ps.id)
        owner, j = divrem(Int(ps.id[i]) - 1, 100000)
        if owner in (0, 1) && j < sizes[owner+1]
            seen[left*owner+j+1] += 1
            valid &= ps.weight[i] == (j < 768 ? 1.0 : 0.125)
        else
            valid = false
        end
    end
    @assert MPI.Allreduce(Int(valid), min, COMM) == 1
    MPI.Allreduce!(seen, +, COMM)
    @assert all(isone, seen)
end

for (shape, scatter) in ((CIC(), false), (CIC(), true), (TSC(), true), (PCS(), true))
    a, b = map(label -> resume(label, shape, scatter), ARGS[2:3])
    expected = 8 * 24 * 8 + (scatter ? 50 : 0)
    compare(a, b, expected, 1.0, 1)
    for m in (a, b)
        step!(m, m.owners, 0.5)
    end
    compare(a, b, expected, 1.5, 2)
    RANK == 0 &&
        println((ranks = RANKS, shape = shape, scatter = scatter, count = expected, continued = 2))
end
MPI.Barrier(COMM)
