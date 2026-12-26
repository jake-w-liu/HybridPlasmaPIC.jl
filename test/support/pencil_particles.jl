# Particles that are divided between ranks. The test of a distributed particle model includes this
# file after `pencil_fields.jl`. It starts the model and its serial counterpart, which has tests of
# its own, from the same particles and compares them after some steps.
using Random

const N, LENGTHS = (6, 5, 4), (3.1, 5.3, 7.7)
const CELLS = FourierGrid(N, LENGTHS)
pencils(; options...) = distributed_fourier_grid(N, LENGTHS; options...)

"""
    population(count; q, m, seed = count)

Return random particles, which are the same on every rank. No component of a velocity exceeds
one. The first particle starts near a corner of the box and leaves through it at once.
"""
function population(count; q, m, seed = count)
    rng, ps = Xoshiro(seed), ParticleSet{3,Float64}(count; q, m)
    for (x, v, side) in zip(ps.x, ps.v, LENGTHS)
        x .= side .* rand(rng, count)
        v .= 2 .* rand(rng, count) .- 1
        x[1], v[1] = 1e-3, -1
    end
    ps.weight .= rand(rng, count)
    ps.tag .= rand(rng, UInt32(0):UInt32(9), count)
    return ps
end

"""
    share(species, ranks = 4)

Return the particles that this rank starts with. These are every fourth one, wherever it is, so
most of them must move to another rank.
"""
share(species, ranks = 4) =
    [HybridPlasmaPIC._subset_particles(ps, RANK+1:ranks:nparticles(ps)) for ps in species]
without_particles(species) = [ParticleSet{3,Float64}(0; ps.q, ps.m) for ps in species]

"""
    crowd()

Return three particles near one corner of the box. If each of the two divided axes has two parts,
they all start on rank 0. The first one leaves to rank 3 at once, and the ranks 1 and 2 stay empty.
"""
function crowd()
    ps = population(3; q = 1, m = 1)
    foreach(x -> x[2:3] .= 1 / 2, ps.x)
    return [ps]
end
const CROWD = ((3, 0, 0, 0), (2, 0, 0, 1)) # The particles of each rank before and after a step.

columns(ps) = (ps.x..., ps.v..., ps.weight, ps.tag)

"""
    together(owners, species)

Return the particles of all ranks in the order of the serial `species`. A lost particle has no
weight, the values of a repeated one are added, and those of an unknown one count for the first.
"""
function together(owners, species)
    return map(owners, species) do part, serial
        sorted, places = deepcopy(serial), something.(indexin(part.id, serial.id), 1)
        foreach(columns(part), columns(sorted)) do mine, whole
            fill!(whole, 0)
            foreach((place, value) -> whole[place] += value, places, mine)
            MPI.Allreduce!(whole, +, MPI.COMM_WORLD)
        end
        sorted
    end
end

"Return the largest difference between the particles of all ranks and those of a serial model."
function particle_error(owners, species)
    errors = map(together(owners, species), species) do mine, serial
        maximum(map((a, b) -> maximum(abs, Float64.(a) - b), columns(mine), columns(serial)))
    end
    return maximum(errors)
end

"""
    check_manifest(model, message => change, ...)

The first file of a checkpoint describes the state for all ranks. Each `change` of its record
must keep the model from reading the files of its own checkpoint.
"""
function check_manifest(model, cases...)
    in_directory() do directory
        path = save_mpi_checkpoint(directory, model)
        # Only the writer needs a backup. On Windows another rank can
        # still have the manifest open when rank zero starts rewriting it.
        intact = RANK == 0 ? read(path) : nothing
        for (message, change) in cases
            RANK == 0 && change_manifest(change, path)
            MPI.Barrier(MPI.COMM_WORLD)
            @test_throws message load_mpi_checkpoint!(model, directory)
            MPI.Barrier(MPI.COMM_WORLD)
            RANK == 0 && write(path, intact)
            MPI.Barrier(MPI.COMM_WORLD)
        end
        @test load_mpi_checkpoint!(model, directory) === model
    end
    return nothing
end

"Return the largest difference between fields and global arrays as a part of the largest value."
field_error(arrays, fields) =
    maximum(largest_error.(arrays, fields)) / maximum(a -> maximum(abs, a), arrays)
