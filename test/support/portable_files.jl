# For distributed models that write one file together, which the serial model can also read.
# A test file includes this one after `using HybridPlasmaPIC, Test, Main.TestSupport`.
import MPI
using Serialization

ensure_mpi_initialized!()
const H = HybridPlasmaPIC
const RANK = mpi_comm_rank()

"Return particles from rows of a number, a weight, a position and a velocity."
function particles(dimensions, q, m, rows)
    ps = ParticleSet{dimensions,Float64}(length(rows); q, m)
    for (i, (id, weight, position, velocity)) in enumerate(rows)
        ps.id[i], ps.tag[i], ps.weight[i] = id, 100 + id, weight
        foreach((a, value) -> a[i] = value, (ps.x..., ps.v...), (position..., velocity...))
    end
    return ps
end

"List the places at which two values differ."
unlike(a, b) = differences(contents(a), contents(b))

"""
    unlike_files(model, serial)

Compare the file that all ranks write together with the file of the serial model. It holds the
complete state, with the last interval and all balances.
"""
function unlike_files(model, serial)
    return in_directory() do directory
        together, alone = joinpath.(directory, ("ranks", "serial"))
        save_checkpoint(together, model)
        RANK == 0 && save_checkpoint(alone, serial)
        MPI.Barrier(MPI.COMM_WORLD)
        return unlike(deserialize(together), deserialize(alone))
    end
end

"Call `f()` while rank 1 seems to run another operation of the model."
function occupied(f, model)
    model.busy[] = RANK == 1
    try
        return f()
    finally
        model.busy[] = false
    end
end
