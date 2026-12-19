# Time and allocation of the mixed Hall projection and of one magnetic RK4 advance with
# prescribed moments. One rank also measures the serial projection.
#
#   mpiexec -n RANKS julia --threads=1 --project=ENVIRONMENT \
#       benchmark/mixed_hall_projection.jl REVISION
#
# REVISION only labels the output. Times are observations without a gate. An operation that
# the projection rejects is reported as rejected, because older solvers can fail.
import MPI
using HybridPlasmaPIC, PencilArrays, PencilFFTs, Random

const GRIDS = ((9, 8), (33, 16), (65, 16), (257, 32), (17, 8, 8), (65, 16, 16))
const SAMPLES = 5

# Wall time and allocated bytes of the slowest rank, after one warm-up call.
function observe(operation, comm)
    try
        operation()
        samples = map(1:SAMPLES) do _
            MPI.Barrier(comm)
            sample = @timed operation()
            MPI.Allreduce([sample.time, Float64(sample.bytes)], max, comm)
        end
        sort!(samples; by = first)
        return (
            ms = 1e3 * samples[(end+1)÷2][1],
            range_ms = (1e3 * samples[1][1], 1e3 * samples[end][1]),
            mb = minimum(last, samples) / 1e6,
        )
    catch err
        # The gates use global values, so every rank rejects together.
        err isa HybridPlasmaPIC.MixedHallProjectionError || rethrow()
        return (; rejected = err.reason)
    end
end

function measure(n, T, revision, comm)
    root = MPI.Comm_rank(comm) == 0
    report(operation, result) = root && println((;
        revision,
        ranks = MPI.Comm_size(comm),
        cells = n,
        precision = T,
        operation,
        result...,
    ))
    L = ntuple(d -> T(d == 1 ? (n[1] - 1) / 4 : n[d] / 4), length(n))
    rng = MersenneTwister(11)
    # Noise on a uniform tangential field excites every mode.
    input = ntuple(c -> T(c == 2) .+ randn(rng, T, n) ./ T(64), 3)
    if MPI.Comm_size(comm) == 1
        op = MixedShockOperators(n, L)
        work, out = MixedHallProjectionWorkspace(op), map(similar, input)
        report(:serial_projection, observe(() -> project_mixed_field!(out, input, op, work), comm))
    end
    op = distributed_mixed_shock_operators(n, L; comm)
    vector() = ntuple(_ -> distributed_field(op), 3)
    function owned(a)
        field = distributed_field(op)
        ranges = PencilArrays.range_local(PencilArrays.pencil(field), PencilArrays.LogicalOrder())
        copyto!(parent(field), view(a, ranges...))
        return field
    end
    work, B, out = distributed_mixed_hall_projection_workspace(op), vector(), vector()
    noisy = map(owned, input)
    result = observe(() -> project_mixed_field!(B, noisy, op, work), comm)
    report(:projection, result)
    if haskey(result, :ms)
        density = fill!(distributed_field(op), one(T))
        velocity, step = vector(), distributed_mixed_hall_step_workspace(op)
        physics = HybridModel(IsothermalElectrons(T(0.5)))
        dt = T(1) / 4096
        advance() = advance_mixed_hall_field!(out, B, density, velocity, physics, op, step, dt)
        report(:rk4_advance, observe(advance, comm))
    end
    root && flush(stdout)
    return nothing
end

length(ARGS) == 1 || error("Usage: mixed_hall_projection.jl REVISION")
MPI.Init()
for n in GRIDS, T in (Float32, Float64)
    measure(n, T, only(ARGS), MPI.COMM_WORLD)
end
