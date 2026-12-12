const _ACTIVE_FOURIER_CONTEXT = "Active distributed Fourier grid"

function _active_fourier_process_grid(nranks, n, requested)
    # For the canonical complex FFT, each axis keeps its original length.
    limits = (min(n[1], n[2]), min(n[2], n[3]))
    if requested !== nothing
        dims = _checked_fft_process_grid(requested)
        dims[1] <= div(nranks, dims[2]) ||
            throw(ArgumentError("active Fourier process_grid needs more than $nranks parent ranks"))
        return _fft_process_grid(dims[1] * dims[2], limits, dims)
    end

    # In any rectangle of area at most nranks one side is at most sqrt(nranks).
    # For each such side and orientation, use the largest permitted other side.
    largest = 1
    for side = 1:min(isqrt(nranks), max(limits...))
        other = div(nranks, side)
        if side <= limits[1]
            largest = max(largest, side * min(other, limits[2]))
        end
        if side <= limits[2]
            largest = max(largest, side * min(other, limits[1]))
        end
        largest == nranks && break
    end
    return _fft_process_grid(largest, limits, nothing)
end

# The operation may perform collectives. Agree on its status only after the
# operation (or its recoverable failure) reaches the parent boundary.
function _active_fourier_boundary(f, comm, phase)
    result = try
        f()
    catch err
        return HybridPlasmaPIC._mpi_collective_stage(comm, _ACTIVE_FOURIER_CONTEXT, phase) do
            throw(err)
        end
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, _ACTIVE_FOURIER_CONTEXT, phase) do
        result
    end
end

"""
    with_active_distributed_fourier_grid(f, n, L; comm=MPI.COMM_WORLD, process_grid=nothing)

Call `f(grid, placement)` once on every parent rank, using the largest fitting
process grid by default. With `process_grid=(p,q)`, use that fitting orientation
and exactly `p*q` parent ranks. Active ranks are the lowest-numbered parent
ranks. Other ranks receive `grid = nothing`, `active_rank = nothing`,
`active_comm = nothing`, and three empty ranges in `placement.owned`.

`placement` also gives the zero-based `parent_rank`, `parent_size`,
`active_count`, and `process_grid`. Active ranks receive the ordinary
`distributed_fourier_grid` and its exact physical ownership ranges. Run all
grid or solver collectives in the same order on every active rank. If the
callback uses the parent communicator, every parent rank must participate in
those calls in the same order. A recoverable callback failure is reported
after every parent rank reaches the callback boundary.

The grid, its fields and dependent solvers, and `active_comm` are valid only
inside `f`. Finish their operations before returning. The wrapper frees its
active communicator and Cartesian topology on exit and returns the rank-local
callback result. The parent communicator belongs to the caller.
"""
function HybridPlasmaPIC.with_active_distributed_fourier_grid(
    f,
    n,
    L;
    comm = MPI.COMM_WORLD,
    process_grid = nothing,
)
    HybridPlasmaPIC.ensure_mpi_initialized!()
    parent_size = Int(MPI.Comm_size(comm))
    nn, lengths, dims = _agree_configuration(comm, _ACTIVE_FOURIER_CONTEXT) do
        nn, lengths = _checked_fourier_configuration(n, L)
        nn, lengths, _active_fourier_process_grid(parent_size, nn, process_grid)
    end
    parent_rank = Int(MPI.Comm_rank(comm))
    active_count = dims[1] * dims[2]
    active = parent_rank < active_count
    workers = MPI.Comm_split(comm, active ? 0 : nothing, parent_rank)
    cart = MPI.COMM_NULL
    topology = nothing
    try
        grid = _active_fourier_boundary(comm, "workspace construction") do
            active || return nothing
            cart = MPI.Cart_create(workers, dims; reorder = false)
            topology = PencilArrays.MPITopology{2}(cart)
            _build_distributed_fourier_grid(nn, lengths, workers, dims; topology)
        end
        placement = HybridPlasmaPIC._mpi_collective_stage(
            comm,
            _ACTIVE_FOURIER_CONTEXT,
            "local ownership description",
        ) do
            owned = if active
                PencilArrays.range_local(
                    PencilArrays.pencil(grid.physical),
                    PencilArrays.LogicalOrder(),
                )
            else
                (1:0, 1:0, 1:0)
            end
            local_placement = (
                parent_rank = parent_rank,
                parent_size = parent_size,
                active_rank = active ? parent_rank : nothing,
                active_count = active_count,
                process_grid = dims,
                active_comm = active ? workers : nothing,
                owned = owned,
            )
            applicable(f, grid, local_placement) || throw(
                ArgumentError("active Fourier callback must accept the grid and rank placement"),
            )
            local_placement
        end
        return _active_fourier_boundary(comm, "callback") do
            f(grid, placement)
        end
    finally
        if active
            # Every active rank releases its dimension, Cartesian, then split handles.
            # MPI.jl's explicit free sets it to COMM_NULL for its later finalizer.
            topology === nothing || foreach(MPI.free, topology.subcomms)
            MPI.free(cart)
            MPI.free(workers)
        end
    end
end
