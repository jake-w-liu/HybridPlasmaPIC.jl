module HybridPlasmaPICPencilFFTSExt

import HybridPlasmaPIC
import MPI
import PencilArrays
import PencilFFTs
import LinearAlgebra: ldiv!, mul!

mutable struct DistributedPencilFFTPlan{P,C}
    const plan::P
    const n::NTuple{3,Int}
    const comm::C
end

HybridPlasmaPIC.extension_dependency_module(::Val{:pencilfft}) = (PencilFFTs, PencilArrays)

function _checked_fft_shape(n::Tuple)
    length(n) == 3 ||
        throw(ArgumentError("distributed FFT requires exactly three grid sizes, got $(length(n))"))
    all(x -> x isa Integer, n) ||
        throw(ArgumentError("distributed FFT grid sizes must be integers, got $n"))
    return ntuple(d -> HybridPlasmaPIC._require_positive_intlike("n[$d]", n[d]), 3)
end

_checked_fft_shape(n) = throw(ArgumentError("distributed FFT grid sizes must be a tuple"))

_fft_process_grid_fits(grid, limits) = grid[1] <= limits[1] && grid[2] <= limits[2]

function _fft_fitting_process_grids(nranks, limits)
    candidates = NTuple{2,Int}[]
    for p = 1:isqrt(nranks)
        q, remainder = divrem(nranks, p)
        iszero(remainder) || continue
        _fft_process_grid_fits((p, q), limits) && push!(candidates, (p, q))
        p != q && _fft_process_grid_fits((q, p), limits) && push!(candidates, (q, p))
    end
    return candidates
end

function _checked_fft_process_grid(requested)
    requested isa Tuple &&
        length(requested) == 2 &&
        all(x -> x isa Integer && !(x isa Bool), requested) ||
        throw(ArgumentError("distributed FFT process_grid must be two positive integers"))
    return ntuple(2) do d
        HybridPlasmaPIC._require_positive_intlike("process_grid[$d]", requested[d])
    end
end

function _fft_process_grid(nranks, limits, requested)
    if requested !== nothing
        grid = _checked_fft_process_grid(requested)
        divrem(nranks, grid[1]) == (grid[2], 0) || throw(
            ArgumentError("distributed FFT process_grid $grid must use all $nranks MPI ranks"),
        )
        _fft_process_grid_fits(grid, limits) || throw(
            ArgumentError("distributed FFT process_grid $grid produces an empty pencil partition"),
        )
        return grid
    end

    automatic = MPI.Dims_create(nranks, (Cint(0), Cint(0)))
    preferred = (Int(automatic[1]), Int(automatic[2]))
    _fft_process_grid_fits(preferred, limits) && return preferred

    # Try both orientations of every factor pair. Keep the first topology
    # dimension as close to MPI's default as the available axes permit.
    selected = (0, 0)
    distance = nranks
    for grid in _fft_fitting_process_grids(nranks, limits)
        cost = abs(grid[1] - preferred[1])
        if cost < distance
            selected = grid
            distance = cost
        end
    end
    iszero(selected[1]) && throw(
        ArgumentError(
            "no distributed FFT process grid for $nranks MPI ranks avoids empty pencil partitions " *
            "with topology limits $limits",
        ),
    )
    return selected
end

function _checked_fft_configuration(n, transform, periodic, real_type, process_grid, comm)
    (real_type === Float32 || real_type === Float64) ||
        throw(ArgumentError("distributed FFT real_type must be Float32 or Float64"))
    periodic isa NTuple{3,Bool} ||
        throw(ArgumentError("distributed FFT periodicity must be a three-tuple of Bool values"))
    all(periodic) || throw(
        ArgumentError("distributed FFT support is currently limited to fully periodic 3-D domains"),
    )
    nn = _checked_fft_shape(n)
    transforms = if transform isa PencilFFTs.Transforms.AbstractTransform
        PencilFFTs.Transforms.expand_dims(transform, Val(3))
    elseif transform isa NTuple{3,PencilFFTs.Transforms.AbstractTransform}
        transform
    else
        throw(ArgumentError("distributed FFT requires one transform or a three-transform tuple"))
    end
    # Validate local transform metadata before any topology collective. BigInt
    # lengths avoid wrapping a real-transform output size before checking it.
    output_sizes = ntuple(3) do d
        value = PencilFFTs.Transforms.length_output(transforms[d], BigInt(nn[d]))
        HybridPlasmaPIC._require_positive_intlike("transform output size[$d]", value)
    end
    parameters = PencilFFTs.GlobalFFTParams(nn, transforms, real_type)
    data_type = PencilFFTs.input_data_type(parameters)
    for transform in transforms
        data_type = PencilFFTs.Transforms.eltype_output(transform, data_type)
    end
    # PencilFFTs moves the decomposed axes from (2,3) to (1,3), then (1,2).
    # Its backend does not support empty partitions during those transposes.
    limits = (min(nn[2], output_sizes[1]), min(nn[3], output_sizes[2]))
    topology_dims = _fft_process_grid(Int(MPI.Comm_size(comm)), limits, process_grid)
    return nn, transforms, real_type, topology_dims
end

# Return the result of `f`, which must be equal on all ranks. Every call has its own closure and
# type of result, so the code behind them is kept apart and compiled once.
@inline function _agree_configuration(f, comm, context)
    configuration, encoded =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "configuration validation") do
            value = f()
            value, _encoded_configuration(value, context)
        end
    _compare_configurations(Ref{Any}(configuration), encoded, comm, context)
    return configuration
end

@noinline function _encoded_configuration(@nospecialize(value), context)
    bytes = HybridPlasmaPIC._serialize_mpi_payload(value)
    length(bytes) <= typemax(Cint) || throw(
        ArgumentError("$(lowercase(context)) configuration exceeds the MPI message-size limit"),
    )
    return bytes
end

@noinline function _compare_configurations(configuration::Ref{Any}, encoded, comm, context)
    count = MPI.Bcast(Cint(length(encoded)), 0, comm)
    reference = MPI.Comm_rank(comm) == 0 ? encoded : Vector{UInt8}(undef, count)
    MPI.Bcast!(reference, 0, comm)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "configuration agreement") do
        # Equal bytes hold equal values. Equal values can have different bytes, for example if
        # only one rank holds the same array twice.
        encoded == reference && return nothing
        # Collision policies use named records, while FFT plans and phase
        # agreements use positional tuples. Check the wire shape on every rank.
        value = configuration[]
        record = value isa NamedTuple ? NamedTuple : Tuple
        isequal(value, HybridPlasmaPIC._deserialize_mpi_payload(record, reference)) ||
            throw(ArgumentError("$(lowercase(context)) configuration differs between MPI ranks"))
        return nothing
    end
    return nothing
end

"""
    distributed_fft_plan(n; comm=MPI.COMM_WORLD, transform=Transforms.FFT(),
                         periodic=(true,true,true), real_type=Float64, process_grid=nothing)

Collectively construct a fully periodic three-dimensional distributed transform.
All ranks in `comm` must call with equal grid sizes, equal `real_type` (Float32 or
Float64), and equal transforms after expanding the single-transform shorthand.
Transform configuration must support serialization and value equality.
`process_grid=(p,q)` specifies how the physical y and z axes are partitioned.
It must use all ranks, keep every transform-stage pencil nonempty and resolve
to the same topology on every rank. Without a requested topology the plan
uses MPI's default where it fits and searches other factorizations when needed.

Recoverable local validation and FFT-plan errors are reported collectively;
the originating rank retains its exception and peers receive an explicit error.
Communicator or MPI transport failures are outside this contract. Plans and data
remain owned by PencilFFTs/PencilArrays; this wrapper does not gather global fields.
"""
@inline function HybridPlasmaPIC.distributed_fft_plan(
    n;
    comm = MPI.COMM_WORLD,
    transform = PencilFFTs.Transforms.FFT(),
    periodic = (true, true, true),
    real_type = Float64,
    process_grid = nothing,
)
    HybridPlasmaPIC.ensure_mpi_initialized!()
    configuration = _agree_configuration(comm, "Distributed FFT") do
        _checked_fft_configuration(n, transform, periodic, real_type, process_grid, comm)
    end
    nn, transforms, precision, topology_dims = configuration
    topology = PencilArrays.MPITopology(comm, topology_dims)
    return _build_distributed_fft_plan(nn, transforms, precision, topology, comm)
end

function _build_distributed_fft_plan(nn, transforms, precision, topology, comm)
    plan = HybridPlasmaPIC._mpi_collective_stage(comm, "Distributed FFT", "plan construction") do
        pencil = PencilArrays.Pencil(topology, nn)
        PencilFFTs.PencilFFTPlan(pencil, transforms, precision)
    end
    return DistributedPencilFFTPlan{typeof(plan),typeof(comm)}(plan, nn, comm)
end

HybridPlasmaPIC.distributed_fft_input(plan::DistributedPencilFFTPlan) =
    PencilFFTs.allocate_input(plan.plan)

HybridPlasmaPIC.distributed_fft_output(plan::DistributedPencilFFTPlan) =
    PencilFFTs.allocate_output(plan.plan)

function HybridPlasmaPIC.distributed_fft_forward!(output, plan::DistributedPencilFFTPlan, input)
    mul!(output, plan.plan, input)
    return output
end

function HybridPlasmaPIC.distributed_fft_inverse!(input, plan::DistributedPencilFFTPlan, output)
    ldiv!(input, plan.plan, output)
    return input
end

"""
    distributed_fft_roundtrip_error(plan, input; output=...)

Apply a forward and inverse transform and return the communicator-wide maximum
absolute change in the input. This diagnostic allocates a copy of the input.
All ranks must provide compatible storage for the plan. In-place transforms
reuse `input` as the default output; an explicit output must be that same object.
"""
function HybridPlasmaPIC.distributed_fft_roundtrip_error(
    plan::DistributedPencilFFTPlan,
    input;
    output = PencilFFTs.is_inplace(plan.plan) ? input :
             HybridPlasmaPIC.distributed_fft_output(plan),
)
    input_view = PencilFFTs.is_inplace(plan.plan) ? first(input) : input
    original = copy(parent(input_view))
    HybridPlasmaPIC.distributed_fft_forward!(output, plan, input)
    HybridPlasmaPIC.distributed_fft_inverse!(input, plan, output)
    local_error = isempty(original) ? 0.0 : maximum(abs, parent(input_view) .- original)
    return MPI.Allreduce(local_error, MPI.MAX, plan.comm)
end

include("pencil_fourier.jl")
include("pencil_mixed_hall.jl")
include("pencil_mixed_hall_sat.jl")
include("pencil_mixed_hall_projection.jl")
include("pencil_mixed_hall_step.jl")
include("pencil_mixed_hall_pressure.jl")
include("pencil_maxwell.jl")
include("pencil_checkpoint.jl")
include("pencil_maxwell_checkpoint.jl")
include("pencil_poisson.jl")
include("pencil_particles.jl")
include("pencil_repartition.jl")
include("pencil_rebalance.jl")
include("pencil_maxwell_repartition.jl")
include("pencil_mixed_hall_particles.jl")
include("pencil_mixed_hall_ion_boundary.jl")
include("pencil_mixed_hall_reservoir.jl")
include("pencil_mixed_hall_pic.jl")
include("pencil_mixed_hall_pic_checkpoint.jl")
include("pencil_electrostatic.jl")
include("pencil_electrostatic_checkpoint.jl")
include("pencil_electrostatic_repartition.jl")
include("pencil_empic.jl")
include("pencil_empic_checkpoint.jl")
include("pencil_empic_repartition.jl")
include("pencil_implicit_empic.jl")
include("pencil_collisional_pic.jl")
include("pencil_collisional_electrostatic.jl")
include("pencil_collisional_electrostatic_checkpoint.jl")
include("pencil_collisional_empic.jl")
include("pencil_collisional_empic_checkpoint.jl")
include("pencil_hybrid.jl")
include("pencil_hybrid_antenna.jl")
include("pencil_hybrid_pressure.jl")
include("pencil_hybrid_checkpoint.jl")
include("pencil_hybrid_repartition.jl")
include("pencil_collisional_hybrid.jl")
include("pencil_collisional_repartition.jl")

end # module
