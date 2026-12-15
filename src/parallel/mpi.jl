# mpi.jl (§5.3 parallel/)
#
# Thin MPI.jl transport hooks over the deterministic logical-rank reference
# kernels in domain_decomposition.jl. These wrappers are intentionally small:
# they create real MPI Cartesian communicators, expose rank/layout provenance,
# and provide structured collective diagnostics, real slab halo exchanges, and
# destination-routed particle migration. Scaling still requires cluster tests.

import MPI
import Serialization

"""
    GPUAwareMPIStatus

Result of querying whether MPI can accept GPU-resident buffers directly.
`enabled` is true when at least one supported GPU transport is reported.
`cuda` and `rocm` mirror MPI.jl's capability checks. `source` and `reason`
record how the decision was made for run metadata and debugging.
"""
struct GPUAwareMPIStatus
    enabled::Bool
    cuda::Bool
    rocm::Bool
    source::Symbol
    reason::String
end

"""
    ensure_mpi_initialized!()

Initialize MPI if it has not already been initialized. Throws if MPI has already
been finalized in this process.
"""
function ensure_mpi_initialized!()
    MPI.Finalized() && error("MPI has already been finalized")
    MPI.Initialized() || MPI.Init()
    return nothing
end

mpi_initialized() = MPI.Initialized() && !MPI.Finalized()

function _mpi_bool_capability(f)
    try
        return Bool(f()), nothing
    catch err
        return false, sprint(showerror, err)
    end
end

"""
    gpu_aware_mpi_status(; initialize=true) -> GPUAwareMPIStatus

Query MPI.jl's CUDA/ROCm-aware transport capability. The implementation uses
`MPI.has_cuda()` and `MPI.has_rocm()`; those functions can also be controlled
through MPI.jl's documented `JULIA_MPI_HAS_CUDA` and `JULIA_MPI_HAS_ROCM`
environment overrides. MPI is initialized by default because some MPI
implementations require initialization before capability queries are valid.
"""
function gpu_aware_mpi_status(; initialize::Bool = true)
    initialize && ensure_mpi_initialized!()
    cuda, cuda_error = _mpi_bool_capability(MPI.has_cuda)
    rocm, rocm_error = _mpi_bool_capability(MPI.has_rocm)
    enabled = cuda || rocm
    details = String[]
    push!(details, "cuda=$(cuda)")
    push!(details, "rocm=$(rocm)")
    cuda_error === nothing || push!(details, "cuda_error=$(cuda_error)")
    rocm_error === nothing || push!(details, "rocm_error=$(rocm_error)")
    reason = enabled ? "MPI reports GPU-aware transport: " : "MPI reports no GPU-aware transport: "
    return GPUAwareMPIStatus(enabled, cuda, rocm, :mpi, reason * join(details, "; "))
end

function mpi_comm_size(comm::MPI.Comm = MPI.COMM_WORLD)
    ensure_mpi_initialized!()
    return MPI.Comm_size(comm)
end

function mpi_comm_rank(comm::MPI.Comm = MPI.COMM_WORLD)
    ensure_mpi_initialized!()
    return MPI.Comm_rank(comm)
end

"""
    mpi_dims_create(nranks, D) -> NTuple{D,Int}

Use `MPI_Dims_create` to choose a Cartesian process grid for `nranks` ranks and
`D` dimensions.
"""
function mpi_dims_create(nranks::Integer, D::Integer)
    nranks_i = _require_positive_intlike("nranks", nranks)
    D_i = _require_positive_intlike("D", D)
    _check_mpi_count(nranks_i, "MPI rank count")
    _check_mpi_count(D_i, "MPI dimension count")
    ensure_mpi_initialized!()
    dims = MPI.Dims_create(nranks_i, zeros(Cint, D_i))
    return Tuple(Int.(dims))
end

"""
    MPICartesianCommunicator

Real MPI Cartesian communicator plus the matching [`LogicalRankLayout`](@ref).
`mpi_rank` is MPI's zero-based rank in `comm`; `coords` and `logical_rank` use
HybridPlasmaPIC's one-based logical-rank convention.
"""
struct MPICartesianCommunicator{D}
    comm::MPI.Comm
    layout::LogicalRankLayout{D}
    mpi_rank::Int
    mpi_size::Int
    coords::NTuple{D,Int}
    logical_rank::Int
end

"""
    create_cartesian_communicator(layout; comm=MPI.COMM_WORLD, reorder=false)

Create a real MPI Cartesian communicator whose dimensions and periodicity match
`layout`. The communicator size must equal `nranks(layout)`. All participants
must agree on the shape, periodic axes and `reorder` flag.
"""
function create_cartesian_communicator(
    layout::LogicalRankLayout{D};
    comm::MPI.Comm = MPI.COMM_WORLD,
    reorder::Bool = false,
) where {D}
    ensure_mpi_initialized!()
    ncomm = MPI.Comm_size(comm)
    if ncomm > 1
        # Compare a fixed-width header first. Even the count of topology
        # entries may differ. No rank can leave before its peers agree.
        _mpi_require_equal(Int[D, reorder], comm, "Cartesian dimension count and reorder flag")
        topology = Int[layout.ranks..., layout.periodic...]
        _mpi_require_equal(topology, comm, "Cartesian dimensions and periodic axes")
    end
    ncomm == nranks(layout) || throw(
        ArgumentError("MPI communicator size $ncomm must equal nranks(layout)=$(nranks(layout))"),
    )

    dims = Cint[layout.ranks...]
    periodic = Cint[layout.periodic...]
    cart = MPI.Cart_create(comm, dims; periodic, reorder)
    mpi_rank = MPI.Comm_rank(cart)
    coords0 = MPI.Cart_coords(cart, mpi_rank)
    coords = ntuple(d -> Int(coords0[d]) + 1, D)
    logical_rank = rank_index(layout, coords)
    logical_rank === nothing &&
        error("MPI Cartesian coordinates $coords are outside layout $layout")
    return MPICartesianCommunicator{D}(cart, layout, mpi_rank, ncomm, coords, logical_rank)
end

function free_mpi_communicator!(ctx::MPICartesianCommunicator)
    mpi_initialized() && MPI.free(ctx.comm)
    return nothing
end

"""
    mpi_cartesian_neighbor(ctx, axis, offset) -> Union{Int,Nothing}

Return the one-based logical-rank neighbor of `ctx` at signed `offset` along
one-based `axis`. Periodic wrapping and nonperiodic exterior handling follow
the stored [`LogicalRankLayout`](@ref).
"""
function mpi_cartesian_neighbor(
    ctx::MPICartesianCommunicator{D},
    axis::Integer,
    offset::Integer,
) where {D}
    1 <= axis <= D || throw(ArgumentError("axis must be in 1:$D, got $axis"))
    ax = Int(axis)
    off = _rank_coordinate("offset", offset)
    coords = ntuple(
        d ->
            d == ax ? _rank_coordinate("neighbor coordinate", BigInt(ctx.coords[d]) + off) :
            ctx.coords[d],
        D,
    )
    return rank_index(ctx.layout, coords)
end

function _tuple_desc(xs)
    return string("(", join(xs, ","), ")")
end

"""
    mpi_rank_layout_description(ctx) -> String

Provenance string suitable for `RunMetadata.rank_layout`.
"""
function mpi_rank_layout_description(ctx::MPICartesianCommunicator)
    coords0 = ntuple(d -> ctx.coords[d] - 1, length(ctx.coords))
    return string(
        "mpi;ranks=",
        ctx.mpi_size,
        ";dims=",
        _tuple_desc(ctx.layout.ranks),
        ";coords=",
        _tuple_desc(coords0),
        ";periodic=",
        _tuple_desc(ctx.layout.periodic),
        ";mpi_rank=",
        ctx.mpi_rank,
        ";mpi_size=",
        ctx.mpi_size,
    )
end

const MPI_CHECKPOINT_SCHEMA_VERSION = 2
const _MPI_CHECKPOINT_MANIFEST = "mpi_checkpoint_manifest.ser"

_mpi_checkpoint_manifest_path(dir::AbstractString) = joinpath(dir, _MPI_CHECKPOINT_MANIFEST)

function _mpi_checkpoint_rank_filename(logical_rank::Integer)
    rank_i = _require_positive_intlike("logical rank", logical_rank)
    return string("rank_", lpad(string(rank_i), 6, '0'), ".ser")
end

_mpi_checkpoint_rank_path(dir::AbstractString, logical_rank::Integer) =
    joinpath(dir, _mpi_checkpoint_rank_filename(logical_rank))

function _mpi_checkpoint_manifest(
    st::HybridStepper{D,T},
    ctx::MPICartesianCommunicator{D},
    generation::AbstractString,
) where {D,T}
    rank_files = Tuple(_mpi_checkpoint_rank_filename(r) for r = 1:nranks(ctx.layout))
    return (
        schema = MPI_CHECKPOINT_SCHEMA_VERSION,
        D = D,
        T = T,
        ncell = st.g.n,
        L = st.g.L,
        ranks = ctx.layout.ranks,
        periodic = ctx.layout.periodic,
        nranks = nranks(ctx.layout),
        time = st.time[],
        step = st.step[],
        rank_files = rank_files,
        generation = String(generation),
    )
end

function _validate_mpi_checkpoint_filename(file)
    file isa AbstractString ||
        throw(ArgumentError("MPI checkpoint rank file names must be strings"))
    s = String(file)
    !isempty(s) || throw(ArgumentError("MPI checkpoint rank file name must be nonempty"))
    basename(s) == s || throw(ArgumentError("MPI checkpoint rank file must be relative: $s"))
    return s
end

function _validate_mpi_checkpoint_manifest(
    manifest,
    st::HybridStepper{D,T},
    ctx::MPICartesianCommunicator{D},
) where {D,T}
    manifest isa NamedTuple ||
        throw(ArgumentError("MPI checkpoint manifest is not a valid container"))
    required = (:schema, :D, :T, :ncell, :L, :ranks, :periodic, :nranks, :time, :step, :rank_files)
    missing = Symbol[k for k in required if !hasproperty(manifest, k)]
    if !isempty(missing)
        throw(
            ArgumentError(
                "MPI checkpoint manifest is missing fields: $(join(string.(missing), ", "))",
            ),
        )
    end
    manifest.schema in (1, MPI_CHECKPOINT_SCHEMA_VERSION) || throw(
        ArgumentError(
            "MPI checkpoint schema $(manifest.schema) ≠ $(MPI_CHECKPOINT_SCHEMA_VERSION)",
        ),
    )
    manifest.D == D || throw(ArgumentError("MPI checkpoint dimension $(manifest.D) ≠ $D"))
    manifest.T == T || throw(ArgumentError("MPI checkpoint eltype $(manifest.T) ≠ $T"))
    manifest.ncell == st.g.n ||
        throw(ArgumentError("MPI checkpoint grid $(manifest.ncell) ≠ $(st.g.n)"))
    manifest.L == st.g.L ||
        throw(ArgumentError("MPI checkpoint box lengths $(manifest.L) ≠ $(st.g.L)"))
    manifest.ranks == ctx.layout.ranks ||
        throw(ArgumentError("MPI checkpoint rank grid $(manifest.ranks) ≠ $(ctx.layout.ranks)"))
    manifest.periodic == ctx.layout.periodic || throw(
        ArgumentError("MPI checkpoint periodicity $(manifest.periodic) ≠ $(ctx.layout.periodic)"),
    )
    manifest.nranks == nranks(ctx.layout) ||
        throw(ArgumentError("MPI checkpoint rank count $(manifest.nranks) ≠ $(nranks(ctx.layout))"))
    length(manifest.rank_files) == nranks(ctx.layout) || throw(
        ArgumentError(
            "MPI checkpoint manifest has $(length(manifest.rank_files)) rank files, expected $(nranks(ctx.layout))",
        ),
    )
    foreach(_validate_mpi_checkpoint_filename, manifest.rank_files)
    if manifest.schema == MPI_CHECKPOINT_SCHEMA_VERSION
        haskey(manifest, :generation) ||
            throw(ArgumentError("MPI checkpoint manifest is missing its generation"))
        generation = _validate_mpi_checkpoint_filename(manifest.generation)
        startswith(generation, "_hybrid_mpi_") && length(generation) > length("_hybrid_mpi_") ||
            throw(ArgumentError("invalid MPI checkpoint generation: $generation"))
    end
    return nothing
end

_mpi_checkpoint_generation_path(dir, manifest) =
    manifest.schema == 1 ? dir : joinpath(dir, manifest.generation)

# Only the canonical writer's rank files are removed. Never recursively remove
# a directory, so unrelated contents remain visible as a cleanup error.
function _validate_mpi_checkpoint_owned_files(dir, manifest)
    expected = Tuple(_mpi_checkpoint_rank_filename(r) for r = 1:manifest.nranks)
    Tuple(manifest.rank_files) == expected ||
        throw(ArgumentError("cannot replace an MPI checkpoint with noncanonical rank files"))
    if manifest.schema != 1 && islink(_mpi_checkpoint_generation_path(dir, manifest))
        throw(ArgumentError("MPI checkpoint generation must not be a symbolic link"))
    end
    return nothing
end

function _remove_mpi_checkpoint_generation(dir, manifest; staged = false)
    _validate_mpi_checkpoint_owned_files(dir, manifest)
    location = _mpi_checkpoint_generation_path(dir, manifest)
    for file in manifest.rank_files
        rm(joinpath(location, file); force = true)
    end
    if manifest.schema != 1
        staged && rm(joinpath(location, "manifest.tmp"); force = true)
        rm(location)
    end
    return nothing
end

function _mpi_checkpoint_agreement(state, st::HybridStepper{D,T}, ctx) where {D,T}
    collection = haskey(state, :particle_layout)
    # Loading replaces model and shape values. Agree on the saved parameters,
    # not the values that happen to be in the destination before the load.
    settings = (state.model, state.shape, collection, state.step, state.time, state.last_dt)
    _mpi_require_grid_settings(st.g, settings, ctx, "checkpoint configuration and clock")
    parameters = T[]
    if collection
        for record in state.species
            push!(parameters, record.q, record.m)
        end
    else
        push!(parameters, state.q, state.m)
    end
    _mpi_require_equal([length(parameters)], ctx, "checkpoint population counts")
    isempty(parameters) || _mpi_require_equal(parameters, ctx, "checkpoint ordered charge and mass")
    return nothing
end

function _mpi_checkpoint_state(
    st::HybridStepper{D,T},
    ps::Union{ParticleSet{D,T},AbstractVector{<:ParticleSet{D,T}}},
    ctx::MPICartesianCommunicator{D},
) where {D,T}
    _mpi_reject_transport(st)
    base = _checkpoint_state(st, ps)
    _validate_checkpoint_state(base, st)
    return merge(
        base,
        (
            mpi_schema = MPI_CHECKPOINT_SCHEMA_VERSION,
            logical_rank = ctx.logical_rank,
            mpi_rank = ctx.mpi_rank,
            mpi_size = ctx.mpi_size,
            layout_ranks = ctx.layout.ranks,
            layout_periodic = ctx.layout.periodic,
        ),
    )
end

function _validate_mpi_rank_checkpoint_state(
    state,
    manifest,
    st::HybridStepper{D,T},
    ctx::MPICartesianCommunicator{D},
) where {D,T}
    _validate_checkpoint_state(state, st)
    required = (:mpi_schema, :logical_rank, :mpi_rank, :mpi_size, :layout_ranks, :layout_periodic)
    missing = Symbol[k for k in required if !hasproperty(state, k)]
    if !isempty(missing)
        throw(
            ArgumentError("MPI rank checkpoint is missing fields: $(join(string.(missing), ", "))"),
        )
    end
    state.mpi_schema == manifest.schema || throw(
        ArgumentError(
            "MPI rank checkpoint schema $(state.mpi_schema) ≠ manifest $(manifest.schema)",
        ),
    )
    state.logical_rank == ctx.logical_rank || throw(
        ArgumentError(
            "MPI rank checkpoint logical rank $(state.logical_rank) ≠ $(ctx.logical_rank)",
        ),
    )
    state.mpi_size == ctx.mpi_size ||
        throw(ArgumentError("MPI rank checkpoint size $(state.mpi_size) ≠ $(ctx.mpi_size)"))
    state.layout_ranks == ctx.layout.ranks || throw(
        ArgumentError("MPI rank checkpoint layout $(state.layout_ranks) ≠ $(ctx.layout.ranks)"),
    )
    state.layout_periodic == ctx.layout.periodic || throw(
        ArgumentError(
            "MPI rank checkpoint periodicity $(state.layout_periodic) ≠ $(ctx.layout.periodic)",
        ),
    )
    state.time == manifest.time ||
        throw(ArgumentError("MPI rank checkpoint time $(state.time) ≠ manifest $(manifest.time)"))
    state.step == manifest.step ||
        throw(ArgumentError("MPI rank checkpoint step $(state.step) ≠ manifest $(manifest.step)"))
    return nothing
end

"""
    save_mpi_checkpoint(dir, stepper, ps, ctx) -> manifest_path

Collectively write scalar or ordered-collection hybrid state into a shared
checkpoint directory. Every rank validates its state and matching species/phase
before writing a new generation. The manifest is published only after all rank
files close successfully. Failures before publication preserve the old checkpoint.
MPI schema 2 uses generation directories; loading schema 1 remains supported.

The directory must have exclusive access during save/load and retain the same
grid/layout. Successful replacement removes the superseded generation. A cleanup
error after publication is reported with the new checkpoint already usable.
Process interruption may leave an unpublished generation; power-loss durability
and concurrent access are outside this interface.
"""
function save_mpi_checkpoint(
    dir::AbstractString,
    st::HybridStepper{D,T},
    ps::Union{ParticleSet{D,T},AbstractVector{<:ParticleSet{D,T}}},
    ctx::MPICartesianCommunicator{D},
) where {D,T}
    ensure_mpi_initialized!()
    state = _mpi_checkpoint_stage(ctx, "save preflight") do
        _mpi_checkpoint_state(st, ps, ctx)
    end
    _mpi_checkpoint_agreement(state, st, ctx)
    manifest_path = _mpi_checkpoint_manifest_path(dir)
    previous, generation = _mpi_checkpoint_stage(ctx, "generation setup") do
        if ctx.mpi_rank == 0
            mkpath(dir)
            old = ispath(manifest_path) ? Serialization.deserialize(manifest_path) : nothing
            if old !== nothing
                _validate_mpi_checkpoint_manifest(old, st, ctx)
                _validate_mpi_checkpoint_owned_files(dir, old)
            end
            name = basename(mktempdir(dir; prefix = "_hybrid_mpi_", cleanup = false))
            (old, name)
        else
            (nothing, "")
        end
    end
    generation = MPI.bcast(generation, 0, ctx.comm)
    manifest = _mpi_checkpoint_manifest(st, ctx, generation)
    location = _mpi_checkpoint_generation_path(dir, manifest)
    try
        _mpi_checkpoint_stage(ctx, "rank write") do
            Serialization.serialize(_mpi_checkpoint_rank_path(location, ctx.logical_rank), state)
        end
        _mpi_checkpoint_stage(ctx, "manifest publication") do
            if ctx.mpi_rank == 0
                temporary = joinpath(location, "manifest.tmp")
                Serialization.serialize(temporary, manifest)
                # Both files reside on the same filesystem. Unlike mv(force=true),
                # rename has no delete/copy fallback that could destroy the old manifest.
                Base.Filesystem.rename(temporary, manifest_path)
            end
        end
    catch original
        (
            original isa InterruptException ||
            original isa OutOfMemoryError ||
            original isa StackOverflowError
        ) && rethrow()
        original_trace = catch_backtrace()
        try
            _mpi_checkpoint_stage(ctx, "failed generation cleanup") do
                ctx.mpi_rank == 0 && _remove_mpi_checkpoint_generation(dir, manifest; staged = true)
            end
        catch cleanup_error
            (
                cleanup_error isa InterruptException ||
                cleanup_error isa OutOfMemoryError ||
                cleanup_error isa StackOverflowError
            ) && rethrow()
            throw(
                CompositeException([
                    CapturedException(original, original_trace),
                    CapturedException(cleanup_error, catch_backtrace()),
                ]),
            )
        end
        rethrow()
    end
    try
        _mpi_checkpoint_stage(ctx, "published checkpoint cleanup") do
            ctx.mpi_rank == 0 &&
                previous !== nothing &&
                _remove_mpi_checkpoint_generation(dir, previous)
        end
    catch cleanup_error
        (
            cleanup_error isa InterruptException ||
            cleanup_error isa OutOfMemoryError ||
            cleanup_error isa StackOverflowError
        ) && rethrow()
        throw(
            CompositeException([
                ErrorException("MPI checkpoint was published, but superseded-file cleanup failed"),
                CapturedException(cleanup_error, catch_backtrace()),
            ]),
        )
    end
    return manifest_path
end

"""
    load_mpi_checkpoint!(stepper, ps, dir, ctx) -> stepper

Collectively restore the rank-local state written by [`save_mpi_checkpoint`](@ref).
The manifest and rank-local file are validated against `ctx`, `stepper`, grid
identity, time, step, and logical-rank identity before the destination state is
mutated. Reads and validation finish on all ranks before any destination changes.
A failure is rethrown on its originating rank and reported on the other ranks.
Scalar populations and ordered collections retain their saved representation.
Schema 1 flat files and schema 2 generation directories are accepted. After
loading, [`mpi_step!`](@ref) can continue the run.
"""
function load_mpi_checkpoint!(
    st::HybridStepper{D,T},
    ps::Union{ParticleSet{D,T},AbstractVector{<:ParticleSet{D,T}}},
    dir::AbstractString,
    ctx::MPICartesianCommunicator{D},
) where {D,T}
    ensure_mpi_initialized!()
    state, count, manifest = _mpi_checkpoint_stage(ctx, "restore preflight") do
        _mpi_reject_transport(st)
        manifest = Serialization.deserialize(_mpi_checkpoint_manifest_path(dir))
        _validate_mpi_checkpoint_manifest(manifest, st, ctx)
        rank_file = _validate_mpi_checkpoint_filename(manifest.rank_files[ctx.logical_rank])
        location = _mpi_checkpoint_generation_path(dir, manifest)
        saved = Serialization.deserialize(joinpath(location, rank_file))
        _validate_mpi_rank_checkpoint_state(saved, manifest, st, ctx)
        local_count = _validate_hybrid_checkpoint_restore(st, ps, saved)
        (saved, local_count, manifest)
    end
    reference = MPI.bcast(manifest, 0, ctx.comm)
    _mpi_checkpoint_stage(ctx, "manifest agreement") do
        isequal(manifest, reference) ||
            throw(ArgumentError("MPI checkpoint manifests differ between ranks"))
    end
    _mpi_checkpoint_agreement(state, st, ctx)
    return _restore_validated_hybrid_checkpoint!(st, ps, state, count)
end

# Local preparation can fail in storage, serialization or I/O code. At this
# collective boundary retain the original exception and stack locally and notify
# peers before they enter the next collective or publish state. The closure must
# contain no collectives. Interrupts and fatal resource failures are excluded.
function _mpi_collective_stage(f, comm::MPI.Comm, context::AbstractString, phase::AbstractString)
    result = try
        f()
    catch err
        (err isa InterruptException || err isa OutOfMemoryError || err isa StackOverflowError) && rethrow()
        MPI.Allreduce(1, max, comm)
        rethrow()
    end
    MPI.Allreduce(0, max, comm) == 0 ||
        throw(ErrorException("$context $phase failed on another rank"))
    return result
end

_mpi_checkpoint_stage(f, ctx, phase::AbstractString) =
    _mpi_collective_stage(f, ctx.comm, "MPI checkpoint", phase)

function _mpi_reduction_op(op::Symbol)
    op === :sum && return +
    op === :min && return min
    op === :max && return max
    throw(ArgumentError("MPI diagnostic reduction op must be :sum, :min, or :max, got $op"))
end

function _mpi_direct_device_array(::Type{A}, status::GPUAwareMPIStatus) where {A}
    # RBuffer describes one contiguous region. A view can have unit
    # first stride but gaps between its columns. Require the concrete
    # storage family supported by the loaded MPI transport extension.
    if status.cuda
        ext = Base.get_extension(MPI, :CUDAExt)
        if ext !== nothing && isdefined(ext, :CUDA) && A <: ext.CUDA.CuArray
            return true
        end
    end
    if status.rocm
        ext = Base.get_extension(MPI, :AMDGPUExt)
        if ext !== nothing && isdefined(ext, :AMDGPU) && A <: ext.AMDGPU.ROCArray
            return true
        end
    end
    return false
end

"""
    mpi_buffer_uses_host_staging(buffer; status=gpu_aware_mpi_status()) -> Bool

Return whether `buffer` should be copied through host memory before passing it
to MPI. Plain Julia `Array`s are direct host buffers. Dense CUDA/ROCm arrays
are direct only with the matching MPI extension and GPU-aware support.
Views, wrappers, Metal and unknown arrays use contiguous host storage.
"""
function mpi_buffer_uses_host_staging(
    buffer::AbstractArray;
    status::GPUAwareMPIStatus = gpu_aware_mpi_status(),
)
    buffer isa Array && return false
    return !_mpi_direct_device_array(typeof(buffer), status)
end

host_staging_buffer(buffer::Array) = buffer
host_staging_buffer(buffer::AbstractArray) = Array(buffer)

function copy_from_host_staging!(dest::AbstractArray, staging::AbstractArray)
    axes(dest) == axes(staging) || throw(
        DimensionMismatch(
            "destination axes $(axes(dest)) do not match staging axes $(axes(staging))",
        ),
    )
    copyto!(dest, staging)
    return dest
end

"""
    MPIBufferPlan

Buffer plan returned by [`prepare_mpi_buffer`](@ref). `buffer` is the object that
can be passed to MPI. `original` is the caller-provided array. `used_host_staging`
records whether `buffer` is a host copy, and `copy_back` records whether
[`finish_mpi_buffer!`](@ref) should write staged receive data back to `original`.
"""
struct MPIBufferPlan{B,O}
    buffer::B
    original::O
    used_host_staging::Bool
    copy_back::Bool
end

function _validate_mpi_buffer_intent(intent::Symbol)
    intent in (:send, :recv, :sendrecv, :inplace) || throw(
        ArgumentError(
            "MPI buffer intent must be :send, :recv, :sendrecv, or :inplace, got $intent",
        ),
    )
    return intent
end

"""
    prepare_mpi_buffer(buffer; status=gpu_aware_mpi_status(), intent=:send)

Prepare an `AbstractArray` for MPI transport. If direct transport is not safe,
the returned plan contains a host `Array` staging buffer. Use
[`finish_mpi_buffer!`](@ref) after receive, sendrecv, or in-place operations to
copy staged data back into the original array.
"""
function prepare_mpi_buffer(
    buffer::AbstractArray;
    status::GPUAwareMPIStatus = gpu_aware_mpi_status(),
    intent::Symbol = :send,
)
    intent = _validate_mpi_buffer_intent(intent)
    if mpi_buffer_uses_host_staging(buffer; status)
        staging = host_staging_buffer(buffer)
        return MPIBufferPlan(staging, buffer, true, intent !== :send)
    end
    return MPIBufferPlan(buffer, buffer, false, false)
end

function finish_mpi_buffer!(plan::MPIBufferPlan)
    plan.used_host_staging && plan.copy_back && copy_from_host_staging!(plan.original, plan.buffer)
    return plan.original
end

# Build every send/receive buffer and reduction operator before any rank
# starts a leaf reduction. Keep device staging local to this call.
struct _MPIDiagnosticLeaf{B}
    buffer::B
    operation::MPI.Op
end

const _MPINativeDiagnostic = Union{MPI.MPIInteger,MPI.MPIFloatingPoint,MPI.MPIComplex,Bool}

# MPI.jl otherwise wraps a Julia function in a C callback. A checked
# arithmetic exception (e.g. rational overflow) cannot be propagated
# across that boundary. Stage non-native leaves for a rank-ordered fold.
struct _MPIDiagnosticFold{A,B,F}
    source::A
    result::A
    incoming::B
    operation::F
    scalar::Bool
end

function _mpi_host_diagnostic(source::Array, op, scalar)
    return _MPIDiagnosticFold(source, similar(source), MPI.Buffer(similar(source)), op, scalar)
end

function _mpi_diagnostic_type(T, op)
    T <: Number && isbitstype(T) ||
        throw(ArgumentError("MPI diagnostic leaves require fixed-size numeric values"))
    T <: Complex &&
        op !== (+) &&
        throw(ArgumentError("MPI diagnostic min and max require ordered values"))
    # MPI writes each partial result back into the input element type.
    # Two true flags already exceed Bool's range.
    return T === Bool && op === (+) ? Int : T
end

function _mpi_diagnostic_leaf(buffer::MPI.RBuffer, op)
    T = eltype(buffer)
    operation = T === Bool ? (op === min ? MPI.LAND : MPI.LOR) : MPI.Op(op, T)
    return _MPIDiagnosticLeaf(buffer, operation)
end

function _mpi_diagnostic_plan(value::Number, op, status)
    T = _mpi_diagnostic_type(typeof(value), op)
    if !(T <: _MPINativeDiagnostic)
        return _mpi_host_diagnostic(fill(value, ()), op, true), (:scalar, typeof(value))
    end
    buffer = MPI.RBuffer(Ref{T}(value), Ref{T}())
    return _mpi_diagnostic_leaf(buffer, op), (:scalar, typeof(value))
end

function _mpi_diagnostic_plan(value::AbstractArray, op, status)
    _check_mpi_count(length(value), "diagnostic array length")
    T = _mpi_diagnostic_type(eltype(value), op)
    shape = map(ax -> (first(ax), length(ax)), axes(value))
    header = (:array, eltype(value), shape)
    if !(T <: _MPINativeDiagnostic)
        return _mpi_host_diagnostic(host_staging_buffer(value), op, false), header
    end
    source = prepare_mpi_buffer(value; status, intent = :send).buffer
    if T !== eltype(value)
        counts = similar(source, T)
        counts .= source
        source = counts
    end
    buffer = MPI.RBuffer(source, similar(source))
    return _mpi_diagnostic_leaf(buffer, op), header
end

function _mpi_diagnostic_plan(value::Union{NamedTuple,Tuple}, op, status)
    children = map(child -> _mpi_diagnostic_plan(child, op, status), value)
    return map(first, children), map(last, children)
end

function _mpi_diagnostic_plan(value, op, status)
    throw(ArgumentError("unsupported MPI diagnostic reduction leaf type $(typeof(value))"))
end

function _mpi_reduce_plan(plan::_MPIDiagnosticLeaf, ctx)
    result = MPI.Allreduce!(plan.buffer, plan.operation, ctx.comm)
    return result isa Ref ? result[] : result
end

function _mpi_reduce_plan(plan::_MPIDiagnosticFold, ctx)
    # Keep scratch independent of rank count. Both arrays are dense host
    # buffers of the same shape, prepared before the layout comparison.
    incoming = plan.incoming.data
    for root = 0:(ctx.mpi_size-1)
        ctx.mpi_rank == root && copyto!(incoming, plan.source)
        MPI.Bcast!(plan.incoming, root, ctx.comm)
        if root == 0
            copyto!(plan.result, incoming)
        else
            _mpi_collective_validate(ctx) do
                plan.result .= plan.operation.(plan.result, incoming)
            end
        end
    end
    return plan.scalar ? plan.result[] : plan.result
end

_mpi_reduce_plan(plan::Union{NamedTuple,Tuple}, ctx) =
    map(child -> _mpi_reduce_plan(child, ctx), plan)

"""
    mpi_allreduce_diagnostics(local_value, ctx; op=:sum, gpu_status=gpu_aware_mpi_status())

Allreduce a rank-local diagnostic value over `ctx.comm`. Supports the same leaf
types as [`reduce_diagnostics`](@ref): numbers, arrays, tuples, and named
tuples. This is real MPI transport; one-rank tests exercise it through
`MPI.COMM_SELF`, and multi-rank tests exercise two, four, and eight local ranks.
All ranks must use the same operation, ordered keys, tuple sizes, array axes
and leaf element types. Leaf elements must be isbits numbers. Complex
leaves admit sums only. Boolean sums return `Int` counts and extrema
remain Boolean. Array leaves use host staging when GPU-aware MPI is unavailable.
Non-native numeric types such as fixed-width rationals use a host fold
in communicator rank order, with two work arrays per leaf.
"""
function mpi_allreduce_diagnostics(
    local_value,
    ctx::MPICartesianCommunicator;
    op::Symbol = :sum,
    gpu_status::GPUAwareMPIStatus = gpu_aware_mpi_status(),
)
    ensure_mpi_initialized!()
    plan, header = _mpi_collective_validate(ctx) do
        prepared, layout = _mpi_diagnostic_plan(local_value, _mpi_reduction_op(op), gpu_status)
        encoded = ctx.mpi_size == 1 ? UInt8[] : _serialize_mpi_payload((op, layout))
        _check_mpi_byte_count(length(encoded))
        (prepared, encoded)
    end
    if ctx.mpi_size > 1
        _mpi_require_equal([length(header)], ctx, "diagnostic layouts and operations")
        _mpi_require_equal(header, ctx, "diagnostic layouts and operations")
    end
    return _mpi_reduce_plan(plan, ctx)
end

# Validation must finish on every rank before any enters a deposition or
# migration collective. Retain the local exception/stack on the failing rank;
# peers receive an explicit failure instead of waiting in the next collective.
function _mpi_collective_validate(f, ctx)
    result = try
        f()
    catch err
        (err isa InterruptException || err isa OutOfMemoryError || err isa StackOverflowError) && rethrow()
        MPI.Allreduce(1, max, ctx.comm)
        rethrow()
    end
    MPI.Allreduce(0, max, ctx.comm) == 0 ||
        throw(ArgumentError("validation failed on another MPI rank"))
    return result
end

_mpi_values_agree(values::Vector, ctx::MPICartesianCommunicator) =
    _mpi_values_agree(values, ctx.comm)

function _mpi_values_agree(values::Vector, comm::MPI.Comm)
    lower = MPI.Allreduce(values, min, comm)
    upper = MPI.Allreduce(values, max, comm)
    return lower == upper
end

function _mpi_require_equal(values::Vector, ctx, label)
    _mpi_values_agree(values, ctx) ||
        throw(ArgumentError("MPI requires matching $label on all ranks"))
    return nothing
end

# Even the first reduction must have the same element type and count on
# every rank. Compare the byte count as an Int before comparing the actual
# bytes, including the precision of the box lengths. Only configuration
# travels here, never FFT plans, work arrays or rank-local particle data.
function _mpi_require_grid_settings(g, settings, ctx, label)
    ctx.mpi_size == 1 && return nothing
    bytes = _mpi_collective_validate(ctx) do
        encoded = _serialize_mpi_payload((g.n, g.L, settings))
        _check_mpi_byte_count(length(encoded))
        encoded
    end
    _mpi_require_equal([length(bytes)], ctx, label)
    return _mpi_require_equal(bytes, ctx, label)
end

function _mpi_require_same_species(species::AbstractVector{<:ParticleSet{D,T}}, ctx) where {D,T}
    _mpi_require_equal([length(species)], ctx, "population counts")
    parameters = T[]
    for ps in species
        push!(parameters, ps.q, ps.m)
    end
    isempty(parameters) || _mpi_require_equal(parameters, ctx, "ordered species charge and mass")
    return nothing
end

function _mpi_require_same_species(ps::ParticleSet{D,T}, ctx) where {D,T}
    _mpi_require_equal(T[ps.q, ps.m], ctx, "species charge and mass")
    return nothing
end

# TransportElectrons has no replicated-field transport, force agreement or
# distributed checkpoint support yet. Callers place this inside the first
# collective validation, so ranks agree on the rejection before mutation.
function _mpi_reject_transport(st)
    st.model.closure isa EvolvingCGLElectrons &&
        throw(ArgumentError("EvolvingCGLElectrons supports serial HybridStepper only"))
    _transports_electrons(st.model.closure) && throw(
        ArgumentError("TransportElectrons supports serial HybridStepper only; MPI is unsupported"),
    )
    return nothing
end

# A scalar population deposits number moments. Ordered collections deposit
# charge moments and communicate variable-length species metadata. Agree on
# the representation before entering either sequence of collectives.
function _mpi_hybrid_init_count(st, ps::_HybridPopulations{D,T}, ctx) where {D,T}
    pressure = _evolves_pressure(st.model.closure)
    count = _mpi_collective_validate(ctx) do
        _mpi_reject_transport(st)
        _require_finite_positive_real("nfloor", st.model.nfloor, T)
        if ps isa ParticleSet && !pressure
            # Scalar initialization deposits moments without a Boris kick.
            _validate_moment_particles(ps)
            return nparticles(ps)
        end
        pressure && _validate_pressure_step_state(st, ps)
        _validate_hybrid_species(ps)
    end
    settings = (st.model, st.shape, ps isa ParticleSet)
    _mpi_require_grid_settings(st.g, settings, ctx, "initial grid, model, shape and populations")
    _mpi_require_same_species(ps, ctx)
    return count
end

function _mpi_require_migration_storage(ps::ParticleSet)
    for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
        a isa Vector || throw(
            ArgumentError(
                "MPI migration requires Vector particle storage; disable migration to use views",
            ),
        )
    end
    return nothing
end

function _mpi_require_migration_storage(species::AbstractVector{<:ParticleSet})
    foreach(_mpi_require_migration_storage, species)
    return nothing
end

function _mpi_hybrid_step_inputs(
    st::HybridStepper{D,T},
    ps::_HybridPopulations{D,T},
    ctx,
    dt,
    NB,
    migrate,
) where {D,T}
    dtT, cycles = _mpi_collective_validate(ctx) do
        _mpi_reject_transport(st)
        (
            _validated_step_dt(T, dt, NB; min_NB = 1, name = "mpi_step!"),
            _require_positive_intlike("NB", NB),
        )
    end
    pressure = _evolves_pressure(st.model.closure)
    interval = iszero(dtT) ? zero(T) : dtT
    # A zero step agrees on the control path but never evaluates the
    # physical model. Keep the same collective sequence for mixed dt.
    physics = iszero(dtT) ? pressure : (st.model, st.shape)
    settings = (physics, ps isa ParticleSet, interval, cycles, migrate)
    _mpi_require_grid_settings(st.g, settings, ctx, "grid, model, shape and step settings")
    iszero(dtT) && return (dtT, st.time[], st.step[], 0)
    next_time, next_step, count, floor = _mpi_collective_validate(ctx) do
        following_time, following_step = _validated_step_clock(st.time[], st.step[], dtT)
        nf = _require_finite_positive_real("nfloor", st.model.nfloor, T)
        local_count = _validate_hybrid_species(ps)
        pressure && _validate_pressure_step_state(st, ps)
        if ps isa ParticleSet
            pressure || _validate_moment_particles(ps)
            _check_particle_storage_axes(ps)
            _require_finite_particle_velocities(ps, "mpi_step!")
            all(isfinite, ps.weight) ||
                throw(ArgumentError("MPI particle weights must be finite"))
        end
        _validate_hybrid_clock_phase(st.time[], st.step[], st.last_dt[])
        migrate && _mpi_require_migration_storage(ps)
        (following_time, following_step, local_count, nf)
    end
    _mpi_require_same_species(ps, ctx)
    _mpi_require_equal([st.step[]], ctx, "step counts")
    _mpi_require_equal(T[st.time[], st.last_dt[], floor], ctx, "clock history and density floor")
    return dtT, next_time, next_step, count
end

# A local rejection must reach peers before the next moment reduction or
# migration. Only evolving pressure owns the public rollback transaction.
_mpi_hybrid_pressure_phase(f, st, ctx) = _mpi_collective_validate(f, ctx)

function _mpi_reduce_moments!(nout::Array{T}, uout, nf::T, ctx) where {T}
    # These four host arrays already have a common grid and precision.
    # Their rank-local deposits are scratch until normalization. Reduce
    # them directly instead of allocating and copying four grid payloads.
    MPI.Allreduce!(nout, +, ctx.comm)
    for c = 1:3
        MPI.Allreduce!(uout[c], +, ctx.comm)
    end
    return _normalize_ion_moments!(nout, uout, nf)
end

function _mpi_moments!(
    nout::Array{T,D},
    uout::NTuple{3,<:Array{T,D}},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
    nfloor,
    ctx::MPICartesianCommunicator{D};
    work::Union{Nothing,Vector{T}} = nothing,
) where {D,T}
    nf = _mpi_collective_validate(ctx) do
        floor_value = _require_finite_positive_real("nfloor", nfloor, T)
        _validate_moment_storage((nout, uout...), ps, g, work)
        floor_value
    end
    _mpi_require_grid_settings(g, (shape, nf, false), ctx, "moment configuration")
    _mpi_collective_validate(ctx) do
        _deposit_density_momentum_moments!(nout, uout, ps, g, shape, work)
    end

    return _mpi_reduce_moments!(nout, uout, nf, ctx)
end

function _mpi_moments!(
    nout::Array{T,D},
    uout::NTuple{3,<:Array{T,D}},
    species::AbstractVector{<:ParticleSet{D,T}},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
    nfloor,
    ctx::MPICartesianCommunicator{D};
    work::Union{Nothing,Vector{T}} = nothing,
) where {D,T}
    nf = _mpi_collective_validate(ctx) do
        floor_value = _require_finite_positive_real("nfloor", nfloor, T)
        count = _validate_hybrid_species(species)
        grids = (nout, uout...)
        _validate_moment_grids(grids, g)
        _validate_moment_work(work, grids, count, T)
        for ps in species
            _validate_moment_particle_storage(grids, ps, (work,))
        end
        floor_value
    end
    _mpi_require_grid_settings(g, (shape, nf, true), ctx, "moment configuration")
    _mpi_require_same_species(species, ctx)
    _mpi_collective_validate(ctx) do
        ntmp = similar(nout)
        mtmp = map(similar, uout)
        _zero_ion_moments!(nout, uout)
        offset = 0
        for ps in species
            n = nparticles(ps)
            scratch = work === nothing ? nothing : view(work, (offset+1):(offset+n))
            _accumulate_charge_moments!(nout, uout, ps, g, shape, ntmp, mtmp, scratch)
            offset += n
        end
    end
    return _mpi_reduce_moments!(nout, uout, nf, ctx)
end

"""
    mpi_compute_moments!(f, ps, g, shape, nfloor, ctx; work=..., gpu_status=...)

Compute globally replicated hybrid moments from rank-local particles. Each rank
deposits its local density and momentum density on the full grid, then real MPI
`Allreduce` sums the arrays so every rank obtains the same global density and
ion bulk velocity as the serial particle set, up to floating-point reduction
order. This is a correctness reference for MPI agreement; scalable domain-local
moment exchange for slab ghost zones is provided by
[`mpi_exchange_ghost_moments!`](@ref), while cluster scaling data remains a
separate gate.

An ordered ion collection uses charge moments summed over all populations and
ranks before applying the density floor. Every rank supplies the same ordered
charge/mass parameters, including empty local populations. Optional `work` holds
one entry per local particle across the collection. Output and work buffers
must not overlap each other or particle storage. Buffer validation completes
collectively before any rank deposits moments. Ranks must agree on the grid,
precision, shape, density floor and population form.
"""
function mpi_compute_moments!(
    f::HybridFields{D,T},
    ps::_HybridPopulations{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
    nfloor,
    ctx::MPICartesianCommunicator{D};
    work::Union{Nothing,Vector{T}} = nothing,
    gpu_status::GPUAwareMPIStatus = gpu_aware_mpi_status(),
) where {D,T}
    _mpi_moments!(f.n, f.ui, ps, g, shape, nfloor, ctx; work)
    return f
end

"""
    mpi_init!(stepper, ps, ctx; gpu_status=...)

MPI reference initialization matching [`init!`](@ref), but with moments summed
over rank-local particle subsets. Accepts one population or an ordered positive
ion collection. Ranks agree on the grid, precision, model, shape, population
form and species parameters before mutation.
For `EvolvingElectrons`, supplied pressure is preserved, and input/numerical
validation is collective for either population form. A numerical rejection
restores the public fields, particle positions/velocities, and clocks on every rank.
`TransportElectrons` is serial-only; ranks reject it collectively before mutation.
"""
function mpi_init!(
    st::HybridStepper{D,T},
    ps::_HybridPopulations{D,T},
    ctx::MPICartesianCommunicator{D};
    gpu_status::GPUAwareMPIStatus = gpu_aware_mpi_status(),
) where {D,T}
    count = _mpi_hybrid_init_count(st, ps, ctx)
    _resize_hybrid_particle_workspaces!(st, count)
    _evolves_pressure(st.model.closure) && _save_pressure_transaction!(st, ps)
    try
        _mpi_hybrid_pressure_phase(st, ctx) do
            _hybrid_integer_raw_moments!(st, ps)
        end
        _mpi_reduce_moments!(st.fields.n, st.fields.ui, T(st.model.nfloor), ctx)
        _mpi_hybrid_pressure_phase(st, ctx) do
            ohms_law!(st.fields, st.model, st.g)
            _validate_pressure_electric!(st)
        end
    catch err
        if _evolves_pressure(st.model.closure) &&
           (err isa ArgumentError || err isa DimensionMismatch)
            _restore_pressure_transaction!(st, ps)
        end
        rethrow()
    end
    st.time[] = zero(T)                 # (re)start at t=0; step==0 triggers leapfrog priming
    st.step[] = 0
    st.last_dt[] = zero(T)
    return st
end

"""
    mpi_step!(stepper, ps, ctx, dt; NB=1, gpu_status=..., migrate_particles=true)

Advance a replicated-field MPI reference step. Particle push, Ohm's law, and
Faraday use the same kernels as [`step!`](@ref); moment deposition is summed
over all ranks with MPI. If `migrate_particles` is true, the rank-local particle
set is migrated through [`mpi_migrate_particles!`](@ref) after the field update.
Migration requires Vector-backed particle components and runs separately in
population order for collections. Views support `migrate_particles=false`.
All ranks must use the same ordered species, timestep/subcycle/migration settings
and integrator phase. Ranks agree on the timestep even when it is zero.
Step preflight failures are reported on every rank
before particles, fields or workspaces change. Zero dt remains a no-op.
The preflight compares grids, precision and pressure mode. Positive steps
also require matching model parameters and particle shapes. Callers supply
matching replicated fields, including evolving electron pressure. `EvolvingElectrons`
uses the serial joint field/pressure subcycles; its input and numerical validation
is collective for either population form. A pressure/numerical rejection restores
public fields, particle positions/velocities, and clocks before returning an error.
MPI transport and particle-migration failures are outside that rollback contract.
`TransportElectrons` is serial-only and rejected collectively, even for zero `dt`.
The `dt` validation and particle range contract are those of [`step!`](@ref).
"""
function mpi_step!(
    st::HybridStepper{D,T},
    ps::_HybridPopulations{D,T},
    ctx::MPICartesianCommunicator{D},
    dt::Real;
    NB::Integer = 1,
    gpu_status::GPUAwareMPIStatus = gpu_aware_mpi_status(),
    migrate_particles::Bool = true,
) where {D,T}
    dtT, next_time, next_step, count =
        _mpi_hybrid_step_inputs(st, ps, ctx, dt, NB, migrate_particles)
    iszero(dtT) && return st
    _resize_hybrid_particle_workspaces!(st, count)
    _evolves_pressure(st.model.closure) && _save_pressure_transaction!(st, ps)

    g = st.g
    h = dtT / 2
    kick_dt = st.step[] == 0 ? dtT : st.last_dt[] / 2 + h
    nf = T(st.model.nfloor)
    try
        _mpi_hybrid_pressure_phase(st, ctx) do
            _push_hybrid_midpoint_raw_moments!(st, ps, dtT, kick_dt)
        end
        _mpi_reduce_moments!(st.fn, st.fui, nf, ctx)
        _mpi_hybrid_pressure_phase(st, ctx) do
            _advance_hybrid_fields!(st, dtT, NB)
            _hybrid_integer_raw_moments!(st, ps)
        end
        _mpi_reduce_moments!(st.fields.n, st.fields.ui, nf, ctx)
        _mpi_hybrid_pressure_phase(st, ctx) do
            ohms_law!(st.fields, st.model, g)
            _validate_pressure_electric!(st)
            _hybrid_predictor_raw_moments!(st, ps, dtT)
        end
        _mpi_reduce_moments!(st.fields.n, st.fields.ui, nf, ctx)
        _mpi_hybrid_pressure_phase(st, ctx) do
            ohms_law!(st.fields, st.model, g)
            _validate_pressure_electric!(st)
        end
    catch err
        if _evolves_pressure(st.model.closure) &&
           (err isa ArgumentError || err isa DimensionMismatch)
            _restore_pressure_transaction!(st, ps)
        end
        rethrow()
    end

    if migrate_particles
        if ps isa ParticleSet
            mpi_migrate_particles!(ps, g, ctx)
        else
            for population in ps
                mpi_migrate_particles!(population, g, ctx)
            end
        end
    end

    st.time[] = next_time
    st.step[] = next_step
    st.last_dt[] = dtT
    return st
end

function _serialize_mpi_payload(payload)
    io = IOBuffer()
    Serialization.serialize(io, payload)
    return take!(io)
end

function _deserialize_mpi_payload(::Type{T}, bytes::AbstractVector{UInt8}) where {T}
    payload = Serialization.deserialize(IOBuffer(bytes))
    payload isa T ||
        throw(ArgumentError("MPI particle payload has type $(typeof(payload)); expected $T"))
    return payload
end

function _check_mpi_count(n::Integer, label::AbstractString)
    0 <= n <= typemax(Cint) || throw(ArgumentError("$label exceeds Cint count capacity"))
    return Cint(n)
end

_check_mpi_byte_count(n::Integer) = _check_mpi_count(n, "MPI byte payload")

function _mpi_byte_displacements(counts::AbstractVector{<:Integer})
    Base.require_one_based_indexing(counts)
    displacements = Vector{Cint}(undef, length(counts))
    total = 0
    for i in eachindex(counts)
        count = Int(_check_mpi_byte_count(counts[i]))
        # MPI ignores the displacement of an empty chunk. A final nonempty
        # chunk may end past Cint capacity, provided its start and count fit.
        displacements[i] = count == 0 ? Cint(0) : _check_mpi_count(total, "MPI byte displacement")
        total = Base.Checked.checked_add(total, count)
    end
    return displacements, total
end

function _mpi_exchange_bytes(send_chunks::AbstractVector{<:AbstractVector{UInt8}}, comm::MPI.Comm)
    ncomm = MPI.Comm_size(comm)
    send_counts, send_displacements, sendbuf =
        _mpi_collective_stage(comm, "MPI byte transport", "send preparation") do
            Base.require_one_based_indexing(send_chunks)
            length(send_chunks) == ncomm || throw(
                ArgumentError(
                    "send_chunks length $(length(send_chunks)) must equal communicator size $ncomm",
                ),
            )
            counts = Cint[_check_mpi_byte_count(length(chunk)) for chunk in send_chunks]
            displacements, total = _mpi_byte_displacements(counts)
            buffer = Vector{UInt8}(undef, total)
            for i in eachindex(send_chunks)
                n = Int(counts[i])
                n == 0 || copyto!(
                    buffer,
                    Int(displacements[i]) + 1,
                    send_chunks[i],
                    firstindex(send_chunks[i]),
                    n,
                )
            end
            (counts, displacements, buffer)
        end
    recv_counts = MPI.Alltoall(MPI.UBuffer(send_counts, 1), comm)
    recv_displacements, recvbuf =
        _mpi_collective_stage(comm, "MPI byte transport", "receive preparation") do
            displacements, total = _mpi_byte_displacements(recv_counts)
            (displacements, Vector{UInt8}(undef, total))
        end
    MPI.Alltoallv!(
        MPI.VBuffer(sendbuf, send_counts, send_displacements),
        MPI.VBuffer(recvbuf, recv_counts, recv_displacements),
        comm,
    )
    return recvbuf, recv_counts, recv_displacements
end

function _mpi_alltoallv_bytes(send_chunks::AbstractVector{<:AbstractVector{UInt8}}, comm::MPI.Comm)
    recvbuf, recv_counts, recv_displacements = _mpi_exchange_bytes(send_chunks, comm)
    return _mpi_collective_stage(comm, "MPI byte transport", "receive assembly") do
        chunks = Vector{Vector{UInt8}}(undef, length(recv_counts))
        for i in eachindex(recv_counts)
            n = Int(recv_counts[i])
            offset = Int(recv_displacements[i])
            chunks[i] = n == 0 ? UInt8[] : recvbuf[(offset+1):(offset+n)]
        end
        chunks
    end
end

function _mpi_rank_for_logical(ctx::MPICartesianCommunicator{D}, logical_rank::Integer) where {D}
    coords = rank_coords(ctx.layout, logical_rank)
    coords0 = [coords[d] - 1 for d = 1:D]
    return MPI.Cart_rank(ctx.comm, coords0)
end

function _validate_mpi_particle_migration_inputs!(
    ps::ParticleSet{D,T},
    ctx::MPICartesianCommunicator{D},
) where {D,T<:Real}
    local_bad_position =
        _mpi_collective_stage(ctx.comm, "MPI particle migration", "storage validation") do
            _check_particle_storage_axes(ps)
            _has_nonfinite_particle_positions(ps)
        end
    any_bad_position = MPI.Allreduce(local_bad_position ? 1 : 0, max, ctx.comm)
    if any_bad_position != 0
        local_bad_position && _validate_migration_positions!(ps)
        throw(ArgumentError("non-finite particle position detected on another MPI rank"))
    end

    # Grid and species agreement precedes this check. Reject even identical
    # NaN payloads, which cannot identify a common species.
    (isnan(ps.q) || isnan(ps.m)) &&
        throw(ArgumentError("MPI particle migration requires non-NaN charge and mass"))
    return nothing
end

function _validate_mpi_particle_migration_inputs!(
    ps::ParticleSet{D,T},
    ctx::MPICartesianCommunicator{D},
) where {D,T}
    throw(ArgumentError("MPI particle migration requires real particle scalar type, got $T"))
end

const _MPI_FIELD_HALO_TAG_UPPER = 0x4841
const _MPI_FIELD_HALO_TAG_LOWER = 0x4842
const _MPI_MOMENT_HALO_TAG_UPPER = 0x4843
const _MPI_MOMENT_HALO_TAG_LOWER = 0x4844

function _mpi_neighbor_rank(
    ctx::MPICartesianCommunicator{D},
    axis::Integer,
    offset::Integer,
) where {D}
    logical =
        rank_index(ctx.layout, ntuple(d -> d == axis ? ctx.coords[d] + offset : ctx.coords[d], D))
    logical === nothing && return MPI.PROC_NULL
    return _mpi_rank_for_logical(ctx, logical)
end

# A face count alone cannot distinguish different precisions, transverse
# shapes of equal area, or field and moment operations with different tags.
# Agree once for the entire tuple, before moving the first component.
function _mpi_slab_layout(arrays, ctx, halo, field)
    ensure_mpi_initialized!()
    h, axis, short, header = _mpi_collective_validate(ctx) do
        MPI.Comm_size(ctx.comm) == nranks(ctx.layout) == ctx.mpi_size ||
            throw(ArgumentError("MPI communicator size differs from the slab layout"))
        width = _require_positive_intlike("halo", halo)
        dim = _slab_axis(ctx.layout)
        dim == 0 && return (width, dim, false, UInt8[])
        _check_slab_aliases(arrays)
        # Division avoids overflow even for typemax(Int) ghost cells.
        too_short = any(A -> width > size(A, dim) ÷ 3, arrays)
        shapes = map(arrays) do A
            face = ntuple(d -> d == dim ? width : size(A, d), ndims(A))
            (eltype(A), face)
        end
        encoded = _serialize_mpi_payload((ctx.layout, field, width, shapes))
        _check_mpi_byte_count(length(encoded))
        (width, dim, too_short, encoded)
    end
    axis == 0 && return h, axis
    MPI.Allreduce(Int(short), max, ctx.comm) == 0 ||
        throw(DimensionMismatch("a slab is too small for halo=$h on axis $axis"))
    _mpi_values_agree([length(header)], ctx) && _mpi_values_agree(header, ctx) ||
        throw(DimensionMismatch("MPI slab operations, element types or face shapes differ"))
    return h, axis
end

function _mpi_slab_packet(A, axis, h, lower, upper, field, fill_value)
    faces = _slab_face_ranges(A, axis, h)
    lo = view(A, (field ? faces.lower_owned : faces.lower_ghost)...)
    hi = view(A, (field ? faces.upper_owned : faces.upper_ghost)...)
    _check_mpi_count(length(lo), "MPI slab face length")
    # Sendrecv leaves a receive buffer untouched for MPI.PROC_NULL.
    # Convert boundary values now, before any rank enters point-to-point I/O.
    recv_lo = Array{eltype(A)}(undef, size(lo))
    recv_hi = similar(recv_lo)
    field && lower == MPI.PROC_NULL && (recv_lo .= fill_value)
    field && upper == MPI.PROC_NULL && (recv_hi .= fill_value)
    return (;
        faces,
        send_lo = MPI.Buffer(Array(lo)),
        send_hi = MPI.Buffer(Array(hi)),
        recv_lo = MPI.Buffer(recv_lo),
        recv_hi = MPI.Buffer(recv_hi),
    )
end

function _mpi_exchange_slabs!(arrays, ctx, halo, field, fill_value, clear_ghosts)
    h, axis = _mpi_slab_layout(arrays, ctx, halo, field)
    axis == 0 && return (0, 0)
    lower, upper, packets = _mpi_collective_validate(ctx) do
        lo = _mpi_neighbor_rank(ctx, axis, -1)
        hi = _mpi_neighbor_rank(ctx, axis, 1)
        prepared = map(arrays) do A
            _mpi_slab_packet(A, axis, h, lo, hi, field, fill_value)
        end
        (lo, hi, prepared)
    end
    up = Int(field ? _MPI_FIELD_HALO_TAG_UPPER : _MPI_MOMENT_HALO_TAG_UPPER)
    down = Int(field ? _MPI_FIELD_HALO_TAG_LOWER : _MPI_MOMENT_HALO_TAG_LOWER)
    for p in packets
        MPI.Sendrecv!(p.send_hi, upper, up, p.recv_lo, lower, up, ctx.comm)
        MPI.Sendrecv!(p.send_lo, lower, down, p.recv_hi, upper, down, ctx.comm)
    end

    # The two interiors may overlap on narrow slabs. Accumulate in the
    # original lower-then-upper order, after packing both outgoing faces.
    count = _mpi_collective_validate(ctx) do
        n = 0
        for (A, p) in zip(arrays, packets)
            f = p.faces
            if field
                copyto!(view(A, f.lower_ghost...), p.recv_lo.data)
                copyto!(view(A, f.upper_ghost...), p.recv_hi.data)
            else
                lower == MPI.PROC_NULL || (view(A, f.lower_owned...) .+= p.recv_lo.data)
                upper == MPI.PROC_NULL || (view(A, f.upper_owned...) .+= p.recv_hi.data)
                if clear_ghosts
                    fill!(view(A, f.lower_ghost...), zero(eltype(A)))
                    fill!(view(A, f.upper_ghost...), zero(eltype(A)))
                end
            end
            n += length(p.recv_lo.data)
        end
        n
    end
    # Every slab has identical faces, with two exterior faces globally
    # only in the nonperiodic case. No statistics collective is needed.
    exterior = ctx.layout.periodic[axis] ? 0 : 2count
    return (2 * ctx.mpi_size * count - exterior, exterior)
end

"""
    mpi_exchange_field_halos!(A, ctx; halo=1, fill_value=zero(eltype(A)))

Exchange slab field halos for this rank's array or tuple of arrays through
real MPI point-to-point transport. The layout must have at most one decomposed
axis. Ranks must agree on operation, component count, precision, halo width
and each face shape. Components must have disjoint storage. Local interior
lengths may differ along the slab axis.
Lower and upper ghosts receive neighboring owned boundary cells. Exterior
nonperiodic ghosts receive `fill_value`. Returns global counts
`(; exchanged, filled)`.
"""
function mpi_exchange_field_halos!(
    A::AbstractArray{T,D},
    ctx::MPICartesianCommunicator{D};
    halo::Integer = 1,
    fill_value = zero(T),
) where {T,D}
    return mpi_exchange_field_halos!((A,), ctx; halo, fill_value)
end

function mpi_exchange_field_halos!(
    fields::NTuple{N,<:AbstractArray{T,D}},
    ctx::MPICartesianCommunicator{D};
    halo::Integer = 1,
    fill_value = zero(T),
) where {N,T,D}
    exchanged, filled = _mpi_exchange_slabs!(fields, ctx, halo, true, fill_value, false)
    return (; exchanged, filled)
end

"""
    mpi_exchange_ghost_moments!(A, ctx; halo=1, clear_ghosts=true)

Accumulate this rank's slab ghost-zone moment contributions into neighboring
rank interiors through real MPI point-to-point transport. The same array,
tuple and face agreement rules apply as for [`mpi_exchange_field_halos!`](@ref).
Contributions crossing nonperiodic exterior boundaries are dropped. When
`clear_ghosts` is true, ghost zones are zeroed after the transfer.
Returns global counts `(; exchanged, dropped)`.
"""
function mpi_exchange_ghost_moments!(
    A::AbstractArray{T,D},
    ctx::MPICartesianCommunicator{D};
    halo::Integer = 1,
    clear_ghosts::Bool = true,
) where {T,D}
    return mpi_exchange_ghost_moments!((A,), ctx; halo, clear_ghosts)
end

function mpi_exchange_ghost_moments!(
    moments::NTuple{N,<:AbstractArray{T,D}},
    ctx::MPICartesianCommunicator{D};
    halo::Integer = 1,
    clear_ghosts::Bool = true,
) where {N,T,D}
    exchanged, dropped = _mpi_exchange_slabs!(moments, ctx, halo, false, nothing, clear_ghosts)
    return (; exchanged, dropped)
end

"""
    mpi_migrate_particles!(ps, g, ctx) -> (; moved, lost, sent, received)

Migrate this rank's particles through destination-routed real MPI transport
according to `ctx`'s Cartesian layout. Grid size, lengths, precision, charge
and mass must match across ranks. Periodic coordinates are wrapped before
destination classification; particles outside a nonperiodic global boundary are
removed. Each rank serializes only the particles needed by each destination and
exchanges variable-size byte payloads with `MPI.Alltoallv!`, so inbound data is
received only by its owning rank. Recoverable local storage preparation or
assembly failures are rejected collectively before any population is published.
"""
function mpi_migrate_particles!(
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    ctx::MPICartesianCommunicator{D},
) where {D,T}
    ensure_mpi_initialized!()
    MPI.Comm_size(ctx.comm) == nranks(ctx.layout) ||
        throw(ArgumentError("MPI communicator size must equal nranks(ctx.layout)"))
    _mpi_require_grid_settings(g, (ps.q, ps.m), ctx, "migration grid, charge and mass")
    _validate_mpi_particle_migration_inputs!(ps, ctx)

    prepared, send_chunks, sent_local, lost_local =
        _mpi_collective_stage(ctx.comm, "MPI particle migration", "preparation") do
            partition = _partition_particle_migration(ps, g, ctx.layout, ctx.logical_rank)
            kept = _prepare_particle_replacement(ps, partition.keep)
            _wrap_for_layout!(kept, g, ctx.layout)
            outgoing = [UInt8[] for _ = 1:ctx.mpi_size]
            sent = 0
            for (dest, idx) in partition.by_dest
                subset = _subset_particles(ps, idx)
                _wrap_for_layout!(subset, g, ctx.layout)
                mpi_dest = _mpi_rank_for_logical(ctx, dest)
                outgoing[mpi_dest+1] = _serialize_mpi_payload(subset)
                sent += nparticles(subset)
            end
            (kept, outgoing, sent, partition.lost)
        end

    bytes, counts, offsets = _mpi_exchange_bytes(send_chunks, ctx.comm)
    received_local = _mpi_collective_stage(ctx.comm, "MPI particle migration", "assembly") do
        received = 0
        # Decode each source directly from its bounded part of the
        # receive buffer. No copy of the complete incoming payload.
        for i in eachindex(counts)
            n = Int(counts[i])
            iszero(n) && continue
            offset = Int(offsets[i])
            chunk = view(bytes, (offset+1):(offset+n))
            incoming = _deserialize_mpi_payload(ParticleSet{D,T}, chunk)
            append_particles!(prepared, incoming)
            received += nparticles(incoming)
        end
        received
    end

    moved_global = MPI.Allreduce(sent_local, +, ctx.comm)
    lost_global = MPI.Allreduce(lost_local, +, ctx.comm)
    _publish_particle_replacement!(ps, prepared)
    return (;
        moved = Int(moved_global),
        lost = Int(lost_global),
        sent = sent_local,
        received = received_local,
    )
end
