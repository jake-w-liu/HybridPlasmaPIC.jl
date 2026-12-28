const SpectralOperators = HybridPlasmaPIC.SpectralOperators

# Exact scalar or small fixed-tuple contributions. Physical fields stay owned.
# A failure to prepare one stops every rank before its data travel.
function _pencil_exact_scalar_sum(f, comm, context, preparation, accumulation)
    return _pencil_exact_sum(f, comm, context, preparation, accumulation, zero(Rational{BigInt}), +)
end

function _pencil_exact_sum(f, comm, context, preparation, accumulation, total::S, add) where {S}
    encoded = try
        value::S = f()
        bytes = HybridPlasmaPIC._serialize_mpi_payload(value)
        HybridPlasmaPIC._check_mpi_count(length(bytes), "distributed exact sum")
        bytes
    catch err
        (err isa InterruptException || err isa OutOfMemoryError || err isa StackOverflowError) && rethrow()
        # A negative length tells the other ranks, so the sum needs no separate vote.
        MPI.Allgather(Cint(-1), comm)
        rethrow()
    end
    counts = MPI.Allgather(Cint(length(encoded)), comm)
    any(<(0), counts) && throw(ErrorException("$context $preparation failed on another rank"))
    # Scalar receipts usually fit in a small shared gather. A stream retains
    # one remote payload at a time when the aggregate would be much larger.
    # Every rank decodes and adds the same bytes, so an error there is the same everywhere.
    aggregate = sum(Int64, counts)
    if aggregate <= (1 << 20)
        offsets, count = HybridPlasmaPIC._mpi_byte_displacements(counts)
        received = Vector{UInt8}(undef, count)
        MPI.Allgatherv!(encoded, MPI.VBuffer(received, counts, offsets), comm)
        for (count, offset) in zip(counts, offsets)
            payload = view(received, (Int(offset)+1):(Int(offset)+Int(count)))
            total = add(total, HybridPlasmaPIC._deserialize_mpi_payload(S, payload))
        end
        return total
    end

    own_rank = MPI.Comm_rank(comm)
    for (i, count) in enumerate(counts)
        rank = i - 1
        payload = HybridPlasmaPIC._mpi_collective_stage(comm, context, accumulation) do
            own_rank == rank ? encoded : Vector{UInt8}(undef, count)
        end
        MPI.Bcast!(payload, rank, comm)
        total = add(total, HybridPlasmaPIC._deserialize_mpi_payload(S, payload))
    end
    return total
end

# One pencil array holds about 35 machine words of layout data. As an object the grid is passed
# by reference, so calls and closures do not copy all of them. The models and their workspaces
# are objects for the same reason.
mutable struct DistributedFourierGrid{T,F,A,B,R}
    const n::NTuple{3,Int}
    const L::NTuple{3,T}
    const dx::NTuple{3,T}
    const midx::NTuple{3,Vector{Int}}
    const kfull::NTuple{3,Vector{T}}
    const ik::NTuple{3,Vector{Complex{T}}}
    const kvec::NTuple{3,Vector{T}}
    const gain::NTuple{3,T}
    const count::Int
    const fft::F
    const physical::A
    const spectral::B
    const staging::R
    # Vector operators keep up to three spectral components live and stage all
    # three real outputs before publication.
    const spectral_work::NTuple{2,B}
    const staging_work::NTuple{2,R}
end

function _checked_fourier_configuration(n, L)
    nn = _checked_fft_shape(n)
    (L isa NTuple{3,Float32} || L isa NTuple{3,Float64}) || throw(
        ArgumentError("distributed Fourier lengths must be a three-tuple of Float32 or Float64"),
    )
    all(x -> isfinite(x) && x > zero(x), L) ||
        throw(ArgumentError("distributed Fourier lengths must be positive and finite"))
    return nn, L
end

"""
    distributed_fourier_grid(n, L; comm=MPI.COMM_WORLD, process_grid=nothing)

Collectively construct a periodic 3D Fourier workspace with rank-owned fields.
Every rank must supply the same three grid sizes and positive finite lengths.
Lengths have one common Float32 or Float64 type, which selects field precision.
`process_grid=(p,q)` selects the physical y/z partition as in
[`distributed_fft_plan`](@ref). The default uses MPI's layout when possible.
The workspace belongs to one caller at a time; its metadata vectors are read-only.
The communicator remains caller-owned. Each rank owns one complex physical,
three complex spectral and three real publication arrays over its cells.
This workspace provides derivatives, half-cell shifts and staggered derivatives,
gradient, divergence, curl, Laplacian, divergence-free projection and spectral
filters; it does not provide particle halos, distributed stepping or checkpoint
storage.
"""
function HybridPlasmaPIC.distributed_fourier_grid(
    n,
    L;
    comm = MPI.COMM_WORLD,
    process_grid = nothing,
)
    HybridPlasmaPIC.ensure_mpi_initialized!()
    nn, lengths = _agree_configuration(comm, "Distributed Fourier grid") do
        _checked_fourier_configuration(n, L)
    end
    return _build_distributed_fourier_grid(nn, lengths, comm, process_grid)
end

function _build_distributed_fourier_grid(nn, lengths, comm, process_grid; topology = nothing)
    metadata, count = HybridPlasmaPIC._mpi_collective_stage(
        comm,
        "Distributed Fourier grid",
        "metadata construction",
    ) do
        count = Base.checked_mul(Base.checked_mul(nn[1], nn[2]), nn[3])
        SpectralOperators._fourier_metadata(nn, lengths), count
    end
    T = eltype(lengths)
    fft = if topology === nothing
        HybridPlasmaPIC.distributed_fft_plan(nn; comm, real_type = T, process_grid)
    else
        transforms = PencilFFTs.Transforms.expand_dims(PencilFFTs.Transforms.FFT(), Val(3))
        _build_distributed_fft_plan(nn, transforms, T, topology, comm)
    end
    return HybridPlasmaPIC._mpi_collective_stage(
        comm,
        "Distributed Fourier grid",
        "workspace allocation",
    ) do
        physical = HybridPlasmaPIC.distributed_fft_input(fft)
        spectral = HybridPlasmaPIC.distributed_fft_output(fft)
        staging = similar(physical, T)
        spectral_work = (
            HybridPlasmaPIC.distributed_fft_output(fft),
            HybridPlasmaPIC.distributed_fft_output(fft),
        )
        staging_work = (similar(physical, T), similar(physical, T))
        gain = ntuple(d -> maximum(abs, metadata.kvec[d]), 3)
        DistributedFourierGrid(
            metadata.n,
            metadata.L,
            metadata.dx,
            metadata.midx,
            metadata.kfull,
            metadata.ik,
            metadata.kvec,
            gain,
            count,
            fft,
            physical,
            spectral,
            staging,
            spectral_work,
            staging_work,
        )
    end
end

include("pencil_active_fourier.jl")

"""
    distributed_field(grid)

Allocate a zeroed real CPU PencilArray on `grid`'s exact physical pencil.
Use `PencilArrays.global_view(field)` to access global logical cell indices.
Allocation is local; every collective derivative still requires all grid ranks.
"""
function HybridPlasmaPIC.distributed_field(g::DistributedFourierGrid)
    return fill!(similar(g.staging), zero(eltype(g.staging)))
end

# Component labels are formatted only when an error is reported.
_operand_label(name, component::Int) = component == 0 ? name : "$name[$component]"

# Homogeneous loops keep this check allocation-free.
function _aliases_workspace(a, g::DistributedFourierGrid)
    Base.mightalias(a, g.physical) && return true
    for workspace in (g.spectral, g.spectral_work...)
        Base.mightalias(a, workspace) && return true
    end
    for workspace in (g.staging, g.staging_work...)
        Base.mightalias(a, workspace) && return true
    end
    # Thin-pencil fields can share read-only metadata storage, including
    # detectable Array views with a different element type.
    for metadata in (g.kfull..., g.kvec...)
        Base.mightalias(a, metadata) && return true
    end
    for metadata in g.ik
        Base.mightalias(a, metadata) && return true
    end
    for metadata in g.midx
        Base.mightalias(a, metadata) && return true
    end
    return false
end

function _require_physical_field(
    name,
    a,
    g::DistributedFourierGrid{T},
    component::Int = 0,
) where {T}
    a isa PencilArrays.PencilArray{T,3} || throw(
        ArgumentError(
            "$(_operand_label(name, component)) must be a three-dimensional PencilArray with element type $T",
        ),
    )
    parent(a) isa Array{T,3} ||
        throw(ArgumentError("$(_operand_label(name, component)) must use CPU Array storage"))
    PencilArrays.pencil(a) === PencilArrays.pencil(g.physical) || throw(
        ArgumentError("$(_operand_label(name, component)) must use this grid's physical pencil"),
    )
    _aliases_workspace(a, g) && throw(
        ArgumentError(
            "$(_operand_label(name, component)) must not alias private Fourier workspace storage",
        ),
    )
    return nothing
end

# Vector fields are three-tuples of rank-owned fields on the grid's pencil.
function _require_vector_field(name, v, g::DistributedFourierGrid)
    v isa Tuple && length(v) == 3 ||
        throw(ArgumentError("$name must be a three-tuple of distributed fields"))
    for c = 1:3
        _require_physical_field(name, v[c], g, c)
    end
    return nothing
end

function _require_distinct_components(v, message)
    for c = 1:2, d = (c+1):3
        Base.mightalias(v[c], v[d]) && throw(ArgumentError(message))
    end
    return nothing
end

function _finite_magnitude(field)
    magnitude = maximum(abs, parent(field))
    isfinite(magnitude) || throw(ArgumentError("spectral operator input values must be finite"))
    return magnitude
end

# Like the serial vector operators, check each used component before combining.
function _finite_vector_magnitude(v)
    magnitude = _finite_magnitude(v[1])
    magnitude = max(magnitude, _finite_magnitude(v[2]))
    return max(magnitude, _finite_magnitude(v[3]))
end

# Collective form of HybridPlasmaPIC._ohm_field_resolved: every rank takes the same decision
# for any layout. The second reduction runs only if a product left the normal range.
function _pencil_require_resolved_ohm(E, risk::Bool, comm, context)
    MPI.Allreduce(Int(risk), max, comm) == 0 && return nothing
    magnitude = MPI.Allreduce(maximum(a -> maximum(abs, parent(a)), E), max, comm)
    magnitude >= floatmin(typeof(magnitude)) ||
        throw(ArgumentError("$context Ohm field underflows as a whole"))
    return nothing
end

"""
    deriv!(out, field, grid::DistributedFourierGrid, axis)

Collectively differentiate a real rank-owned field along the agreed global axis.
Input and output may alias each other. Both must use the grid's physical pencil,
precision and CPU Array storage, and must not alias its private workspaces.
Recoverable local failures are reported on every rank before publishing output.
MPI process/transport failures and fatal resource failures are excluded.
"""
function SpectralOperators.deriv!(out, field, g::DistributedFourierGrid{T}, axis) where {T}
    comm = g.fft.comm
    j::Int, local_magnitude::Union{Float32,Float64} =
        HybridPlasmaPIC._mpi_collective_stage(comm, "Distributed derivative", "input validation") do
            axis isa Integer && 1 <= axis <= 3 ||
                throw(ArgumentError("distributed derivative axis must be an integer in 1:3"))
            _require_physical_field("input", field, g)
            _require_physical_field("output", out, g)
            magnitude = maximum(abs, parent(field))
            isfinite(magnitude) ||
                throw(ArgumentError("spectral operator input values must be finite"))
            Int(axis), magnitude
        end
    agreed_axis = MPI.Bcast(j, 0, comm)
    HybridPlasmaPIC._mpi_collective_stage(comm, "Distributed derivative", "axis agreement") do
        j == agreed_axis ||
            throw(ArgumentError("distributed derivative axis differs between MPI ranks"))
    end
    magnitude = MPI.Allreduce(local_magnitude, MPI.MAX, comm)
    safe = SpectralOperators._fft_safe_magnitude(T, g.count, g.gain[j])
    scale = SpectralOperators._fft_input_scale(magnitude, safe)
    HybridPlasmaPIC._mpi_collective_stage(comm, "Distributed derivative", "input scaling") do
        SpectralOperators._copy_fft_input!(parent(g.physical), parent(field), scale)
    end
    HybridPlasmaPIC.distributed_fft_forward!(g.spectral, g.fft, g.physical)
    HybridPlasmaPIC._mpi_collective_stage(comm, "Distributed derivative", "mode multiplication") do
        modes = PencilArrays.global_view(g.spectral)
        SpectralOperators._apply_ik_store!(modes, modes, g.ik[j], j)
    end
    HybridPlasmaPIC.distributed_fft_inverse!(g.physical, g.fft, g.spectral)
    HybridPlasmaPIC._mpi_collective_stage(comm, "Distributed derivative", "output preparation") do
        SpectralOperators._store_fft_output!(parent(g.staging), parent(g.physical), scale)
    end
    copyto!(parent(out), parent(g.staging))
    return out
end

function SpectralOperators.deriv(field, g::DistributedFourierGrid, axis)
    out = HybridPlasmaPIC.distributed_field(g)
    return SpectralOperators.deriv!(out, field, g, axis)
end

# Operators below follow deriv!'s contract: validate every operand in one
# collective stage, reduce the input maximum over ranks (and components), use
# the shared scale with the global transform length, agree each local step
# before the next transpose, and publish only after the final agreement.
# Public methods accept operands of any type for that validation, which
# establishes the grid's exact field type `R`; type assertions state that
# invariant before each typed numerical core, so rejected calls never compile one.

# Common FFT input scale from the communicator-wide maximum magnitude.
function _agreed_scale(
    g::DistributedFourierGrid{T},
    local_magnitude::Union{Float32,Float64},
    gain::Union{Float32,Float64},
) where {T}
    magnitude = MPI.Allreduce(local_magnitude, MPI.MAX, g.fft.comm)
    safe = SpectralOperators._fft_safe_magnitude(T, g.count, gain)
    return SpectralOperators._fft_input_scale(magnitude, safe)
end

# A removed axial gradient need not set the scale of an independent
# transverse wave. When scaling would be required, bound the actual
# FFT inputs and the restored uniform component on the physical grid.
function _pencil_projection_magnitude(
    fields,
    g::DistributedFourierGrid{T},
    projection,
    gain,
) where {T}
    peak = _finite_vector_magnitude(fields)
    projection === nothing && return peak
    peak <= SpectralOperators._fft_safe_magnitude(T, g.count, gain) && return peak
    bound = zero(T)
    for c = 1:3
        input = HybridPlasmaPIC._empic_projection_input!(
            parent(g.staging),
            parent(fields[c]),
            c,
            projection,
        )
        mean = HybridPlasmaPIC._from_exact(T, projection[c].dc / g.count)
        bound = max(bound, maximum(abs, input), abs(mean))
    end
    return bound
end

# Scale one validated field into the physical transform input, agree any
# lost-nonzero rescaling error, then transform it into `spectral`.
function _forward_field!(
    spectral,
    field,
    g::DistributedFourierGrid,
    scale,
    context,
    projection = nothing,
    c = 0,
)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "input scaling") do
        raw = parent(field)
        input =
            projection === nothing ? raw :
            HybridPlasmaPIC._empic_projection_input!(parent(g.staging), raw, c, projection)
        SpectralOperators._copy_fft_input!(parent(g.physical), input, scale)
    end
    return HybridPlasmaPIC.distributed_fft_forward!(spectral, g.fft, g.physical)
end

# Normalized inverse transform, then stage the rescaled real part privately.
function _inverse_field!(
    staging,
    spectral,
    g::DistributedFourierGrid,
    scale,
    context,
    offset = zero(scale),
)
    HybridPlasmaPIC.distributed_fft_inverse!(g.physical, g.fft, spectral)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "output preparation") do
        SpectralOperators._store_fft_output!(parent(staging), parent(g.physical), scale)
        iszero(offset) || (parent(staging) .+= offset)
    end
    return staging
end

_staging_buffers(g::DistributedFourierGrid) = (g.staging, g.staging_work[1], g.staging_work[2])

function _pencil_project_mode!(waves, k, source, divisor, I)
    original = ntuple(d -> waves[d][I], 3)
    corrected = HybridPlasmaPIC._spectral_project_mode(original, k, source, divisor)
    for c = 1:3
        waves[c][I] = corrected[c]
    end
    return nothing
end

# Only the owner installs the three global zero modes. If scaling
# would make their physical mean subnormal, every rank can restore it
# after undoing the scale. This avoids rounding away a finite mean.
function _pencil_projection_dc!(waves, projection, scale::T, count) where {T}
    offsets = (zero(T), zero(T), zero(T))
    projection === nothing && return offsets
    dc = CartesianIndex(1, 1, 1)
    owner = checkbounds(Bool, first(waves), dc)
    !owner && isone(scale) && return offsets
    denominator = HybridPlasmaPIC._exact_rational(scale)
    return ntuple(3) do c
        total = projection[c].dc
        value = HybridPlasmaPIC._from_exact(T, total / denominator)
        if !isone(scale) && !iszero(total) && abs(value) < count * floatmin(T)
            owner && (waves[c][dc] = zero(T))
            return HybridPlasmaPIC._from_exact(T, total / count)
        end
        owner && HybridPlasmaPIC._empic_restore_dc!(waves[c], dc, value)
        return zero(T)
    end
end

function _publish_components!(out::NTuple{3,R}, staging::NTuple{3,R}) where {R}
    for c = 1:3
        copyto!(parent(out[c]), parent(staging[c]))
    end
    return out
end

"""
    gradient!(out::NTuple{3}, f, grid::DistributedFourierGrid)

Collectively store `∂_j f` in `out[j]` for a real rank-owned field: one forward
and three inverse transforms. Output components must not alias each other; one
may alias `f`. Operand, precision, alias and failure rules follow `deriv!`; all
three components are published together after the last collective success.
"""
function SpectralOperators.gradient!(
    out,
    f,
    g::DistributedFourierGrid{T,<:Any,<:Any,<:Any,R},
) where {T,R}
    local_magnitude::Union{Float32,Float64} = HybridPlasmaPIC._mpi_collective_stage(
        g.fft.comm,
        "Distributed gradient",
        "input validation",
    ) do
        _require_physical_field("input", f, g)
        _require_vector_field("output", out, g)
        _require_distinct_components(out, "gradient! output components must not alias each other")
        _finite_magnitude(f)
    end
    return _gradient!(out::NTuple{3,R}, f::R, g, local_magnitude::T)
end

function _gradient!(
    out::NTuple{3,R},
    f::R,
    g::DistributedFourierGrid{T,F,A,B,R},
    local_magnitude::T,
) where {T,F,A,B,R}
    context = "Distributed gradient"
    # The serial gradient bounds every component by the largest axis gain.
    scale = _agreed_scale(g, local_magnitude, max(g.gain[1], g.gain[2], g.gain[3]))
    _forward_field!(g.spectral, f, g, scale, context)
    modes = PencilArrays.global_view(g.spectral)
    product = PencilArrays.global_view(g.spectral_work[1])
    staging = _staging_buffers(g)
    for j = 1:3
        HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "mode multiplication") do
            SpectralOperators._apply_ik_store!(product, modes, g.ik[j], j)
        end
        _inverse_field!(staging[j], g.spectral_work[1], g, scale, context)
    end
    return _publish_components!(out, staging)
end

"""
    divergence!(out, v, grid::DistributedFourierGrid)

Collectively store `Σ_j ∂_j v[j]` for a tuple of at least three rank-owned fields;
as in the serial method only the first three components are used. `out` may
alias any component. Rules otherwise follow `deriv!`.
"""
function SpectralOperators.divergence!(
    out,
    v,
    g::DistributedFourierGrid{T,<:Any,<:Any,<:Any,R},
) where {T,R}
    # The serial divergence bounds the summed multiplier by the axis gains.
    gain = g.gain[1] + g.gain[2] + g.gain[3]
    local_magnitude::Union{Float32,Float64} = HybridPlasmaPIC._mpi_collective_stage(
        g.fft.comm,
        "Distributed divergence",
        "input validation",
    ) do
        v isa Tuple && length(v) >= 3 ||
            throw(ArgumentError("divergence! needs at least 3 vector components"))
        _require_physical_field("output", out, g)
        for c = 1:3
            _require_physical_field("input", v[c], g, c)
        end
        isfinite(gain) || throw(
            ArgumentError("divergence spectral multiplier bound is not representable as $T"),
        )
        _finite_vector_magnitude(v)
    end
    components = (v[1], v[2], v[3])
    return _divergence!(out::R, components::NTuple{3,R}, g, local_magnitude::T, gain)
end

function _divergence!(
    out::R,
    v::NTuple{3,R},
    g::DistributedFourierGrid{T,F,A,B,R},
    local_magnitude::T,
    gain::T,
) where {T,F,A,B,R}
    context = "Distributed divergence"
    scale = _agreed_scale(g, local_magnitude, gain)
    accumulator = PencilArrays.global_view(g.spectral)
    modes = PencilArrays.global_view(g.spectral_work[1])
    for j = 1:3
        _forward_field!(g.spectral_work[1], v[j], g, scale, context)
        HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "mode accumulation") do
            j == 1 && fill!(parent(g.spectral), zero(Complex{T}))
            SpectralOperators._apply_ik_accum!(accumulator, modes, g.ik[j], j, one(T))
        end
    end
    _inverse_field!(g.staging, g.spectral, g, scale, context)
    copyto!(parent(out), parent(g.staging))
    return out
end

"""
    curl!(out::NTuple{3}, A::NTuple{3}, grid::DistributedFourierGrid)

Collectively store the periodic curl of three rank-owned components. Output
components must be distinct from each other and from every input component.
Three forward and three inverse transforms reuse three spectral buffers; all
outputs are published together. Rules otherwise follow `deriv!`.
"""
function SpectralOperators.curl!(
    out,
    A,
    g::DistributedFourierGrid{T,<:Any,<:Any,<:Any,R},
) where {T,R}
    gain = g.gain[1] + g.gain[2] + g.gain[3]
    local_magnitude::Union{Float32,Float64} =
        HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, "Distributed curl", "input validation") do
            _require_vector_field("output", out, g)
            _require_vector_field("input", A, g)
            _require_distinct_components(out, "curl! output components must not alias each other")
            for c = 1:3, d = 1:3
                Base.mightalias(out[c], A[d]) &&
                    throw(ArgumentError("curl! output components must not alias input components"))
            end
            isfinite(gain) ||
                throw(ArgumentError("curl spectral multiplier bound is not representable as $T"))
            _finite_vector_magnitude(A)
        end
    return _curl!(out::NTuple{3,R}, A::NTuple{3,R}, g, local_magnitude::T, gain)
end

# dst = plus * ik[plus_axis] - minus * ik[minus_axis] on global logical modes.
function _curl_component!(dst, plus, plus_axis, minus, minus_axis, g, context)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "mode multiplication") do
        SpectralOperators._curl_component_store!(
            dst,
            plus,
            g.ik[plus_axis],
            plus_axis,
            minus,
            g.ik[minus_axis],
            minus_axis,
        )
    end
end

function _curl!(
    out::NTuple{3,R},
    A::NTuple{3,R},
    g::DistributedFourierGrid{T,F,A_,B,R},
    local_magnitude::T,
    gain::T,
) where {T,F,A_,B,R}
    context = "Distributed curl"
    scale = _agreed_scale(g, local_magnitude, gain)
    s0, s1, s2 = g.spectral, g.spectral_work[1], g.spectral_work[2]
    hat0, hat1, hat2 = map(PencilArrays.global_view, (s0, s1, s2))
    staging = _staging_buffers(g)
    _forward_field!(s1, A[2], g, scale, context)
    _forward_field!(s2, A[3], g, scale, context)
    # (curl A)_x = ∂_y A_z - ∂_z A_y
    _curl_component!(hat0, hat2, 2, hat1, 3, g, context)
    _inverse_field!(staging[1], s0, g, scale, context)
    _forward_field!(s0, A[1], g, scale, context)
    # (curl A)_y = ∂_z A_x - ∂_x A_z, stored over A_z's modes (no longer needed).
    _curl_component!(hat2, hat0, 3, hat2, 1, g, context)
    _inverse_field!(staging[2], s2, g, scale, context)
    # (curl A)_z = ∂_x A_y - ∂_y A_x, stored over A_y's modes.
    _curl_component!(hat1, hat1, 1, hat0, 2, g, context)
    _inverse_field!(staging[3], s1, g, scale, context)
    return _publish_components!(out, staging)
end

"""
    laplacian!(out, f, grid::DistributedFourierGrid)

Collectively store the periodic Laplacian `-|k|² f̂`, retaining Nyquist modes.
Throws `ArgumentError` on every rank before mutating `out` when the squared
wavenumber bound overflows. `out` may alias `f`; rules otherwise follow `deriv!`.
"""
function SpectralOperators.laplacian!(
    out,
    f,
    g::DistributedFourierGrid{T,<:Any,<:Any,<:Any,R},
) where {T,R}
    gain::Union{Float32,Float64}, local_magnitude::Union{Float32,Float64} =
        HybridPlasmaPIC._mpi_collective_stage(
            g.fft.comm,
            "Distributed Laplacian",
            "input validation",
        ) do
            _require_physical_field("input", f, g)
            _require_physical_field("output", out, g)
            SpectralOperators._laplacian_gain(g.kfull), _finite_magnitude(f)
        end
    return _laplacian!(out::R, f::R, g, local_magnitude::T, gain::T)
end

function _laplacian!(
    out::R,
    f::R,
    g::DistributedFourierGrid{T,F,A,B,R},
    local_magnitude::T,
    gain::T,
) where {T,F,A,B,R}
    context = "Distributed Laplacian"
    scale = _agreed_scale(g, local_magnitude, gain)
    _forward_field!(g.spectral, f, g, scale, context)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "mode multiplication") do
        SpectralOperators._apply_laplacian_multiplier!(
            PencilArrays.global_view(g.spectral),
            g.kfull,
        )
    end
    _inverse_field!(g.staging, g.spectral, g, scale, context)
    copyto!(parent(out), parent(g.staging))
    return out
end

"""
    project_divfree!(B::NTuple{3}, grid::DistributedFourierGrid)

Collectively replace three distinct rank-owned components by their
divergence-free part `(I - k kᵀ/|k|²) B̂`, using the derivative-resolved
(Nyquist-zeroed) wavenumbers; modes whose such wavenumber is zero, including DC
and mixed DC/Nyquist modes, are unchanged. Rules otherwise follow `deriv!`.
"""
SpectralOperators.project_divfree!(B, g::DistributedFourierGrid) =
    _pencil_project_divfree!(B, g, nothing)
function _pencil_project_divfree!(
    B,
    g::DistributedFourierGrid{T,<:Any,<:Any,<:Any,R},
    projection,
) where {T,R}
    local_magnitude::Union{Float32,Float64} = HybridPlasmaPIC._mpi_collective_stage(
        g.fft.comm,
        "Distributed divergence-free projection",
        "input validation",
    ) do
        _require_vector_field("component", B, g)
        _require_distinct_components(B, "project_divfree! components must not alias each other")
        _pencil_projection_magnitude(B, g, projection, one(T))
    end
    return _project_divfree!(B::NTuple{3,R}, g, local_magnitude::T, projection)
end

function _project_divfree!(
    B::NTuple{3,R},
    g::DistributedFourierGrid{T,F,A,B_,R},
    local_magnitude::T,
    projection,
) where {T,F,A,B_,R}
    context = "Distributed divergence-free projection"
    # The projector is dimensionless; the serial method uses a unit gain.
    scale = _agreed_scale(g, local_magnitude, one(T))
    spectral = (g.spectral, g.spectral_work[1], g.spectral_work[2])
    for c = 1:3
        _forward_field!(spectral[c], B[c], g, scale, context, projection, c)
    end
    offsets = HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "mode projection") do
        waves = map(PencilArrays.global_view, spectral)
        if projection === nothing
            SpectralOperators._project_fourier_modes!(waves, g.kvec)
        else
            # Use the same transverse projection as the implicit electric
            # field. Normalizing all components by the largest can erase
            # an independent transverse wave before rescaling.
            for I in CartesianIndices(first(waves))
                wave = ntuple(d -> g.kvec[d][I[d]], 3)
                _pencil_project_mode!(waves, wave, zero(Complex{T}), one(T), I)
            end
        end
        _pencil_projection_dc!(waves, projection, scale, g.count)
    end
    staging = _staging_buffers(g)
    for c = 1:3
        _inverse_field!(staging[c], spectral[c], g, scale, context, offsets[c])
    end
    return _publish_components!(B, staging)
end

"""
    exp_filter!(field, grid::DistributedFourierGrid; α=36, p=8)

Collectively apply the serial mode-ratio filter
`exp(-α max_d(|m_d|/(n_d÷2))^(2p))` in place; DC is retained exactly. `α` must
be real and nonnegative (converted to the grid precision) and `p` an integer in
`1:typemax(Int)`; both must agree on every rank. Rules otherwise follow `deriv!`.
"""
function SpectralOperators.exp_filter!(
    field,
    g::DistributedFourierGrid{T,<:Any,<:Any,<:Any,R};
    α = 36,
    p = 8,
) where {T,R}
    alpha::Union{Float32,Float64}, power::Int, local_magnitude::Union{Float32,Float64} =
        HybridPlasmaPIC._mpi_collective_stage(
            g.fft.comm,
            "Distributed exponential filter",
            "input validation",
        ) do
            _require_physical_field("field", field, g)
            p isa Integer || throw(ArgumentError("p must be an integer"))
            p >= 1 || throw(ArgumentError("p must be ≥ 1"))
            p <= typemax(Int) || throw(ArgumentError("p must not exceed typemax(Int)"))
            α isa Real || throw(ArgumentError("α must be a real number"))
            α >= 0 || throw(ArgumentError("α must be ≥ 0"))
            T(α), Int(p), _finite_magnitude(field)
        end
    return _exp_filter!(field::R, g, local_magnitude::T, alpha::T, power)
end

function _exp_filter!(
    field::R,
    g::DistributedFourierGrid{T,F,A,B,R},
    local_magnitude::T,
    alpha::T,
    power::Int,
) where {T,F,A,B,R}
    comm = g.fft.comm
    context = "Distributed exponential filter"
    # Float32 values widen exactly, so one Float64 broadcast covers both precisions.
    agreed_alpha = MPI.Bcast(Float64(alpha), 0, comm)
    agreed_power = MPI.Bcast(power, 0, comm)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "parameter agreement") do
        isequal(Float64(alpha), agreed_alpha) && power == agreed_power || throw(
            ArgumentError("distributed exponential filter parameters differ between MPI ranks"),
        )
    end
    scale = _agreed_scale(g, local_magnitude, one(T))
    _forward_field!(g.spectral, field, g, scale, context)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "mode multiplication") do
        SpectralOperators._apply_exp_filter_multiplier!(
            PencilArrays.global_view(g.spectral),
            g.midx,
            g.n,
            alpha,
            power,
        )
    end
    _inverse_field!(g.staging, g.spectral, g, scale, context)
    copyto!(parent(field), parent(g.staging))
    return field
end

"""
    dealias_two_thirds!(field, grid::DistributedFourierGrid)

Collectively retain exactly the modes with `3abs(m_d) < n_d` on every axis, in
place; DC is retained. Rules otherwise follow `deriv!`.
"""
function SpectralOperators.dealias_two_thirds!(
    field,
    g::DistributedFourierGrid{T,<:Any,<:Any,<:Any,R},
) where {T,R}
    local_magnitude::Union{Float32,Float64} = HybridPlasmaPIC._mpi_collective_stage(
        g.fft.comm,
        "Distributed two-thirds dealiasing",
        "input validation",
    ) do
        _require_physical_field("field", field, g)
        _finite_magnitude(field)
    end
    return _dealias_two_thirds!(field::R, g, local_magnitude::T)
end

function _dealias_two_thirds!(
    field::R,
    g::DistributedFourierGrid{T,F,A,B,R},
    local_magnitude::T,
) where {T,F,A,B,R}
    context = "Distributed two-thirds dealiasing"
    scale = _agreed_scale(g, local_magnitude, one(T))
    _forward_field!(g.spectral, field, g, scale, context)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "mode multiplication") do
        SpectralOperators._apply_two_thirds_mask!(PencilArrays.global_view(g.spectral), g.midx, g.n)
    end
    _inverse_field!(g.staging, g.spectral, g, scale, context)
    copyto!(parent(field), parent(g.staging))
    return field
end

# Half-cell (staggered) operators. Cell samples are x_i = (i - 1) dx_d and a
# shift s_d in -1:1 evaluates the band-limited interpolant at x_i + s_d dx_d / 2.
# For signed mode m on an axis of n cells, k dx / 2 = π m / n, so the phase is
# independent of the length. The even-n Nyquist mode is zeroed: its real cosine
# interpolant cos(π(i - 1) ± π/2) vanishes at every half-cell point.

# Fresh per-call phase vector over global logical modes (O(n) storage, so the
# grid keeps no extra read-only metadata). The phase is evaluated in Float64
# and rounded once to the grid precision.
function _half_cell_factors(::Type{T}, midx::Vector{Int}, s::Int) where {T}
    n = length(midx)
    factors = Vector{Complex{T}}(undef, n)
    for p = 1:n
        m = midx[p]
        if iseven(n) && 2m == n
            factors[p] = zero(Complex{T})
        else
            sine, cosine = sincospi(Float64(s * m) / Float64(n))
            factors[p] = Complex{T}(T(cosine), T(sine))
        end
    end
    return factors
end

_half_cell_offset(s) = s isa Integer && -1 <= s <= 1

# Local argument checks; `axis === nothing` selects the shift operator.
function _staggered_parameters(axis, shift)
    if axis !== nothing && !(axis isa Integer && 1 <= axis <= 3)
        throw(ArgumentError("distributed staggered derivative axis must be an integer in 1:3"))
    end
    if !(shift isa Tuple && length(shift) == 3 && all(_half_cell_offset, shift))
        throw(ArgumentError("distributed staggered shift must be three integers in -1:1"))
    end
    j = axis === nothing ? 0 : Int(axis)
    return j, (Int(shift[1]), Int(shift[2]), Int(shift[3]))
end

"""
    staggered_shift!(out, field, grid::DistributedFourierGrid, shift)
    staggered_shift(field, grid::DistributedFourierGrid, shift)

Collectively store the spectral interpolant of a real rank-owned field at the
half-cell points `x_i + shift[d] dx_d / 2`, where cell samples are
`x_i = (i - 1) dx_d` and `shift` is a three-tuple of integers in `-1:1`. Mode
`m` on an axis of `n` cells is multiplied by `cispi(shift[d] m / n)`; on a
shifted even axis the Nyquist mode is zeroed, because its real cosine
interpolant vanishes at every half-cell point. `shift = (0, 0, 0)` is the
identity up to transform rounding. Shifting by `+1` then `-1` on one even
axis therefore removes that axis' Nyquist component.

Each shifted axis allocates one `n_d`-entry complex phase vector per call.
Apart from the distributed FFT transposes, only scalar agreement collectives
(parameter broadcast, magnitude maximum, stage status) communicate; no rank
gathers the global field. The shift must agree on every rank. `out` may alias `field`; operand,
precision, alias and failure rules otherwise follow `deriv!`. The allocating
form publishes into a new `distributed_field(grid)`.
"""
function HybridPlasmaPIC.staggered_shift!(
    out,
    field,
    g::DistributedFourierGrid{T,<:Any,<:Any,<:Any,R},
    shift,
) where {T,R}
    context = "Distributed staggered shift"
    j::Int, s::NTuple{3,Int}, local_magnitude::Union{Float32,Float64} =
        HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "input validation") do
            axis, offsets = _staggered_parameters(nothing, shift)
            _require_physical_field("input", field, g)
            _require_physical_field("output", out, g)
            axis, offsets, _finite_magnitude(field)
        end
    return _staggered!(out::R, field::R, g, local_magnitude::T, j, s, context)
end

"""
    staggered_deriv!(out, field, grid::DistributedFourierGrid, axis, shift)
    staggered_deriv(field, grid::DistributedFourierGrid, axis, shift)

Collectively store `∂_axis field` evaluated at the half-cell points selected by
`shift` (see `staggered_shift!`). The multiplier is the Nyquist-zeroed
`i k_axis` of `deriv!` times the half-cell phase of every shifted axis, so
`shift = (0, 0, 0)` reproduces `deriv!` exactly. `axis` and `shift` must agree
on every rank. Storage, alias and communication rules follow `staggered_shift!`.
"""
function HybridPlasmaPIC.staggered_deriv!(
    out,
    field,
    g::DistributedFourierGrid{T,<:Any,<:Any,<:Any,R},
    axis,
    shift,
) where {T,R}
    context = "Distributed staggered derivative"
    j::Int, s::NTuple{3,Int}, local_magnitude::Union{Float32,Float64} =
        HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "input validation") do
            agreed_axis, offsets = _staggered_parameters(axis, shift)
            _require_physical_field("input", field, g)
            _require_physical_field("output", out, g)
            agreed_axis, offsets, _finite_magnitude(field)
        end
    return _staggered!(out::R, field::R, g, local_magnitude::T, j, s, context)
end

function HybridPlasmaPIC.staggered_shift(field, g::DistributedFourierGrid, shift)
    out = HybridPlasmaPIC.distributed_field(g)
    return HybridPlasmaPIC.staggered_shift!(out, field, g, shift)
end

function HybridPlasmaPIC.staggered_deriv(field, g::DistributedFourierGrid, axis, shift)
    out = HybridPlasmaPIC.distributed_field(g)
    return HybridPlasmaPIC.staggered_deriv!(out, field, g, axis, shift)
end

# `axis == 0` is the pure shift; otherwise the derivative multiplier is applied
# first so a zero shift performs exactly deriv!'s arithmetic.
function _staggered!(
    out::R,
    field::R,
    g::DistributedFourierGrid{T,F,A,B,R},
    local_magnitude::T,
    axis::Int,
    shift::NTuple{3,Int},
    context::String,
) where {T,F,A,B,R}
    comm = g.fft.comm
    # One integer encodes the axis in 0:3 and each half-cell offset in -1:1.
    code = axis + 4 * ((shift[1] + 1) + 3 * (shift[2] + 1) + 9 * (shift[3] + 1))
    agreed = MPI.Bcast(code, 0, comm)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "parameter agreement") do
        code == agreed || throw(
            ArgumentError("distributed staggered operator parameters differ between MPI ranks"),
        )
    end
    # Half-cell phases have unit or zero modulus, so the derivative gain bounds
    # the combined multiplier.
    scale = _agreed_scale(g, local_magnitude, axis == 0 ? one(T) : g.gain[axis])
    _forward_field!(g.spectral, field, g, scale, context)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "mode multiplication") do
        modes = PencilArrays.global_view(g.spectral)
        axis == 0 || SpectralOperators._apply_ik_store!(modes, modes, g.ik[axis], axis)
        for d = 1:3
            shift[d] == 0 && continue
            factors = _half_cell_factors(T, g.midx[d], shift[d])
            SpectralOperators._apply_ik_store!(modes, modes, factors, d)
        end
    end
    _inverse_field!(g.staging, g.spectral, g, scale, context)
    copyto!(parent(out), parent(g.staging))
    return out
end
