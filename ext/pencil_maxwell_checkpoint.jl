const _PENCIL_MAXWELL_MANIFEST = "pencil_maxwell_manifest.ser"
const _PENCIL_MAXWELL_GENERATION = "_pencil_maxwell_"

function _pencil_maxwell_checkpoint_config(model::DistributedMaxwellVacuum{T}, nranks) where {T}
    return (
        schema = 1,
        model = :distributed_maxwell_vacuum,
        integrator_policy = :synchronized_spectral_kdk_exact_affine_v1,
        derivative_policy = :represented_odd_nyquist_zero_curl_v1,
        layout_policy = :matching_physical_pencil_v1,
        T = T,
        n = model.g.n,
        L = model.g.L,
        dx = model.g.dx,
        c = model.c,
        nranks = nranks,
    )
end

function _pencil_maxwell_checkpoint_agreement(
    model::DistributedMaxwellVacuum{T},
    dir,
    nranks;
    repartition = false,
) where {T}
    return _agree_configuration(model.g.fft.comm, "Pencil Maxwell checkpoint") do
        _distributed_maxwell_mode(T)
        HybridPlasmaPIC._require_finite_positive_real("c", model.c, T)
        dir isa AbstractString || throw(ArgumentError("checkpoint directory must be a string"))
        !isempty(dir) || throw(ArgumentError("checkpoint directory must be nonempty"))
        repartition isa Bool || throw(ArgumentError("checkpoint repartition must be Bool"))
        String(dir), _pencil_maxwell_checkpoint_config(model, nranks), repartition
    end
end

function _pencil_maxwell_checkpoint_keys(record, required)
    HybridPlasmaPIC._validate_checkpoint_container(record, required)
    length(keys(record)) == length(required) ||
        throw(ArgumentError("Pencil Maxwell checkpoint contains unsupported fields"))
    return nothing
end

function _pencil_maxwell_checkpoint_common(
    record,
    model::DistributedMaxwellVacuum{T},
    nranks,
) where {T}
    expected = _pencil_maxwell_checkpoint_config(model, nranks)
    for name in keys(expected)
        value, reference = getproperty(record, name), getproperty(expected, name)
        typeof(value) === typeof(reference) && isequal(value, reference) ||
            throw(ArgumentError("Pencil Maxwell checkpoint $name does not match the model"))
    end
    record.time isa T && isfinite(record.time) && record.time >= zero(T) ||
        throw(ArgumentError("Pencil Maxwell checkpoint time must be finite, nonnegative and $T"))
    record.step isa Int && record.step >= 0 ||
        throw(ArgumentError("Pencil Maxwell checkpoint step must be a nonnegative Int"))
    return nothing
end

function _pencil_maxwell_checkpoint_layout(model::DistributedMaxwellVacuum)
    field = model.fields.E[1]
    ranges = PencilArrays.range_local(field, PencilArrays.LogicalOrder())
    return (
        logical_ranges = ntuple(d -> (Int(first(ranges[d])), Int(last(ranges[d]))), 3),
        permutation = PencilArrays.permutation(field) * (1, 2, 3),
        parent_size = size(parent(field)),
    )
end

function _pencil_maxwell_generation_name(name)
    return _pencil_checkpoint_generation_name(name, _PENCIL_MAXWELL_GENERATION, "Pencil Maxwell")
end

function _pencil_maxwell_generation_path(dir, name)
    return _pencil_checkpoint_generation_path(
        dir,
        name,
        _PENCIL_MAXWELL_GENERATION,
        "Pencil Maxwell",
    )
end

function _pencil_maxwell_digest(value)
    return _pencil_checkpoint_digest(value, "Pencil Maxwell")
end

function _pencil_maxwell_file_digest(path)
    return _pencil_checkpoint_file_digest(path, "Pencil Maxwell")
end

function _pencil_maxwell_manifest(path, model, nranks; repartition = false)
    envelope = HybridPlasmaPIC.Serialization.deserialize(path)
    _pencil_maxwell_checkpoint_keys(envelope, (:schema, :model, :payload, :sha256))
    envelope.schema === 1 && envelope.model === :pencil_maxwell_manifest ||
        throw(ArgumentError("unsupported Pencil Maxwell manifest envelope"))
    envelope.payload isa Vector{UInt8} ||
        throw(ArgumentError("Pencil Maxwell manifest payload must be serialized bytes"))
    digest = _pencil_maxwell_digest(envelope.sha256)
    bytes2hex(HybridPlasmaPIC.SHA.sha256(envelope.payload)) == digest ||
        throw(ArgumentError("Pencil Maxwell manifest checksum mismatch"))
    record = HybridPlasmaPIC._deserialize_mpi_payload(NamedTuple, envelope.payload)
    required = (
        keys(_pencil_maxwell_checkpoint_config(model, nranks))...,
        :time,
        :step,
        :generation,
        :rank_files,
        :rank_sha256,
    )
    _pencil_maxwell_checkpoint_keys(record, required)
    source_ranks = nranks
    if repartition
        record.nranks isa Int && 1 <= record.nranks <= prod(Base.tail(model.g.n)) ||
            throw(ArgumentError("Pencil Maxwell saved rank count must fit the physical grid"))
        source_ranks = record.nranks
    end
    _pencil_maxwell_checkpoint_common(record, model, source_ranks)
    record.generation isa String || throw(ArgumentError("checkpoint generation must be a String"))
    _pencil_maxwell_generation_name(record.generation)
    record.rank_files isa Tuple && length(record.rank_files) == source_ranks &&
        all(r -> isequal(record.rank_files[r], HybridPlasmaPIC._mpi_checkpoint_rank_filename(r)), 1:source_ranks) ||
        throw(ArgumentError("Pencil Maxwell manifest requires canonical ordered rank filenames"))
    record.rank_sha256 isa Tuple && length(record.rank_sha256) == source_ranks ||
        throw(ArgumentError("Pencil Maxwell manifest requires one digest per saved rank"))
    foreach(_pencil_maxwell_digest, record.rank_sha256)
    return record
end

function _pencil_maxwell_envelope(manifest)
    payload = HybridPlasmaPIC._serialize_mpi_payload(manifest)
    HybridPlasmaPIC._check_mpi_count(length(payload), "Pencil Maxwell manifest payload")
    return (
        schema = 1,
        model = :pencil_maxwell_manifest,
        payload = payload,
        sha256 = bytes2hex(HybridPlasmaPIC.SHA.sha256(payload)),
    )
end

# The fixed generation-name broadcast cannot use unguarded MPI.bcast: encoding,
# receiver allocation and decoding must agree before the next collective.
function _pencil_maxwell_broadcast_generation(name, comm, rank)
    return _pencil_checkpoint_broadcast_generation(
        name,
        comm,
        rank,
        _PENCIL_MAXWELL_GENERATION,
        "Pencil Maxwell",
    )
end

function _pencil_maxwell_remove_generation(dir, generation, nranks)
    return _pencil_checkpoint_remove_generation(
        dir,
        generation,
        nranks,
        _PENCIL_MAXWELL_GENERATION,
        "Pencil Maxwell",
    )
end

"""
    save_mpi_checkpoint(dir, model::DistributedMaxwellVacuum) -> manifest_path

Collectively checkpoint matching-layout periodic physical-pencil Maxwell state.
Each rank writes only six detached owned-cell arrays. A distinct schema-1 manifest
records configuration/phase, canonical rank files and their streamed SHA-256
digests; its serialized payload is checksummed before atomic publication. No
plan, communicator or scratch is serialized. Every rank file closes before the
manifest replaces the prior checkpoint. Pre-publication failure preserves the
old manifest; superseded cleanup failure reports the new checkpoint already usable.

The directory is shared and has exclusive save/load access. Generation symlinks
and noncanonical rank names reject; cleanup never removes unknown files or recurses.
Path resolution retains symlink/`..` semantics. MPI/fatal resource exclusions,
trusted Julia Serialization files and no crash-durability guarantee apply.
"""
function HybridPlasmaPIC.save_mpi_checkpoint(dir, model::DistributedMaxwellVacuum)
    comm = model.g.fft.comm
    rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    context = "Pencil Maxwell checkpoint"
    raw_dir, _, _ = _pencil_maxwell_checkpoint_agreement(model, dir, nranks)
    _distributed_maxwell_state_agreement(model, context)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "save preflight") do
        _distributed_maxwell_storage(model)
        _distributed_maxwell_finite_fields(model.fields)
    end
    state = HybridPlasmaPIC._mpi_collective_stage(comm, context, "snapshot preparation") do
        merge(
            _pencil_maxwell_checkpoint_config(model, nranks),
            (time = model.time[], step = model.step[], rank = rank),
            _pencil_maxwell_checkpoint_layout(model),
            (
                fields = (
                    E = map(a -> copy(parent(a)), model.fields.E),
                    B = map(a -> copy(parent(a)), model.fields.B),
                ),
            ),
        )
    end
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "directory setup") do
        rank == 0 && mkpath(raw_dir)
    end
    directory = first(_agree_configuration(comm, context) do
        (realpath(raw_dir),)
    end)
    manifest_path = joinpath(directory, _PENCIL_MAXWELL_MANIFEST)
    previous, owned_generation =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation setup") do
            if rank == 0
                old =
                    ispath(manifest_path) ? _pencil_maxwell_manifest(manifest_path, model, nranks) :
                    nothing
                if old !== nothing
                    location = _pencil_maxwell_generation_path(directory, old.generation)
                    for r = 1:nranks
                        _pencil_maxwell_file_digest(joinpath(location, old.rank_files[r])) ==
                        old.rank_sha256[r] || throw(
                            ArgumentError(
                                "superseded Pencil Maxwell checkpoint rank checksum mismatch",
                            ),
                        )
                    end
                end
                old,
                basename(
                    mktempdir(directory; prefix = _PENCIL_MAXWELL_GENERATION, cleanup = false),
                )
            else
                nothing, ""
            end
        end
    try
        generation = _pencil_maxwell_broadcast_generation(owned_generation, comm, rank)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank write") do
            location = _pencil_maxwell_generation_path(directory, generation)
            path = joinpath(location, HybridPlasmaPIC._mpi_checkpoint_rank_filename(rank + 1))
            !ispath(path) && !islink(path) ||
                throw(ArgumentError("new Pencil Maxwell rank file already exists"))
            HybridPlasmaPIC._atomic_serialize(path, state)
        end
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "manifest publication") do
            if rank == 0
                location = _pencil_maxwell_generation_path(directory, owned_generation)
                files = ntuple(r -> HybridPlasmaPIC._mpi_checkpoint_rank_filename(r), nranks)
                digests = map(name -> _pencil_maxwell_file_digest(joinpath(location, name)), files)
                manifest = merge(
                    _pencil_maxwell_checkpoint_config(model, nranks),
                    (
                        time = state.time,
                        step = state.step,
                        generation = owned_generation,
                        rank_files = files,
                        rank_sha256 = digests,
                    ),
                )
                HybridPlasmaPIC._atomic_serialize(manifest_path, _pencil_maxwell_envelope(manifest))
            end
        end
    catch original
        (
            original isa InterruptException ||
            original isa OutOfMemoryError ||
            original isa StackOverflowError
        ) && rethrow()
        trace = catch_backtrace()
        try
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "failed generation cleanup") do
                rank == 0 && _pencil_maxwell_remove_generation(directory, owned_generation, nranks)
            end
        catch cleanup_error
            (
                cleanup_error isa InterruptException ||
                cleanup_error isa OutOfMemoryError ||
                cleanup_error isa StackOverflowError
            ) && rethrow()
            throw(
                CompositeException([
                    CapturedException(original, trace),
                    CapturedException(cleanup_error, catch_backtrace()),
                ]),
            )
        end
        rethrow()
    end
    try
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "superseded generation cleanup") do
            rank == 0 &&
                previous !== nothing &&
                _pencil_maxwell_remove_generation(directory, previous.generation, nranks)
        end
    catch cleanup_error
        (
            cleanup_error isa InterruptException ||
            cleanup_error isa OutOfMemoryError ||
            cleanup_error isa StackOverflowError
        ) && rethrow()
        throw(
            CompositeException([
                ErrorException(
                    "Pencil Maxwell checkpoint was published, but superseded-file cleanup failed",
                ),
                CapturedException(cleanup_error, catch_backtrace()),
            ]),
        )
    end
    return manifest_path
end

function _pencil_maxwell_rank_state(path, digest)
    return _pencil_checkpoint_rank_state(path, digest, "Pencil Maxwell")
end

function _pencil_maxwell_validate_rank_state(
    state,
    manifest,
    model::DistributedMaxwellVacuum{T},
    rank,
    nranks,
    layout = _pencil_maxwell_checkpoint_layout(model),
) where {T}
    required = (
        keys(_pencil_maxwell_checkpoint_config(model, nranks))...,
        :time,
        :step,
        :rank,
        keys(layout)...,
        :fields,
    )
    _pencil_maxwell_checkpoint_keys(state, required)
    _pencil_maxwell_checkpoint_common(state, model, nranks)
    state.rank isa Int && state.rank == rank ||
        throw(ArgumentError("Pencil Maxwell checkpoint rank mismatch"))
    isequal(state.time, manifest.time) && state.step == manifest.step ||
        throw(ArgumentError("Pencil Maxwell rank phase differs from the manifest"))
    for name in keys(layout)
        value, expected = getproperty(state, name), getproperty(layout, name)
        typeof(value) === typeof(expected) && isequal(value, expected) ||
            throw(ArgumentError("Pencil Maxwell checkpoint $name differs from the current layout"))
    end
    _pencil_maxwell_checkpoint_keys(state.fields, (:E, :B))
    for components in (state.fields.E, state.fields.B)
        components isa NTuple{3,Array{T,3}} || throw(
            ArgumentError("Pencil Maxwell checkpoint fields must be three-tuples of Array{$T,3}"),
        )
        for array in components
            size(array) == layout.parent_size ||
                throw(DimensionMismatch("Pencil Maxwell checkpoint parent-array shape mismatch"))
        end
    end
    _distributed_maxwell_finite_fields(state.fields)
    incoming = (state.fields.E..., state.fields.B...)
    destination = (
        model.fields.E...,
        model.fields.B...,
        model._candidate.E...,
        model._candidate.B...,
        model._curl...,
    )
    for i in eachindex(incoming)
        for j = 1:(i-1)
            Base.mightalias(incoming[i], incoming[j]) &&
                throw(ArgumentError("Pencil Maxwell incoming field arrays must be independent"))
        end
        for array in destination
            Base.mightalias(incoming[i], parent(array)) && throw(
                ArgumentError(
                    "Pencil Maxwell incoming fields must be detached from destination storage",
                ),
            )
        end
    end
    return nothing
end

# The v1 manifest doesn't duplicate rank-local bounds. Check the recorded
# logical box and memory permutation before trusting either to locate samples.
function _pencil_maxwell_saved_layout(state, n)
    state isa NamedTuple && hasproperty(state, :logical_ranges) &&
        hasproperty(state, :permutation) ||
        throw(ArgumentError("Pencil Maxwell saved rank needs logical bounds and a memory permutation"))
    ranges, order = state.logical_ranges, state.permutation
    ranges isa NTuple{3,Tuple{Int,Int}} && ranges[1] == (1, n[1]) &&
        all(d -> 1 <= ranges[d][1] <= ranges[d][2] <= n[d], 1:3) ||
        throw(ArgumentError("Pencil Maxwell saved logical bounds are invalid"))
    order isa NTuple{3,Int} && allunique(order) && all(d -> 1 <= d <= 3, order) ||
        throw(ArgumentError("Pencil Maxwell saved memory permutation is invalid"))
    return (
        logical_ranges = ranges,
        permutation = order,
        parent_size = ntuple(d -> ranges[order[d]][2] - ranges[order[d]][1] + 1, 3),
    )
end

function _pencil_maxwell_collect_saved_ranges(model, manifest, location, rank, nranks, context)
    comm = model.g.fft.comm
    source_ranks = manifest.nranks
    local_bounds = HybridPlasmaPIC._mpi_collective_stage(comm, context, "saved pencil discovery") do
        HybridPlasmaPIC._check_mpi_count(6 * BigInt(source_ranks), "Pencil Maxwell saved logical bounds")
        bounds = zeros(Int, 6, source_ranks)
        for source = (rank+1):nranks:source_ranks
            path = joinpath(location, manifest.rank_files[source])
            state = _pencil_maxwell_rank_state(path, manifest.rank_sha256[source])
            layout = _pencil_maxwell_saved_layout(state, model.g.n)
            _pencil_maxwell_validate_rank_state(state, manifest, model, source - 1, source_ranks, layout)
            for d = 1:3
                bounds[2d-1, source], bounds[2d, source] = layout.logical_ranges[d]
            end
        end
        bounds
    end
    # Exactly one rank read and supplied each column. Only metadata cross MPI.
    bounds = MPI.Allreduce(local_bounds, +, comm)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "saved pencil cover") do
        owned = [ntuple(d -> bounds[2d-1, source]:bounds[2d, source], 3) for source = 1:source_ranks]
        partitions = ntuple(d -> sort!(unique([box[d] for box in owned]); by = first), 3)
        _pencil_partition_cover(partitions, map(axis -> map(first, axis), partitions), model.g.n)
        prod(axis -> BigInt(length(axis)), partitions) == source_ranks &&
            length(Set(owned)) == source_ranks ||
            throw(ArgumentError("Pencil Maxwell saved ranks do not form a unique Cartesian cover"))
        owned
    end
end

function _pencil_maxwell_repartition_rank(model, manifest, location, source_boxes)
    owned = PencilArrays.range_local(model.fields.E[1], PencilArrays.LogicalOrder())
    candidate = (model._candidate.E..., model._candidate.B...)
    targets = map(PencilArrays.global_view, candidate)
    copied = 0
    for (source, box) in enumerate(source_boxes)
        overlap = ntuple(d -> max(first(box[d]), first(owned[d])):min(last(box[d]), last(owned[d])), 3)
        any(isempty, overlap) && continue
        path = joinpath(location, manifest.rank_files[source])
        state = _pencil_maxwell_rank_state(path, manifest.rank_sha256[source])
        layout = _pencil_maxwell_saved_layout(state, model.g.n)
        layout.logical_ranges == map(r -> (first(r), last(r)), box) ||
            throw(ArgumentError("Pencil Maxwell logical bounds differ from the discovered layout"))
        _pencil_maxwell_validate_rank_state(state, manifest, model, source - 1, manifest.nranks, layout)
        fields = (state.fields.E..., state.fields.B...)
        order = layout.permutation
        for I in CartesianIndices(overlap)
            J = ntuple(d -> I[order[d]] - first(box[order[d]]) + 1, 3)
            for c = 1:6
                targets[c][I] = fields[c][J...]
            end
        end
        copied += length(CartesianIndices(overlap))
    end
    copied == length(parent(model.fields.E[1])) ||
        throw(ArgumentError("Pencil Maxwell saved fields do not cover this destination pencil"))
    return (
        fields = (E = map(parent, model._candidate.E), B = map(parent, model._candidate.B)),
        time = manifest.time,
        step = manifest.step,
    )
end

"""
    load_mpi_checkpoint!(model::DistributedMaxwellVacuum, dir; repartition=false) -> model

Collectively restore the distinct matching-rank/layout checkpoint. Checksummed
manifest/configuration agreement and each rank-file digest precede decoding the
detached fields. Required policies, phase, logical ranges, memory permutation,
ordinary array shape/type, finite values and input/destination independence all
validate on every rank before six plain copies and clock stores. Stale destination
field/time values are replaceable; destination storage and immutable configuration
must remain valid. Physical arrays and clock Ref identities persist.

With `repartition=true`, read the saved pencil boxes from the verified rank
files and copy the intersections of the six carried fields into the new layout.
The global grid and vacuum wave speed must match. All ranks must agree on the
mode. Plans and scratch retain the destination layout. The shared-filesystem,
exclusive-access, schema, and MPI/fatal-resource limits of save apply.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(model::DistributedMaxwellVacuum, dir; repartition = false)
    comm = model.g.fft.comm
    rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    context = "Pencil Maxwell checkpoint"
    raw_dir, _, repartition = _pencil_maxwell_checkpoint_agreement(model, dir, nranks; repartition)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "restore destination storage") do
        _distributed_maxwell_storage(model)
    end
    directory = first(_agree_configuration(comm, context) do
        (realpath(raw_dir),)
    end)
    manifest, location = _agree_configuration(comm, context) do
        record = _pencil_maxwell_manifest(
            joinpath(directory, _PENCIL_MAXWELL_MANIFEST), model, nranks; repartition,
        )
        record, _pencil_maxwell_generation_path(directory, record.generation)
    end
    source_boxes = repartition ? _pencil_maxwell_collect_saved_ranges(
        model, manifest, location, rank, nranks, context,
    ) : nothing
    saved = HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank restore preflight") do
        if source_boxes !== nothing
            return _pencil_maxwell_repartition_rank(model, manifest, location, source_boxes)
        end
        path = joinpath(location, manifest.rank_files[rank+1])
        state = _pencil_maxwell_rank_state(path, manifest.rank_sha256[rank+1])
        _pencil_maxwell_validate_rank_state(state, manifest, model, rank, nranks)
        state
    end
    for c = 1:3
        copyto!(parent(model.fields.E[c]), saved.fields.E[c])
        copyto!(parent(model.fields.B[c]), saved.fields.B[c])
    end
    model.time[] = saved.time
    model.step[] = saved.step
    return model
end
