# File, checksum, generation and publication mechanics shared by the pencil
# models. Schemas, phases, configurations and restores stay with each model.
# A policy holds the file name of the manifest, the name prefix of the
# generations, the tag of the envelope and the label that starts each message.
#
# The type of a record holds the whole configuration of its model, and every function that a
# model passes has its own type. The functions below run once per file. They are not
# specialized on these types, because each configuration would compile them again.

# The entries of every manifest that follow the configuration and the phase.
const _PENCIL_CHECKPOINT_FILES = (:generation, :rank_files, :rank_sha256)

function _pencil_checkpoint_generation_path(dir, name, policy)
    location = joinpath(dir, name)
    !islink(location) && isdir(location) ||
        throw(ArgumentError("$(policy.label) checkpoint generation must be an ordinary directory"))
    return location
end

function _pencil_checkpoint_file_digest(path, label)
    !islink(path) && isfile(path) ||
        throw(ArgumentError("$label rank file must be an ordinary file"))
    return open(path, "r") do io
        bytes2hex(HybridPlasmaPIC.SHA.sha256(io))
    end
end

function _pencil_checkpoint_remove_generation(dir, generation, nranks, policy)
    location = _pencil_checkpoint_generation_path(dir, generation, policy)
    # Nonrecursive removal preserves unknown entries and reports their presence.
    for rank = 1:nranks
        rm(joinpath(location, HybridPlasmaPIC._mpi_checkpoint_rank_filename(rank)); force = true)
    end
    rm(location)
    return nothing
end

_pencil_checkpoint_terminal(err) =
    err isa Union{InterruptException,OutOfMemoryError,StackOverflowError,MPI.MPIError}

function _pencil_checkpoint_envelope(@nospecialize(manifest), policy)
    payload = HybridPlasmaPIC._serialize_mpi_payload(manifest)
    HybridPlasmaPIC._check_mpi_count(length(payload), "$(policy.label) manifest payload")
    return (
        schema = 1,
        model = policy.tag,
        payload = payload,
        sha256 = bytes2hex(HybridPlasmaPIC.SHA.sha256(payload)),
    )
end

# A stored record must have exactly the required fields.
Base.@nospecializeinfer function _pencil_checkpoint_keys(
    @nospecialize(record),
    @nospecialize(required),
    label,
)
    HybridPlasmaPIC._validate_checkpoint_container(record, required)
    length(keys(record)) == length(required) ||
        throw(ArgumentError("$label checkpoint contains unsupported fields"))
    return nothing
end

# Verify the envelope of a manifest and decode the record in it.
function _pencil_checkpoint_manifest(path, policy)
    (; tag, label) = policy
    !islink(path) && isfile(path) ||
        throw(ArgumentError("$label manifest must be an ordinary file"))
    envelope = HybridPlasmaPIC.Serialization.deserialize(path)
    _pencil_checkpoint_keys(envelope, (:schema, :model, :payload, :sha256), label)
    envelope.schema === 1 && envelope.model === tag && envelope.payload isa Vector{UInt8} ||
        throw(ArgumentError("unsupported $label manifest envelope"))
    bytes2hex(HybridPlasmaPIC.SHA.sha256(envelope.payload)) == envelope.sha256 ||
        throw(ArgumentError("$label manifest checksum mismatch"))
    return HybridPlasmaPIC._deserialize_mpi_payload(NamedTuple, envelope.payload)
end

# A manifest names one generation, and one file and one digest per saved rank.
Base.@nospecializeinfer function _pencil_checkpoint_saved_files(
    @nospecialize(record),
    nranks,
    policy,
)
    (; prefix, label) = policy
    name = HybridPlasmaPIC._validate_mpi_checkpoint_filename(record.generation)
    startswith(name, prefix) && length(name) > length(prefix) ||
        throw(ArgumentError("invalid $label checkpoint generation"))
    isequal(record.rank_files, ntuple(HybridPlasmaPIC._mpi_checkpoint_rank_filename, nranks)) ||
        throw(ArgumentError("$label manifest requires canonical ordered rank filenames"))
    record.rank_sha256 isa Tuple && length(record.rank_sha256) == nranks ||
        throw(ArgumentError("$label manifest requires one digest per saved rank"))
    return record
end

function _pencil_checkpoint_check_options(dir, repartition)
    dir isa AbstractString && !isempty(dir) ||
        throw(ArgumentError("checkpoint directory must be a nonempty string"))
    repartition isa Bool || throw(ArgumentError("checkpoint repartition must be Bool"))
    return nothing
end

# A manifest or rank record repeats the configuration of its model.
Base.@nospecializeinfer function _pencil_checkpoint_matches(
    @nospecialize(record),
    @nospecialize(expected),
    label,
)
    for name in keys(expected)
        value, reference = getproperty(record, name), getproperty(expected, name)
        typeof(value) === typeof(reference) && isequal(value, reference) ||
            throw(ArgumentError("$label checkpoint $name does not match the model"))
    end
    return nothing
end

# It also holds the clock of an initialized particle model in the precision of the grid.
function _pencil_checkpoint_clock(@nospecialize(record), ::Type{T}, label) where {T}
    record.initialized === true &&
        record.primed isa Bool &&
        record.last_dt isa T &&
        record.time isa T &&
        record.step isa Int ||
        throw(ArgumentError("$label checkpoint requires the typed clock of an initialized model"))
    return nothing
end

# Read a manifest and compare it with `configuration`, the record of the present model. With
# `repartition` the saved number of ranks and their pencils can differ. `check(record)`
# validates the clock and the histories of one kind of model.
Base.@nospecializeinfer function _pencil_checkpoint_model_manifest(
    @nospecialize(check),
    path,
    @nospecialize(configuration),
    @nospecialize(phases),
    n,
    policy;
    repartition,
)
    record = _pencil_checkpoint_manifest(path, policy)
    return _pencil_checkpoint_model_record(
        check,
        record,
        configuration,
        phases,
        n,
        policy;
        repartition,
    )
end

# A model may have a versioned numerical policy inside its configuration.
# Select that policy from the checksummed record, then check that same
# record without reopening a manifest that could have been replaced.
Base.@nospecializeinfer function _pencil_checkpoint_model_record(
    @nospecialize(check),
    @nospecialize(record),
    @nospecialize(configuration),
    @nospecialize(phases),
    n,
    policy;
    repartition,
)
    required = (keys(configuration)..., phases..., _PENCIL_CHECKPOINT_FILES...)
    _pencil_checkpoint_keys(record, required, policy.label)
    if repartition
        (; nranks, owned_ranges) = record
        _pencil_checkpoint_source_ranges(owned_ranges, n, nranks, policy.label)
        configuration = merge(configuration, (; nranks, owned_ranges))
    end
    _pencil_checkpoint_matches(record, configuration, policy.label)
    check(record)
    return _pencil_checkpoint_saved_files(record, configuration.nranks, policy)
end

# Agree on the directory, on the manifest that `read_manifest(path)` returns
# and on the location of its generation.
Base.@nospecializeinfer function _pencil_checkpoint_open(
    @nospecialize(read_manifest),
    raw_dir,
    policy,
    comm,
)
    context = "$(policy.label) checkpoint"
    directory = first(_agree_configuration(comm, context) do
        (realpath(raw_dir),)
    end)
    return _agree_configuration(comm, context) do
        record = read_manifest(joinpath(directory, policy.manifest))
        record, _pencil_checkpoint_generation_path(directory, record.generation, policy)
    end
end

# Every rank hashes its own file, so no rank reads the whole checkpoint.
function _pencil_checkpoint_rank_digests(directory, generation, policy, comm, phase)
    (; label) = policy
    own = HybridPlasmaPIC._mpi_collective_stage(comm, "$label checkpoint", phase) do
        location = _pencil_checkpoint_generation_path(directory, generation, policy)
        file = HybridPlasmaPIC._mpi_checkpoint_rank_filename(Int(MPI.Comm_rank(comm)) + 1)
        NTuple{32,UInt8}(hex2bytes(_pencil_checkpoint_file_digest(joinpath(location, file), label)))
    end
    return Tuple(map(bytes2hex, MPI.Allgather(own, comm)))
end

# Publish one generation of a validated model. `read_manifest(path)` checks the
# manifest being replaced, `rank_record(generation)` returns this rank's file
# and `manifest_record(generation, files, digests)` returns the manifest. The
# records may alias the live state: every file closes before this call returns.
Base.@nospecializeinfer function _pencil_checkpoint_publish(
    @nospecialize(read_manifest),
    @nospecialize(rank_record),
    @nospecialize(manifest_record),
    raw_dir,
    policy,
    comm,
)
    rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    (; prefix, label) = policy
    context = "$label checkpoint"
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "directory setup") do
        rank == 0 && mkpath(raw_dir)
    end
    directory = first(_agree_configuration(comm, context) do
        (realpath(raw_dir),)
    end)
    manifest_path = joinpath(directory, policy.manifest)
    previous = HybridPlasmaPIC._mpi_collective_stage(comm, context, "superseded manifest") do
        rank == 0 && (islink(manifest_path) || ispath(manifest_path)) ?
        read_manifest(manifest_path) : nothing
    end
    superseded = MPI.bcast(previous === nothing ? "" : previous.generation, 0, comm)::String
    old_digests =
        isempty(superseded) ? () :
        _pencil_checkpoint_rank_digests(
            directory,
            superseded,
            policy,
            comm,
            "superseded rank files",
        )
    owned_generation = HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation setup") do
        rank == 0 || return ""
        previous === nothing ||
            old_digests == previous.rank_sha256 ||
            throw(ArgumentError("superseded $label checkpoint rank checksum mismatch"))
        basename(mktempdir(directory; prefix, cleanup = false))
    end
    try
        generation = MPI.bcast(owned_generation, 0, comm)::String
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank write") do
            location = _pencil_checkpoint_generation_path(directory, generation, policy)
            path = joinpath(location, HybridPlasmaPIC._mpi_checkpoint_rank_filename(rank + 1))
            HybridPlasmaPIC._atomic_serialize(path, rank_record(generation))
        end
        digests = _pencil_checkpoint_rank_digests(directory, generation, policy, comm, "rank files")
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "manifest publication") do
            rank == 0 || return nothing
            files = ntuple(HybridPlasmaPIC._mpi_checkpoint_rank_filename, nranks)
            manifest = manifest_record(generation, files, digests)
            HybridPlasmaPIC._atomic_serialize(
                manifest_path,
                _pencil_checkpoint_envelope(manifest, policy),
            )
            return nothing
        end
    catch original
        _pencil_checkpoint_terminal(original) && rethrow()
        failure = CapturedException(original, catch_backtrace())
        try
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "failed generation cleanup") do
                rank == 0 && _pencil_checkpoint_remove_generation(
                    directory,
                    owned_generation,
                    nranks,
                    policy,
                )
            end
        catch cleanup_error
            _pencil_checkpoint_terminal(cleanup_error) && rethrow()
            throw(
                CompositeException([failure, CapturedException(cleanup_error, catch_backtrace())]),
            )
        end
        rethrow()
    end
    try
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "superseded generation cleanup") do
            previous === nothing ||
                _pencil_checkpoint_remove_generation(directory, previous.generation, nranks, policy)
        end
    catch cleanup_error
        _pencil_checkpoint_terminal(cleanup_error) && rethrow()
        throw(
            CompositeException([
                ErrorException(
                    "$label checkpoint was published, but superseded-file cleanup failed",
                ),
                CapturedException(cleanup_error, catch_backtrace()),
            ]),
        )
    end
    return manifest_path
end

function _pencil_checkpoint_rank_state(path, digest, label)
    _pencil_checkpoint_file_digest(path, label) == digest ||
        throw(ArgumentError("$label rank checksum mismatch"))
    return HybridPlasmaPIC.Serialization.deserialize(path)
end

# The boxes of the saved ranks must be pencils along x that divide the grid.
function _pencil_checkpoint_source_ranges(owned, n, nranks, label)
    D = length(n)
    nranks isa Int &&
        owned isa Tuple &&
        length(owned) == nranks &&
        all(r -> r isa NTuple{D,UnitRange{Int}}, owned) ||
        throw(ArgumentError("$label saved rank ranges have the wrong shape or type"))
    all(r -> r[1] == 1:n[1], owned) ||
        throw(ArgumentError("$label saved input pencils must own the complete x axis"))
    partitions = ntuple(d -> sort!(unique([r[d] for r in owned]); by = first), D)
    _pencil_partition_cover(partitions, map(axis -> map(first, axis), partitions), n)
    prod(axis -> BigInt(length(axis)), partitions) == nranks && allunique(owned) ||
        throw(ArgumentError("$label saved ranks do not form a unique Cartesian cover"))
    return owned
end

# The place and the memory order of the part of a distributed field on this rank.
function _pencil_checkpoint_layout(field)
    ranges = PencilArrays.range_local(field, PencilArrays.LogicalOrder())
    return (
        logical_ranges = map(r -> (Int(first(r)), Int(last(r))), ranges),
        permutation = PencilArrays.permutation(field) * (1, 2, 3),
        parent_size = size(parent(field)),
    )
end

# The same for a saved rank with the cells `owned`. PencilFFTs never permutes physical fields.
_pencil_checkpoint_saved_layout(owned) = (
    logical_ranges = map(r -> (first(r), last(r)), owned),
    permutation = (1, 2, 3),
    parent_size = map(length, owned),
)

# A rank record has the given fields, the number of its rank and the clock of the manifest.
Base.@nospecializeinfer function _pencil_checkpoint_rank_header(
    @nospecialize(state),
    @nospecialize(manifest),
    rank,
    @nospecialize(fields),
    @nospecialize(phases),
    label,
)
    _pencil_checkpoint_keys(state, (fields..., phases..., :rank), label)
    state.rank === rank || throw(ArgumentError("$label checkpoint rank mismatch"))
    all(name -> isequal(getproperty(state, name), getproperty(manifest, name)), phases) ||
        throw(ArgumentError("$label rank phase differs from the manifest"))
    return nothing
end

# Compare the arrays of a rank record with `live`, the named fields of the model, and with
# `layout`, their place and memory order.
Base.@nospecializeinfer function _pencil_checkpoint_rank_fields(
    @nospecialize(state),
    @nospecialize(live),
    layout,
    ::Type{T},
    label,
) where {T}
    for (name, expected) in pairs(layout)
        value = getproperty(state, name)
        typeof(value) === typeof(expected) && isequal(value, expected) ||
            throw(ArgumentError("$label checkpoint $name differs from the saved pencil"))
    end
    _pencil_checkpoint_keys(state.fields, keys(live), label)
    for (name, field) in pairs(live)
        saved = getproperty(state.fields, name)
        saved isa (field isa Tuple ? NTuple{length(field),Array{T,3}} : Array{T,3}) ||
            throw(ArgumentError("$label checkpoint requires ordinary Array fields"))
        for array in (saved isa Tuple ? saved : (saved,))
            size(array) == layout.parent_size ||
                throw(DimensionMismatch("$label checkpoint parent-array shape mismatch"))
            all(isfinite, array) || throw(ArgumentError("$label checkpoint fields must be finite"))
        end
    end
    return nothing
end

# Decode the particles of a rank record. They keep the order, charge and mass of the species
# and lie in the box of the saved rank.
Base.@nospecializeinfer function _pencil_checkpoint_rank_species(
    @nospecialize(state),
    model,
    owned,
    label,
)
    T, P = eltype(model.g.L), eltype(model.owners)
    state.species isa Vector && length(state.species) == length(model.owners) ||
        throw(ArgumentError("$label checkpoint requires one ordered record per species"))
    populations = P[]
    for (record, scalars) in zip(state.species, model._species_scalars)
        _pencil_checkpoint_keys(record, HybridPlasmaPIC._CHECKPOINT_PARTICLE_FIELDS, label)
        ps = HybridPlasmaPIC._checkpoint_species(record, Val(3), T)
        ps isa P || throw(ArgumentError("$label checkpoint requires particles in Vectors"))
        isequal((ps.q, ps.m), scalars) ||
            throw(ArgumentError("$label checkpoint particle q/m differs from the model"))
        push!(populations, ps)
    end
    _pencil_require_populations(populations, T)
    _pencil_owned_particles(populations, model.g, owned)
    return populations
end

# Copy the cells of this rank from the saved pencils that hold them. `check(state, rank,
# layout, owned)` validates one record. It can return its particles, and
# `arrays(fields)` lists its arrays in the order of the targets.
Base.@nospecializeinfer function _pencil_checkpoint_read_ranks!(
    @nospecialize(check),
    @nospecialize(arrays),
    targets,
    @nospecialize(manifest),
    location,
    label;
    read_rank = (path, digest, rank) -> _pencil_checkpoint_rank_state(path, digest, label),
    receive = (particles, box) -> nothing,
)
    box = PencilArrays.range_local(first(targets), PencilArrays.LogicalOrder())
    views = map(PencilArrays.global_view, targets)
    for (s, owned) in enumerate(manifest.owned_ranges)
        overlap = map(intersect, box, owned)
        any(isempty, overlap) && continue
        path = joinpath(location, manifest.rank_files[s])
        state = read_rank(path, manifest.rank_sha256[s], s - 1)
        particles = check(state, s - 1, _pencil_checkpoint_saved_layout(owned), owned)
        _pencil_checkpoint_copy_intersection!(views, arrays(state.fields), overlap, owned)
        receive(particles, box)
    end
    return nothing
end

# Read the fields and the particles of a particle model. The particles keep the order of the
# saved files, so a restore on the same pencils returns them unchanged.
Base.@nospecializeinfer function _pencil_checkpoint_read_model!(
    @nospecialize(check),
    @nospecialize(arrays),
    targets,
    model,
    @nospecialize(manifest),
    location,
    label;
    options...,
)
    _pencil_restore_owners(model)
    T = eltype(model.g.L)
    populations = eltype(model.owners)[
        HybridPlasmaPIC.ParticleSet{3,T}(0; q, m) for (q, m) in model._species_scalars
    ]
    receive(particles, box) =
        foreach(populations, particles) do destination, ps
            _pencil_checkpoint_append_owned!(destination, ps, model.g, box)
        end
    _pencil_checkpoint_read_ranks!(
        check,
        arrays,
        targets,
        manifest,
        location,
        label;
        receive,
        options...,
    )
    return populations
end

# The targets have global indices, and the saved arrays start at the first cell of `owned`.
function _pencil_checkpoint_copy_intersection!(targets, fields, overlap, owned)
    saved = map((cells, box) -> cells .- (first(box) - 1), overlap, owned)
    foreach(targets, fields) do target, field
        copyto!(target, CartesianIndices(overlap), field, CartesianIndices(saved))
    end
    return nothing
end

function _pencil_checkpoint_append_owned!(
    destination,
    ps::HybridPlasmaPIC.ParticleSet{3,T},
    g,
    owned,
) where {T}
    indices = findall(
        p -> _pencil_contains(owned, _pencil_particle_anchor(ps, g, p)),
        eachindex(ps.weight),
    )
    isempty(indices) && return nothing
    # The decoded rank owns these vectors until this append has finished.
    # Borrow selected rows while append_particles! copies them to private storage.
    selected(a) = view(a, indices)
    particles = HybridPlasmaPIC.ParticleSet{3,T}(
        map(selected, ps.x),
        map(selected, ps.v),
        selected(ps.weight),
        selected(ps.id),
        selected(ps.tag),
        ps.q,
        ps.m,
    )
    HybridPlasmaPIC.append_particles!(destination, particles)
    return nothing
end
