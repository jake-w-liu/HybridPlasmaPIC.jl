# File, checksum, generation and publication mechanics shared by the pencil
# models. Schemas, phases, configurations and restores stay with each model.

function _pencil_checkpoint_generation_name(name, prefix, label)
    name = HybridPlasmaPIC._validate_mpi_checkpoint_filename(name)
    startswith(name, prefix) && length(name) > length(prefix) ||
        throw(ArgumentError("invalid $label checkpoint generation"))
    return name
end

function _pencil_checkpoint_generation_path(dir, name, prefix, label)
    location = joinpath(dir, _pencil_checkpoint_generation_name(name, prefix, label))
    !islink(location) && isdir(location) ||
        throw(ArgumentError("$label checkpoint generation must be an ordinary directory"))
    return location
end

function _pencil_checkpoint_digest(value, label)
    value isa String &&
        ncodeunits(value) == 64 &&
        all(c -> '0' <= c <= '9' || 'a' <= c <= 'f', value) ||
        throw(ArgumentError("$label checksum must be a lowercase SHA-256 digest"))
    return value
end

function _pencil_checkpoint_file_digest(path, label)
    !islink(path) && isfile(path) ||
        throw(ArgumentError("$label rank file must be an ordinary file"))
    return open(path, "r") do io
        bytes2hex(HybridPlasmaPIC.SHA.sha256(io))
    end
end

function _pencil_checkpoint_broadcast_generation(name, comm, rank, prefix, label)
    context = "$label checkpoint"
    encoded = HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation encoding") do
        bytes = HybridPlasmaPIC._serialize_mpi_payload(name)
        HybridPlasmaPIC._check_mpi_count(length(bytes), "$label generation name")
        bytes
    end
    count = MPI.Bcast(Cint(length(encoded)), 0, comm)
    bytes = HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation receive allocation") do
        rank == 0 ? encoded : Vector{UInt8}(undef, count)
    end
    MPI.Bcast!(bytes, 0, comm)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation decoding") do
        decoded = HybridPlasmaPIC._deserialize_mpi_payload(String, bytes)
        _pencil_checkpoint_generation_name(decoded, prefix, label)
    end
end

function _pencil_checkpoint_remove_generation(dir, generation, nranks, prefix, label)
    location = _pencil_checkpoint_generation_path(dir, generation, prefix, label)
    files = ntuple(r -> HybridPlasmaPIC._mpi_checkpoint_rank_filename(r), nranks)
    for name in files
        path = joinpath(location, name)
        islink(path) && throw(ArgumentError("refusing to clean a linked $label rank file"))
        !ispath(path) ||
            isfile(path) ||
            throw(ArgumentError("refusing to clean a non-file $label rank entry"))
    end
    for name in files
        rm(joinpath(location, name); force = true)
    end
    # Nonrecursive removal preserves unknown entries and reports their presence.
    rm(location)
    return nothing
end

_pencil_checkpoint_terminal(err) =
    err isa Union{InterruptException,OutOfMemoryError,StackOverflowError,MPI.MPIError}

function _pencil_checkpoint_envelope(manifest, policy)
    payload = HybridPlasmaPIC._serialize_mpi_payload(manifest)
    HybridPlasmaPIC._check_mpi_count(length(payload), "$(policy.label) manifest payload")
    return (
        schema = 1,
        model = policy.tag,
        payload = payload,
        sha256 = bytes2hex(HybridPlasmaPIC.SHA.sha256(payload)),
    )
end

# Every rank hashes its own file, so no rank reads the whole checkpoint.
function _pencil_checkpoint_rank_digests(directory, generation, policy, comm, phase)
    (; prefix, label) = policy
    own = HybridPlasmaPIC._mpi_collective_stage(comm, "$label checkpoint", phase) do
        location = _pencil_checkpoint_generation_path(directory, generation, prefix, label)
        file = HybridPlasmaPIC._mpi_checkpoint_rank_filename(Int(MPI.Comm_rank(comm)) + 1)
        NTuple{32,UInt8}(hex2bytes(_pencil_checkpoint_file_digest(joinpath(location, file), label)))
    end
    return Tuple(map(bytes2hex, MPI.Allgather(own, comm)))
end

# Publish one generation of a validated model. `read_manifest(path)` checks the
# manifest being replaced, `rank_record(generation)` returns this rank's file
# and `manifest_record(generation, files, digests)` returns the manifest. The
# records may alias the live state: every file closes before this call returns.
function _pencil_checkpoint_publish(
    read_manifest::F,
    rank_record::S,
    manifest_record::M,
    raw_dir,
    policy,
    comm,
) where {F,S,M}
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
        rank == 0 && ispath(manifest_path) ? read_manifest(manifest_path) : nothing
    end
    superseded = MPI.Bcast(Cint(previous !== nothing), 0, comm) == 1
    old_digests = if superseded
        old_name = previous === nothing ? "" : previous.generation
        old = _pencil_checkpoint_broadcast_generation(old_name, comm, rank, prefix, label)
        _pencil_checkpoint_rank_digests(directory, old, policy, comm, "superseded rank files")
    else
        ()
    end
    owned_generation =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation setup") do
            rank == 0 || return ""
            previous === nothing ||
                old_digests == previous.rank_sha256 ||
                throw(ArgumentError("superseded $label checkpoint rank checksum mismatch"))
            basename(mktempdir(directory; prefix, cleanup = false))
        end
    published = Ref(false)
    try
        generation =
            _pencil_checkpoint_broadcast_generation(owned_generation, comm, rank, prefix, label)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank write") do
            location = _pencil_checkpoint_generation_path(directory, generation, prefix, label)
            path = joinpath(location, HybridPlasmaPIC._mpi_checkpoint_rank_filename(rank + 1))
            !ispath(path) && !islink(path) ||
                throw(ArgumentError("new $label rank file already exists"))
            HybridPlasmaPIC._atomic_serialize(path, rank_record(generation))
        end
        digests =
            _pencil_checkpoint_rank_digests(directory, generation, policy, comm, "rank files")
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "manifest publication") do
            rank == 0 || return nothing
            files = ntuple(HybridPlasmaPIC._mpi_checkpoint_rank_filename, nranks)
            manifest = manifest_record(generation, files, digests)
            HybridPlasmaPIC._atomic_serialize(
                manifest_path,
                _pencil_checkpoint_envelope(manifest, policy),
            )
            published[] = true
            return nothing
        end
    catch original
        _pencil_checkpoint_terminal(original) && rethrow()
        failure = CapturedException(original, catch_backtrace())
        try
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "failed generation cleanup") do
                rank == 0 &&
                    !published[] &&
                    _pencil_checkpoint_remove_generation(
                        directory,
                        owned_generation,
                        nranks,
                        prefix,
                        label,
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
            previous === nothing || _pencil_checkpoint_remove_generation(
                directory,
                previous.generation,
                nranks,
                prefix,
                label,
            )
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
    !islink(path) && isfile(path) ||
        throw(ArgumentError("$label rank file must be an ordinary file"))
    return open(path, "r") do io
        bytes2hex(HybridPlasmaPIC.SHA.sha256(io)) == digest ||
            throw(ArgumentError("$label rank checksum mismatch"))
        seekstart(io)
        HybridPlasmaPIC.Serialization.deserialize(io)
    end
end

function _pencil_checkpoint_validate_cover(owned, n, label)
    partitions = ntuple(d -> sort!(unique([r[d] for r in owned]); by = first), length(n))
    starts = map(axis -> map(first, axis), partitions)
    _pencil_partition_cover(partitions, starts, n)
    prod(axis -> BigInt(length(axis)), partitions) == length(owned) && allunique(owned) ||
        throw(ArgumentError("$label saved ranks do not form a unique Cartesian cover"))
    return owned
end

function _pencil_checkpoint_source_ranges(owned, n, nranks, label)
    D = length(n)
    owned isa Tuple && length(owned) == nranks && all(r -> r isa NTuple{D,UnitRange{Int}}, owned) ||
        throw(ArgumentError("$label saved rank ranges have the wrong shape or type"))
    all(r -> r[1] == 1:n[1], owned) ||
        throw(ArgumentError("$label saved input pencils must own the complete x axis"))
    return _pencil_checkpoint_validate_cover(owned, n, label)
end

function _pencil_checkpoint_saved_layout(state, owned, label)
    state isa NamedTuple && hasproperty(state, :permutation) ||
        throw(ArgumentError("$label saved rank needs a memory permutation"))
    order = state.permutation
    order isa NTuple{3,Int} && allunique(order) && all(d -> 1 <= d <= 3, order) ||
        throw(ArgumentError("$label saved memory permutation is invalid"))
    return (
        logical_ranges = map(r -> (first(r), last(r)), owned),
        permutation = order,
        parent_size = ntuple(d -> length(owned[order[d]]), 3),
    )
end

# Each target uses logical global indices. A saved parent uses local indices in
# memory order, whose axes can differ from both logical and destination order.
function _pencil_checkpoint_copy_intersection!(targets, fields, overlap, owned, order)
    D = length(overlap)
    for I in CartesianIndices(overlap)
        J = ntuple(d -> I[order[d]] - first(owned[order[d]]) + 1, D)
        for c in eachindex(targets)
            targets[c][I] = fields[c][J...]
        end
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
