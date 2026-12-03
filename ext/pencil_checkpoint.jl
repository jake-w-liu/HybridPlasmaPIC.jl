# Shared file/checksum/generation mechanics for the two actual pencil models.
# Model schemas, phase/configuration and save/load orchestration remain explicit.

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
