# Peer intersections use global logical indices. Each rank derives identical
# send and receive counts for a pair from the two agreed rank tables.
function _pencil_repartition_schedule(owned, peers)
    boxes = map(peers) do peer
        ntuple(Val(3)) do d
            lo = max(first(owned[d]), first(peer[d]))
            hi = min(last(owned[d]), last(peer[d]))
            lo:hi
        end
    end
    counts = Vector{Cint}(undef, length(boxes))
    offsets = similar(counts)
    total = 0
    for i in eachindex(boxes)
        cells = prod(d -> BigInt(length(d)), boxes[i])
        counts[i] = HybridPlasmaPIC._check_mpi_count(cells, "pencil field transfer count")
        offsets[i] = iszero(counts[i]) ? Cint(0) :
                     HybridPlasmaPIC._check_mpi_count(total, "pencil field transfer displacement")
        total = Base.checked_add(total, Int(counts[i]))
    end
    total == prod(d -> BigInt(length(d)), owned) ||
        throw(ArgumentError("pencil field intersections do not cover the owned cells"))
    return (; boxes, counts, offsets, total)
end

function _pencil_repartition_cells(f, schedule)
    for (box, offset) in zip(schedule.boxes, schedule.offsets)
        # CartesianIndices advances the first logical axis first. Pack and
        # unpack agree even when the pencils use different memory orders.
        start = Int(offset)
        for (i, I) in enumerate(CartesianIndices(box))
            f(start + i, I)
        end
    end
    return nothing
end

function _pencil_maxwell_transfer_arrays(model, owned)
    fields, candidate = model.fields, model._candidate
    for components in (fields.E, fields.B, candidate.E, candidate.B)
        components isa Tuple && length(components) == 3 ||
            throw(ArgumentError("distributed Maxwell needs three components per field group"))
    end
    _distributed_maxwell_storage(model)
    arrays = (fields.E..., fields.B..., candidate.E..., candidate.B..., model._curl...)
    order = PencilArrays.permutation(model.g.physical) * (1, 2, 3)
    shape = ntuple(d -> length(owned[order[d]]), Val(3))
    all(a -> size(parent(a)) == shape, arrays) ||
        throw(DimensionMismatch("distributed Maxwell storage does not match its pencil box"))
    return map(parent, arrays)
end

function _pencil_repartition_alias(a, b)
    HybridPlasmaPIC._particle_arrays_mightalias(a, b) && return true
    a isa Array && b isa Array && !isempty(a) && !isempty(b) || return false
    # Separately wrapped ordinary arrays can overlap at distinct starting
    # addresses. Compare byte spans without forming an overflowing endpoint.
    GC.@preserve a b begin
        first_a, first_b = UInt(pointer(a)), UInt(pointer(b))
        return first_a <= first_b ? first_b - first_a < UInt(sizeof(a)) :
               first_a - first_b < UInt(sizeof(b))
    end
end

function _pencil_maxwell_transfer_grid_arrays(g)
    pencil_arrays = (g.physical, g.spectral, g.spectral_work..., g.staging, g.staging_work...)
    return (map(parent, pencil_arrays)..., g.kfull..., g.kvec..., g.ik..., g.midx...)
end

function _pencil_maxwell_transfer_storage(destination, source, target_box, source_box)
    inputs = _pencil_maxwell_transfer_arrays(source, source_box)
    outputs = _pencil_maxwell_transfer_arrays(destination, target_box)
    model_arrays = (inputs..., outputs...)
    source_grid = _pencil_maxwell_transfer_grid_arrays(source.g)
    target_grid = _pencil_maxwell_transfer_grid_arrays(destination.g)
    for (i, array) in enumerate(model_arrays)
        for j = 1:(i-1)
            _pencil_repartition_alias(array, model_arrays[j]) && throw(
                ArgumentError("Maxwell repartition requires independent field storage"),
            )
        end
        for grid_arrays in (source_grid, target_grid), workspace in grid_arrays
            _pencil_repartition_alias(array, workspace) && throw(
                ArgumentError("Maxwell repartition fields must be detached from Fourier storage"),
            )
        end
    end
    destination.time !== source.time && destination.step !== source.step ||
        throw(ArgumentError("source and destination Maxwell clocks must be independent"))
    _distributed_maxwell_finite_fields(source.fields)
    return nothing
end

"""
    repartition_maxwell!(destination, source)

Collectively copy synchronized live distributed vacuum Maxwell state to an
existing destination with the same global grid, precision and wave speed.
The two communicators must be identical or congruent, so their process ranks
have the same order. Their physical pencil layouts may differ. The source
fields and clock are preserved, and the destination retains its grid, field
storage and clock identities.

The transfer stages each peer's intersection into private destination fields
using typed MPI messages and one reused pair of local buffers. A recoverable
failure on any rank leaves the published destination unchanged. Each rank
must call the operation in the same order with exclusive use of both models
and their grids.
"""
function HybridPlasmaPIC.repartition_maxwell!(
    destination::DistributedMaxwellVacuum,
    source::DistributedMaxwellVacuum{T},
) where {T}
    comm = source.g.fft.comm
    context = "Distributed Maxwell repartition"
    n, L, dx, speed, time, step, _ = _distributed_maxwell_state_agreement(source, context)
    source_boxes, target_boxes = _agree_configuration(comm, context) do
        MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) ||
            throw(ArgumentError("Maxwell repartition requires identical or congruent communicators"))
        geometry = (destination.g.n, destination.g.L, destination.g.dx, destination.c)
        typeof(destination.c) === T && isequal(geometry, (n, L, dx, speed)) ||
            throw(ArgumentError("Maxwell repartition requires matching grid, precision and speed"))
        origin = _pencil_particle_layout(source.g)
        target = _pencil_particle_layout(destination.g)
        return origin.by_rank, target.by_rank
    end
    rank = Int(MPI.Comm_rank(comm)) + 1
    storage = HybridPlasmaPIC._mpi_collective_stage(comm, context, "transfer preflight") do
        source_box, target_box = source_boxes[rank], target_boxes[rank]
        _pencil_maxwell_transfer_storage(destination, source, target_box, source_box)
        incoming = map(PencilArrays.global_view, (source.fields.E..., source.fields.B...))
        staged = map(
            PencilArrays.global_view,
            (destination._candidate.E..., destination._candidate.B...),
        )
        send = _pencil_repartition_schedule(source_box, target_boxes)
        receive = _pencil_repartition_schedule(target_box, source_boxes)
        sent = Vector{T}(undef, send.total)
        received = Vector{T}(undef, receive.total)
        outbound = MPI.VBuffer(sent, send.counts, send.offsets)
        inbound = MPI.VBuffer(received, receive.counts, receive.offsets)
        (; incoming, staged, send, receive, sent, received, outbound, inbound)
    end
    function unpack!(component)
        target = storage.staged[component]
        _pencil_repartition_cells(storage.receive) do index, I
            target[I] = storage.received[index]
        end
    end
    for component in eachindex(storage.incoming)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "component preparation") do
            # Finish the previous receive before reusing its buffer.
            component == 1 || unpack!(component - 1)
            input = storage.incoming[component]
            _pencil_repartition_cells(storage.send) do index, I
                storage.sent[index] = input[I]
            end
        end
        MPI.Alltoallv!(storage.outbound, storage.inbound, comm)
    end
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "completed candidate") do
        unpack!(length(storage.staged))
        _distributed_maxwell_finite_fields(destination._candidate)
    end
    for c = 1:3
        copyto!(parent(destination.fields.E[c]), parent(destination._candidate.E[c]))
        copyto!(parent(destination.fields.B[c]), parent(destination._candidate.B[c]))
    end
    destination.time[] = time
    destination.step[] = step
    return destination
end
