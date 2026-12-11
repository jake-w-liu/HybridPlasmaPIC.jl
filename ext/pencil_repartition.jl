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

function _pencil_repartition_field_backings(fields, grid, owned)
    order = PencilArrays.permutation(grid.physical) * (1, 2, 3)
    shape = ntuple(d -> length(owned[order[d]]), Val(3))
    all(a -> size(parent(a)) == shape, fields) ||
        throw(DimensionMismatch("repartition field storage does not match its pencil box"))
    return map(parent, fields)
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

function _pencil_repartition_grid_arrays(g)
    pencil_arrays = (g.physical, g.spectral, g.spectral_work..., g.staging, g.staging_work...)
    return (map(parent, pencil_arrays)..., g.kfull..., g.kvec..., g.ik..., g.midx...)
end

function _pencil_repartition_check_aliases(arrays, references)
    for (i, array) in enumerate(arrays)
        for j = 1:(i-1)
            _pencil_repartition_alias(array, arrays[j]) &&
                throw(ArgumentError("pencil repartition model arrays must be independent"))
        end
        for reference in references
            _pencil_repartition_alias(array, reference) &&
                throw(ArgumentError("pencil repartition arrays must be detached from grid metadata and workspace"))
        end
    end
    return nothing
end

# Transport complete components through one reused buffer pair. The caller
# specifies how each received value is staged or compared to a local witness.
function _pencil_repartition_field_transfer!(
    receive_cell,
    targets,
    sources,
    source_boxes,
    target_boxes,
    comm,
    context;
    finish = () -> nothing,
)
    rank = Int(MPI.Comm_rank(comm)) + 1
    storage = HybridPlasmaPIC._mpi_collective_stage(comm, context, "field transfer preparation") do
        !isempty(sources) && length(sources) == length(targets) ||
            throw(ArgumentError("pencil repartition requires matching field component counts"))
        incoming = map(PencilArrays.global_view, sources)
        staged = map(PencilArrays.global_view, targets)
        send = _pencil_repartition_schedule(source_boxes[rank], target_boxes)
        receive = _pencil_repartition_schedule(target_boxes[rank], source_boxes)
        T = eltype(first(sources))
        sent = Vector{T}(undef, send.total)
        received = Vector{T}(undef, receive.total)
        outbound = MPI.VBuffer(sent, send.counts, send.offsets)
        inbound = MPI.VBuffer(received, receive.counts, receive.offsets)
        (; incoming, staged, send, receive, sent, received, outbound, inbound)
    end
    function unpack!(component)
        target = storage.staged[component]
        _pencil_repartition_cells(storage.receive) do index, I
            receive_cell(target, I, storage.received[index], component)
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
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "final component receipt") do
        unpack!(length(storage.staged))
        finish()
    end
end
