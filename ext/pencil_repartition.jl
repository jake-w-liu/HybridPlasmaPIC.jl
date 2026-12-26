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
        offsets[i] =
            iszero(counts[i]) ? Cint(0) :
            HybridPlasmaPIC._check_mpi_count(total, "pencil field transfer displacement")
        total = Base.checked_add(total, Int(counts[i]))
    end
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

# Publication replaces the particles of the destination, so the source must not share them.
function _pencil_repartition_independent(destination, source)
    _pencil_restore_owners(destination)
    for a in destination.owners, b in source.owners
        HybridPlasmaPIC._particle_sets_mightalias(a, b) && throw(
            ArgumentError(
                "pencil repartition requires independent source and destination particles",
            ),
        )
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
    context,
)
    rank = Int(MPI.Comm_rank(comm)) + 1
    storage = HybridPlasmaPIC._mpi_collective_stage(comm, context, "field transfer preparation") do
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
    end
end

# In both PIC maps the last component is the density at the current
# particle positions. Its target already holds the exact deposition witness.
function _pencil_repartition_pic_fields!(targets, sources, destination, source, context)
    density_component = length(sources)
    return _pencil_repartition_field_transfer!(
        targets,
        sources,
        source._layout.by_rank,
        destination._layout.by_rank,
        source.g.fft.comm,
        context,
    ) do target, I, value, component
        if component == density_component
            isequal(target[I], value) || throw(
                ArgumentError(
                    "stored pencil density differs from current particle deposition at $I",
                ),
            )
        else
            target[I] = value
        end
    end
end
