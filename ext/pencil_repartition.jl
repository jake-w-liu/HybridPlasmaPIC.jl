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

_pencil_repartition_grid_workspace(g) =
    map(parent, (g.physical, g.spectral, g.spectral_work..., g.staging, g.staging_work...))

_pencil_repartition_grid_arrays(g) =
    (_pencil_repartition_grid_workspace(g)..., g.kfull..., g.kvec..., g.ik..., g.midx...)

function _pencil_repartition_check_aliases(arrays, references)
    for (i, array) in enumerate(arrays)
        for j = 1:(i-1)
            _pencil_repartition_alias(array, arrays[j]) &&
                throw(ArgumentError("pencil repartition model arrays must be independent"))
        end
        for reference in references
            _pencil_repartition_alias(array, reference) && throw(
                ArgumentError(
                    "pencil repartition arrays must be detached from grid metadata and workspace",
                ),
            )
        end
    end
    return nothing
end

_pencil_repartition_layout_arrays(layout) =
    (layout.by_rank, layout.partitions..., layout.starts..., layout.lookup)

function _pencil_repartition_particle_arrays!(arrays, model)
    append!(arrays, (model.owners, model._staged))
    T = eltype(model.g.L)
    for populations in (model.owners, model._staged), ps in populations
        ps isa _PencilParticle{T} ||
            throw(ArgumentError("pencil repartition requires ordinary Vector-backed particles"))
        append!(arrays, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    return arrays
end

_pencil_repartition_pic_refs(model) =
    (model.initialized, model.primed, model.last_dt, model.time, model.step)

function _pencil_repartition_check_pic_refs(destination, source)
    outputs = _pencil_repartition_pic_refs(destination)
    for input in _pencil_repartition_pic_refs(source), output in outputs
        input !== output ||
            throw(ArgumentError("source and destination PIC phase references must be independent"))
    end
    return nothing
end

function _pencil_repartition_particle_counts(source, prepared, context)
    comm = source.g.fft.comm
    initial = source.owners
    change = _pencil_exact_sum(
        comm,
        context,
        "particle count preparation",
        "particle count accumulation",
        zeros(BigInt, length(initial)),
        +,
    ) do
        length(prepared) == length(initial) ||
            throw(ArgumentError("pencil repartition changed the species layout"))
        BigInt[length(prepared[s].weight) - length(initial[s].weight) for s in eachindex(initial)]
    end
    all(iszero, change) ||
        throw(ArgumentError("pencil repartition changed the global species counts"))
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

# In both PIC maps the last component is the density at the current
# particle positions. Its target already holds the exact deposition witness.
function _pencil_repartition_pic_fields!(targets, sources, destination, source, context; finish)
    density_component = length(sources)
    return _pencil_repartition_field_transfer!(
        targets,
        sources,
        source._layout.by_rank,
        destination._layout.by_rank,
        source.g.fft.comm,
        context;
        finish,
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
