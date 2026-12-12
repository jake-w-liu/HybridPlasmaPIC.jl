function _pencil_maxwell_transfer_arrays(model, owned)
    fields, candidate = model.fields, model._candidate
    for components in (fields.E, fields.B, candidate.E, candidate.B)
        components isa Tuple && length(components) == 3 ||
            throw(ArgumentError("distributed Maxwell needs three components per field group"))
    end
    _distributed_maxwell_storage(model)
    arrays = (fields.E..., fields.B..., candidate.E..., candidate.B..., model._curl...)
    return _pencil_repartition_field_backings(arrays, model.g, owned)
end

function _pencil_maxwell_transfer_storage(destination, source, target_box, source_box)
    inputs = _pencil_maxwell_transfer_arrays(source, source_box)
    outputs = _pencil_maxwell_transfer_arrays(destination, target_box)
    references = (
        _pencil_repartition_grid_arrays(source.g)...,
        _pencil_repartition_grid_arrays(destination.g)...,
    )
    _pencil_repartition_check_aliases((inputs..., outputs...), references)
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
        MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) || throw(
            ArgumentError("Maxwell repartition requires identical or congruent communicators"),
        )
        geometry = (destination.g.n, destination.g.L, destination.g.dx, destination.c)
        typeof(destination.c) === T && isequal(geometry, (n, L, dx, speed)) || throw(
            ArgumentError("Maxwell repartition requires matching grid, precision and speed"),
        )
        origin = _pencil_particle_layout(source.g)
        target = _pencil_particle_layout(destination.g)
        return origin.by_rank, target.by_rank
    end
    rank = Int(MPI.Comm_rank(comm)) + 1
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "transfer preflight") do
        _pencil_maxwell_transfer_storage(
            destination,
            source,
            target_boxes[rank],
            source_boxes[rank],
        )
    end
    _pencil_repartition_field_transfer!(
        (destination._candidate.E..., destination._candidate.B...),
        (source.fields.E..., source.fields.B...),
        source_boxes,
        target_boxes,
        comm,
        context;
        finish = () -> _distributed_maxwell_finite_fields(destination._candidate),
    ) do target, I, value, _component
        target[I] = value
    end
    for c = 1:3
        copyto!(parent(destination.fields.E[c]), parent(destination._candidate.E[c]))
        copyto!(parent(destination.fields.B[c]), parent(destination._candidate.B[c]))
    end
    destination.time[] = time
    destination.step[] = step
    return destination
end
