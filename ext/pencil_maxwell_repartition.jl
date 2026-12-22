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
        # Two models never share an array, so they are independent unless they are the same.
        destination === source &&
            throw(ArgumentError("Maxwell repartition requires two different models"))
        origin = _pencil_particle_layout(source.g)
        target = _pencil_particle_layout(destination.g)
        return origin.by_rank, target.by_rank
    end
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "transfer preflight") do
        _distributed_maxwell_finite_fields(source.fields)
    end
    _pencil_repartition_field_transfer!(
        (destination._candidate.E..., destination._candidate.B...),
        (source.fields.E..., source.fields.B...),
        source_boxes,
        target_boxes,
        comm,
        context,
    ) do target, I, value, _component
        target[I] = value
    end
    return _distributed_maxwell_publish!(destination, time, step)
end
