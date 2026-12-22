"""
    repartition_hybrid!(destination, source)

Collectively copy a completed bare periodic distributed hybrid state onto a
compatible physical pencil layout. The communicators must be identical or
congruent. Grid, precision, shape, closure, transport, ion species factors
and antenna policies must match.

Transfers all carried fields, including endpoint predictor moments and
the force field used by the ions, together with particles and their actual
leapfrog phase. The thermal and antenna receipts are checked against the
transferred state by the normal restore validator. Finite antenna
reservoirs carry their original pre-source magnetic field and cached curl.
The destination retains its field, owner and clock identities and publishes
only after collective validation.
"""
function HybridPlasmaPIC.repartition_hybrid!(
    destination::DistributedHybrid,
    source::DistributedHybrid,
)
    context = "Distributed hybrid repartition"
    saved = _pencil_hybrid_prepare_live_repartition(destination, source, context)
    return _pencil_hybrid_restore_prepared!(destination, saved, nothing, context)
end

function _pencil_hybrid_prepare_live_repartition(destination, source, context)
    comm = source.g.fft.comm
    nranks = Int(MPI.Comm_size(comm))
    _pencil_hybrid_agreement(source, source.owners, context)
    _agree_configuration(comm, context) do
        MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) ||
            throw(ArgumentError("hybrid repartition requires identical or congruent communicators"))
        origin = _pencil_hybrid_checkpoint_config(source, nranks)
        target = _pencil_hybrid_checkpoint_config(destination, nranks)
        isequal(target, merge(origin, (owned_ranges = target.owned_ranges,))) || throw(
            ArgumentError("hybrid repartition requires matching physical and source policies"),
        )
        _pencil_owned_particles(source.owners, source.g, source._layout)
        _pencil_repartition_independent(destination, source)
        (target,)
    end
    particles = _pencil_migrate(source.owners, destination.g, destination._layout, context)
    _pencil_repartition_field_transfer!(
        _pencil_hybrid_restore_staging(destination),
        _pencil_hybrid_checkpoint_arrays(_pencil_hybrid_checkpoint_live_fields(source)),
        source._layout.by_rank,
        destination._layout.by_rank,
        comm,
        context,
    ) do target, I, value, _component
        target[I] = value
    end
    return (; particles, clock = _pencil_hybrid_saved_clock(source))
end
