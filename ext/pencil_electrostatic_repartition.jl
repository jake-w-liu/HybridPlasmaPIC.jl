"""
    repartition_espic!(destination, source)

Collectively copy initialized native periodic CIC, TSC or PCS electrostatic PIC
onto a compatible destination pencil layout. The two communicators must be
identical or congruent. Precision, geometry, particle shape, species factors
and the physical and grid charge policies must match.

Particle records are detached and routed by their existing lower-cell
ownership rule. Positions, velocities, weights, IDs and tags are
copied without correction. Transfer the stored electric field and verify
the transferred density against exact deposition of the routed particles.
The destination keeps its field, owner and clock objects. Publication
occurs after collective validation, with the source phase and clock.
"""
function HybridPlasmaPIC.repartition_espic!(
    destination::DistributedElectrostaticPIC,
    source::DistributedElectrostaticPIC,
)
    context = "Distributed electrostatic repartition"
    saved = _pencil_es_prepare_live_repartition(destination, source, context)
    return _pencil_es_restore_prepared!(destination, saved)
end

function _pencil_es_prepare_live_repartition(destination, source, context)
    comm = source.g.fft.comm
    (configuration, _), phase = _pencil_es_agreement(source, source.owners, context)
    _agree_configuration(comm, context) do
        MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) || throw(
            ArgumentError(
                "electrostatic repartition requires identical or congruent communicators",
            ),
        )
        target = _pencil_es_bound_config(destination)
        isequal(target, merge(configuration, (owned_ranges = target.owned_ranges,))) || throw(
            ArgumentError("electrostatic repartition requires matching physical configuration"),
        )
        _pencil_owned_particles(source.owners, source.g, source._layout)
        _pencil_repartition_independent(destination, source)
        (target.owned_ranges,)
    end
    prepared = _pencil_migrate(source.owners, destination.g, destination._layout, context)
    _pencil_pic_charges(destination, prepared, context)
    _pencil_deposit_moments!(
        destination._candidate_rho,
        prepared,
        destination.g,
        destination._layout,
        destination.background_charge,
        0,
        context;
        shape = destination.shape,
    )
    _pencil_repartition_pic_fields!(
        (destination._candidate_E..., destination._candidate_rho),
        (source.E..., source.rho),
        destination,
        source,
        context,
    )
    return (particles = prepared, clock = NamedTuple{_PENCIL_ES_CHECKPOINT_PHASE}(phase))
end
