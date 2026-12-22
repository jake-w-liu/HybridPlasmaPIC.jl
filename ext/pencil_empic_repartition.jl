"""
    repartition_empic!(destination, source)

Collectively move a copy of the initialized periodic native EMPIC state to
a compatible physical pencil layout on identical or congruent MPI
communicators. Precision, geometry, speed, mover, shape, fixed population
flags, common substep count, species factors and charge policies must match.

All particle records, both density endpoints and all E/B/J components
retain their stored values. Fixed particles can change owners without
physical motion. The density at the current particle positions is checked
against canonical deposition. The destination keeps its owner and field
objects and receives the source's staggered phase and clock after
collective validation.
"""
function HybridPlasmaPIC.repartition_empic!(destination::DistributedEMPIC, source::DistributedEMPIC)
    context = "Distributed electromagnetic repartition"
    saved = _pencil_empic_prepare_live_repartition(destination, source, context)
    return _pencil_empic_restore_prepared!(destination, saved)
end

function _pencil_empic_prepare_live_repartition(destination, source, context)
    comm = source.g.fft.comm
    configuration, _, phase = _pencil_empic_agreement(source, source.owners, context)
    _agree_configuration(comm, context) do
        MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) || throw(
            ArgumentError(
                "electromagnetic repartition requires identical or congruent communicators",
            ),
        )
        target = _pencil_empic_bound_config(destination)
        isequal(target, merge(configuration, (owned_ranges = target.owned_ranges,))) || throw(
            ArgumentError("electromagnetic repartition requires matching physical configuration"),
        )
        _pencil_owned_particles(source.owners, source.g, source._layout)
        _pencil_repartition_independent(destination, source)
        (target.owned_ranges,)
    end
    prepared = _pencil_migrate(source.owners, destination.g, destination._layout, context)
    _pencil_pic_charges(destination, prepared, context)
    _pencil_deposit_moments!(
        destination._candidate.rho_np1,
        prepared,
        destination.g,
        destination._layout,
        destination.background_charge,
        0,
        context;
        shape = destination.shape,
    )
    _pencil_repartition_pic_fields!(
        _pencil_empic_field_arrays(destination._candidate),
        _pencil_empic_field_arrays(_pencil_empic_physical(source)),
        destination,
        source,
        context,
    )
    return (particles = prepared, clock = NamedTuple{_PENCIL_EMPIC_CHECKPOINT_PHASE}(phase))
end
