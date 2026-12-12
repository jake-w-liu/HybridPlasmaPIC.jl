function _pencil_empic_transfer_arrays(model)
    fields = model._candidate
    for group in (fields.E, fields.B, fields.J)
        group isa Tuple && length(group) == 3 || throw(
            ArgumentError("electromagnetic repartition requires three components per vector field"),
        )
    end
    owned = model._layout.by_rank[model._layout.rank]
    parent_fields = _pencil_repartition_field_backings(_pencil_empic_arrays(model), model.g, owned)
    arrays = AbstractArray[
        parent_fields...,
        parent(model._source_spectral),
        model.mobile,
        model._species_scalars,
        model._population_counts,
        model._midpoints,
        _pencil_empic_midpoints(model)...,
    ]
    return _pencil_repartition_particle_arrays!(arrays, model)
end

function _pencil_empic_transfer_storage(destination, source)
    arrays =
        append!(_pencil_empic_transfer_arrays(source), _pencil_empic_transfer_arrays(destination))
    references = (
        _pencil_repartition_grid_arrays(source.g)...,
        _pencil_repartition_grid_arrays(destination.g)...,
        _pencil_repartition_layout_arrays(source._layout)...,
        _pencil_repartition_layout_arrays(destination._layout)...,
    )
    _pencil_repartition_check_aliases(arrays, references)
    return _pencil_repartition_check_pic_refs(destination, source)
end

function _pencil_empic_prepare_live_restore(
    destination::DistributedEMPIC{T},
    prepared,
    phase,
) where {T}
    _pencil_empic_species(destination, prepared; counts = false)
    _pencil_owned_particles(prepared, destination.g, destination._layout)
    _pencil_empic_phase_values(phase..., destination._cfl, destination.n_sub)
    candidate = destination._candidate
    _pencil_empic_finite_fields(candidate)
    fields = (
        E = map(parent, candidate.E),
        B = map(parent, candidate.B),
        J = map(parent, candidate.J),
        rho_n = parent(candidate.rho_n),
        rho_np1 = parent(candidate.rho_np1),
    )
    initialized, primed, last_dt, time, step = phase
    _pencil_empic_phase_fields(fields.J, fields.rho_n, fields.rho_np1, step)
    state = (; fields, initialized, primed, last_dt, time, step)
    return _pencil_empic_prepared_restore(state, prepared, T)
end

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
    configuration, _, phase = _pencil_empic_agreement(
        source,
        source.owners,
        context;
        allow_relativistic = true,
        allow_tsc = true,
    )
    _agree_configuration(comm, context) do
        MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) || throw(
            ArgumentError(
                "electromagnetic repartition requires identical or congruent communicators",
            ),
        )
        _pencil_empic_storage(destination)
        _pencil_empic_species(
            destination,
            destination.owners;
            bound = true,
            values = false,
            factors = false,
            counts = false,
        )
        target =
            _pencil_empic_bound_config(destination; allow_relativistic = true, allow_tsc = true)
        isequal(target, merge(configuration, (owned_ranges = target.owned_ranges,))) || throw(
            ArgumentError("electromagnetic repartition requires matching physical configuration"),
        )
        _pencil_owned_particles(source.owners, source.g, source._layout)
        _pencil_empic_transfer_storage(destination, source)
        (target.owned_ranges,)
    end
    prepared = _pencil_migrate(source.owners, destination.g, destination._layout, context)
    _pencil_repartition_particle_counts(source, prepared, context)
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
    return _pencil_repartition_pic_fields!(
        _pencil_empic_field_arrays(destination._candidate),
        _pencil_empic_field_arrays(_pencil_empic_physical(source)),
        destination,
        source,
        context;
        finish = () -> _pencil_empic_prepare_live_restore(destination, prepared, phase),
    )
end
