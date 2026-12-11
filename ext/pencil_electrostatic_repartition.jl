function _pencil_es_transfer_arrays(model)
    fields = (model.E..., model.rho, model._candidate_E..., model._candidate_rho)
    owned = model._layout.by_rank[model._layout.rank]
    parent_fields = _pencil_repartition_field_backings(fields, model.g, owned)
    arrays = AbstractArray[parent_fields..., model.owners, model._species_scalars, model._staged]
    for populations in (model.owners, model._staged), ps in populations
        append!(arrays, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    return arrays
end

_pencil_es_transfer_layout_arrays(layout) =
    (layout.by_rank, layout.partitions..., layout.starts..., layout.lookup)

_pencil_es_transfer_refs(model) =
    (model.initialized, model.primed, model.last_dt, model.time, model.step)

function _pencil_es_transfer_storage(destination, source)
    arrays = append!(_pencil_es_transfer_arrays(source), _pencil_es_transfer_arrays(destination))
    references = (
        _pencil_repartition_grid_arrays(source.g)...,
        _pencil_repartition_grid_arrays(destination.g)...,
        _pencil_es_transfer_layout_arrays(source._layout)...,
        _pencil_es_transfer_layout_arrays(destination._layout)...,
    )
    _pencil_repartition_check_aliases(arrays, references)
    for input in _pencil_es_transfer_refs(source), output in _pencil_es_transfer_refs(destination)
        input !== output ||
            throw(ArgumentError("source and destination electrostatic phase references must be independent"))
    end
    return nothing
end

function _pencil_es_transfer_counts(source, prepared, context)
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
            throw(ArgumentError("electrostatic repartition changed the species layout"))
        BigInt[
            length(prepared[s].weight) - length(initial[s].weight) for s in eachindex(initial)
        ]
    end
    all(iszero, change) ||
        throw(ArgumentError("electrostatic repartition changed the global species counts"))
    return nothing
end

"""
    repartition_espic!(destination, source)

Collectively copy initialized native periodic CIC or TSC electrostatic PIC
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
    comm = source.g.fft.comm
    context = "Distributed electrostatic repartition"
    (configuration, _), phase = _pencil_es_agreement(source, source.owners, context; allow_tsc = true)
    _agree_configuration(comm, context) do
        MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) || throw(
            ArgumentError("electrostatic repartition requires identical or congruent communicators"),
        )
        _pencil_es_storage(destination)
        _pencil_es_species(
            destination,
            destination.owners;
            bound = true,
            values = false,
            factors = false,
        )
        target = _pencil_es_bound_config(destination; allow_tsc = true)
        isequal(target, merge(configuration, (owned_ranges = target.owned_ranges,))) || throw(
            ArgumentError("electrostatic repartition requires matching physical configuration"),
        )
        _pencil_owned_particles(source.owners, source.g, source._layout)
        _pencil_es_transfer_storage(destination, source)
        (target.owned_ranges,)
    end
    prepared = _pencil_migrate(source.owners, destination.g, destination._layout, context)
    _pencil_es_transfer_counts(source, prepared, context)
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
    validate_fields() = _finite_vector_magnitude(destination._candidate_E)
    _pencil_repartition_field_transfer!(
        (destination._candidate_E..., destination._candidate_rho),
        (source.E..., source.rho),
        source._layout.by_rank,
        destination._layout.by_rank,
        comm,
        context;
        finish = validate_fields,
    ) do target, I, value, component
        if component > length(source.E)
            # Exact stencil sums and one rounding per node are independent of
            # the layout. Verify the stored density before using the candidate.
            isequal(target[I], value) ||
                throw(ArgumentError("stored electrostatic density differs from particle deposition at $I"))
        else
            target[I] = value
        end
    end
    initialized, primed, last_dt, time, step = phase
    fields = (E = map(parent, destination._candidate_E), rho = parent(destination._candidate_rho))
    state = (; fields, initialized, primed, last_dt, time, step)
    return _pencil_es_restore_prepared!(destination, (state = state, particles = prepared))
end
