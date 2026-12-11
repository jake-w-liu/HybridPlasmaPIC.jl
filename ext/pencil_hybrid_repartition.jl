function _pencil_hybrid_check_transfer_fields(model)
    closure = model.physics.closure
    gyrotropic = closure isa HybridPlasmaPIC.EvolvingCGLElectrons
    isothermal = closure isa HybridPlasmaPIC.IsothermalElectrons
    (model._pressure isa _PencilCGLPressure) == gyrotropic &&
        (model._pressure === nothing) == isothermal ||
        throw(ArgumentError("hybrid repartition pressure storage differs from its closure"))
    required = (:B, :E, :n, :ui, :pe, :J, :gradp, :ninv)
    vectors = (:B, :E, :ui, :J, :gradp)
    if _pencil_hybrid_has_force(model.fields)
        required = (required..., :E_force)
        vectors = (vectors..., :E_force)
    end
    if gyrotropic
        required = (required..., :cgl_dp, :pforce)
        vectors = (vectors..., :pforce)
    end
    for fields in (model.fields, model._candidate)
        _pencil_hybrid_checkpoint_keys(fields, required)
        for role in vectors
            group = getproperty(fields, role)
            group isa Tuple && length(group) == 3 ||
                throw(ArgumentError("hybrid repartition requires three components for $role"))
        end
    end
    antenna = model._antenna
    antenna === nothing && return nothing
    configured = get(antenna.configuration, :reservoir, nothing) !== nothing
    reservoir = antenna.reservoir
    valid = configured ? reservoir isa _PencilAntennaReservoirFields : reservoir === nothing
    valid ||
        throw(ArgumentError("hybrid repartition antenna operands differ from its configuration"))
    return nothing
end

function _pencil_hybrid_transfer_arrays(model)
    _pencil_hybrid_check_transfer_fields(model)
    owned = model._layout.by_rank[model._layout.rank]
    parent_fields = _pencil_repartition_field_backings(_pencil_hybrid_arrays(model), model.g, owned)
    arrays = AbstractArray[
        parent_fields...,
        model._species_scalars,
        model._population_counts,
        model._midpoints,
        model._vpred,
        _pencil_hybrid_particle_work(model)...,
    ]
    return _pencil_repartition_particle_arrays!(arrays, model)
end

function _pencil_hybrid_transfer_references(model)
    return (
        _pencil_repartition_grid_arrays(model.g)...,
        _pencil_repartition_layout_arrays(model._layout)...,
        map(parent, _pencil_pressure_metadata(model._pressure))...,
        _pencil_antenna_metadata(model._antenna)...,
    )
end

function _pencil_hybrid_transfer_refs(model)
    refs = (_pencil_repartition_pic_refs(model)..., model._floor_count)
    model._pressure === nothing || (refs = (refs..., model._pressure.history))
    model._antenna === nothing || (refs = (refs..., model._antenna.history))
    return refs
end

function _pencil_hybrid_transfer_storage(destination, source)
    arrays = _pencil_hybrid_transfer_arrays(source)
    append!(arrays, _pencil_hybrid_transfer_arrays(destination))
    _pencil_hybrid_checkpoint_keys(
        _pencil_hybrid_checkpoint_live_fields(destination),
        keys(_pencil_hybrid_checkpoint_live_fields(source)),
    )
    references = (
        _pencil_hybrid_transfer_references(source)...,
        _pencil_hybrid_transfer_references(destination)...,
    )
    _pencil_repartition_check_aliases(arrays, references)
    inputs = _pencil_hybrid_transfer_refs(source)
    outputs = _pencil_hybrid_transfer_refs(destination)
    for input in inputs, output in outputs
        input !== output || throw(
            ArgumentError("hybrid phase and history references must be independent"),
        )
    end
    return nothing
end

function _pencil_hybrid_prepare_live_restore(
    model,
    prepared,
    fields,
    operands,
    phase,
    thermal,
    antenna,
)
    _pencil_hybrid_species(model, prepared; counts = false)
    _pencil_owned_particles(prepared, model.g, model._layout)
    _pencil_hybrid_phase_values(phase...)
    _pencil_hybrid_finite_fields(model._candidate, model)
    model._antenna === nothing ||
        _pencil_antenna_check_curl(model._antenna, map(parent, model._lapJ))
    state = NamedTuple{_PENCIL_HYBRID_CHECKPOINT_PHASE}(phase)
    if model._pressure !== nothing
        state = merge(state, (electron_thermal = deepcopy(thermal),))
    end
    if model._antenna !== nothing
        state = merge(state, (antenna_source = deepcopy(antenna),))
    end
    _pencil_hybrid_checkpoint_keys(state, _pencil_hybrid_checkpoint_phase(model))
    return _pencil_hybrid_prepared_restore(
        model,
        state,
        prepared,
        map(parent, fields),
        _pencil_hybrid_stored_pressure(model, model._candidate),
        operands,
    )
end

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
    accepted = _pencil_hybrid_agreement(source, source.owners, context)
    phase, thermal = accepted[3], accepted[4]
    antenna = source._antenna === nothing ? nothing : accepted[5]
    _agree_configuration(comm, context) do
        MPI.Comm_compare(comm, destination.g.fft.comm) in (MPI.IDENT, MPI.CONGRUENT) ||
            throw(ArgumentError("hybrid repartition requires identical or congruent communicators"))
        _pencil_hybrid_storage(destination)
        _pencil_hybrid_species(
            destination,
            destination.owners;
            bound = true,
            values = false,
            factors = false,
            counts = false,
        )
        origin = _pencil_hybrid_checkpoint_config(source, nranks)
        target = _pencil_hybrid_checkpoint_config(destination, nranks)
        isequal(target, merge(origin, (owned_ranges = target.owned_ranges,))) || throw(
            ArgumentError("hybrid repartition requires matching physical and source policies"),
        )
        _pencil_owned_particles(source.owners, source.g, source._layout)
        _pencil_hybrid_transfer_storage(destination, source)
        (target,)
    end
    prepared = _pencil_migrate(source.owners, destination.g, destination._layout, context)
    _pencil_repartition_particle_counts(source, prepared, context)
    fields, operands = _pencil_hybrid_restore_staging(destination)
    stored = _pencil_hybrid_checkpoint_arrays(_pencil_hybrid_checkpoint_live_fields(source))
    finish() = _pencil_hybrid_prepare_live_restore(
        destination,
        prepared,
        fields,
        operands,
        phase,
        thermal,
        antenna,
    )
    return _pencil_repartition_field_transfer!(
        fields,
        stored,
        source._layout.by_rank,
        destination._layout.by_rank,
        comm,
        context;
        finish,
    ) do target, I, value, _component
        target[I] = value
    end
end
