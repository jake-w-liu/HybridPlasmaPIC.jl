# Complete carried hybrid state; field and phase reconstruction is absent.
const _PENCIL_HYBRID_MANIFEST = "pencil_hybrid_manifest.ser"
const _PENCIL_HYBRID_GENERATION = "_pencil_hybrid_"
const _PENCIL_HYBRID_CHECKPOINT_PHASE = (:initialized, :primed, :last_dt, :time, :step)

function _pencil_hybrid_checkpoint_phase(model, collision = nothing)
    phase =
        model._pressure === nothing ? _PENCIL_HYBRID_CHECKPOINT_PHASE :
        (_PENCIL_HYBRID_CHECKPOINT_PHASE..., :electron_thermal)
    phase = model._antenna === nothing ? phase : (phase..., :antenna_source)
    return collision === nothing ? phase : (phase..., :collision_source)
end

function _pencil_hybrid_checkpoint_config(model::DistributedHybrid, nranks, collision = nothing)
    schema, family, policy = if model._pressure isa _PencilCGLPressure
        (7, :distributed_gyrotropic_hybrid, :canonical_boris_coupled_hall_gyrotropic_rk4_v1)
    elseif _pencil_hybrid_has_force(model.fields)
        (4, :distributed_transport_pressure_hybrid, :canonical_boris_split_force_hall_transport_rk4_v1)
    elseif model.physics.closure isa _PencilConductingElectrons
        (
            3,
            :distributed_conducting_pressure_hybrid,
            :canonical_boris_coupled_hall_conducting_pressure_rk4_v1,
        )
    elseif model._pressure !== nothing
        (2, :distributed_evolving_pressure_hybrid, :canonical_boris_coupled_hall_pressure_rk4_v1)
    else
        (1, :distributed_isothermal_hybrid, :canonical_boris_frozen_midpoint_rk4_endpoint_predictor_v1)
    end
    identity = (
        schema = schema,
        model = family,
        integrator_policy = policy,
        moment_policy = :exact_original_charge_weighted_cic_route_round_once_v1,
        derivative_policy = :represented_odd_nyquist_zero_v1,
        faraday_policy = :differentiated_ohm_source_risk_rejected_v1,
        layout_policy = :matching_physical_pencil_cic_anchor_v1,
        field_phase = :integer_b_x_predictor_moments_carried_e_half_v_v1,
        shape = _pencil_shape_tag(model.shape),
        mobility = :all_mobile,
        relativistic = false,
    )
    if model._antenna !== nothing
        identity = merge(
            identity,
            (
                schema = 5,
                model = :distributed_antenna_hybrid,
                integrator_policy = :after_subcycles_antenna_before_carried_ohm_v1,
                base_schema = schema,
                base_integrator_policy = policy,
                antenna_profile_policy = :represented_mode_cached_native_curl_v1,
            ),
        )
    end
    if model.shape isa HybridPlasmaPIC.TSC
        identity = merge(
            identity,
            (
                schema = 6,
                moment_policy = :exact_original_charge_weighted_tsc_route_round_once_v1,
                base_schema = schema,
            ),
        )
    end
    source = model._antenna
    if source !== nothing && source.reservoir !== nothing
        reservoir_configuration = if source.supply_power isa HybridPlasmaPIC._AntennaPowerSchedule
            (
                schema = 11,
                model = :distributed_scheduled_reservoir_antenna_hybrid,
                integrator_policy = :after_subcycles_scheduled_reservoir_midpoint_before_carried_ohm_v1,
                antenna_reservoir_policy = :global_original_midpoint_represented_work_scheduled_power_v1,
            )
        else
            powered = _pencil_antenna_powered(source.configuration)
            (
                schema = powered ? 9 : 8,
                model = powered ? :distributed_powered_reservoir_antenna_hybrid :
                        :distributed_finite_reservoir_antenna_hybrid,
                integrator_policy = powered ?
                                    :after_subcycles_powered_reservoir_midpoint_before_carried_ohm_v1 :
                                    :after_subcycles_reservoir_midpoint_before_carried_ohm_v1,
                antenna_reservoir_policy = powered ?
                                           :global_original_midpoint_represented_work_constant_power_v1 :
                                           :global_original_midpoint_represented_work_v1,
            )
        end
        identity = merge(identity, reservoir_configuration)
    end
    anisotropic = _pencil_anisotropic_policy(model._pressure)
    if model.physics.closure isa HybridPlasmaPIC.FieldAlignedFluxLimitedConductingElectrons
        identity = merge(identity, (schema = identity.schema + 88, base_schema = schema))
    elseif model.physics.closure isa HybridPlasmaPIC.FieldAlignedConductingElectrons
        identity = merge(identity, (schema = identity.schema + 33, base_schema = schema))
    elseif anisotropic !== nothing
        offset = _pencil_tensor_heat(anisotropic) ? 22 : 11
        identity = merge(identity, (schema = identity.schema + offset, base_schema = schema))
    end
    pcs = model.shape isa HybridPlasmaPIC.PCS
    if pcs
        # The four existing 11-schema blocks cover the native closure,
        # diagonal, tensor and field-aligned transport families.
        identity = merge(
            identity,
            (
                schema = identity.schema + 44,
                base_schema = schema,
                moment_policy = :exact_original_charge_weighted_pcs_route_round_once_v1,
            ),
        )
    end
    config = merge(identity, _pencil_hybrid_bound_config(model), (nranks = nranks,))
    collision === nothing && return config
    synchronized = _pencil_chy_synchronized(collision)
    collisional = merge(
        config,
        (
            schema = 10,
            model = :distributed_collisional_hybrid,
            integrator_policy = synchronized ?
                                :synchronized_coulomb_halves_around_native_hybrid_v1 :
                                :after_field_subcycles_coulomb_before_carried_ohm_v1,
            base_schema = schema,
            collision = _pencil_chy_config(collision),
        ),
    )
    # Ideal isothermal CIC or TSC records without an antenna keep the original
    # schema-10 identity. Every other composition also binds the native
    # identity that the collision keys replace.
    fixed = collision.step_policy === :fixed
    sha = collision.stream_policy === _PENCIL_GLOBAL_COLLISION_POLICY
    !pcs &&
        !synchronized &&
        fixed &&
        sha &&
        config.model === :distributed_isothermal_hybrid &&
        return collisional
    # 2/3 and 4/5 are the carried SHA and Philox pairs. The two-sided
    # schemas 6–9 additionally bind both stage keys and global exact work.
    collision_schema = (sha ? 2 : 4) + Int(!fixed) + (synchronized ? 4 : 0)
    return merge(
        collisional,
        (
            collision_schema = collision_schema,
            composed_model = config.model,
            composed_schema = config.schema,
            composed_integrator_policy = config.integrator_policy,
        ),
    )
end

function _pencil_hybrid_checkpoint_agreement(
    model::DistributedHybrid{T},
    dir,
    nranks,
    collision = nothing;
    repartition = false,
) where {T}
    return _agree_configuration(model.g.fft.comm, "Pencil hybrid checkpoint") do
        _pencil_hybrid_mode(T)
        dir isa AbstractString && !isempty(dir) ||
            throw(ArgumentError("checkpoint directory must be a nonempty string"))
        repartition isa Bool || throw(ArgumentError("checkpoint repartition must be Bool"))
        String(dir), _pencil_hybrid_checkpoint_config(model, nranks, collision), repartition
    end
end

function _pencil_hybrid_checkpoint_keys(record, required)
    HybridPlasmaPIC._validate_checkpoint_container(record, required)
    length(keys(record)) == length(required) ||
        throw(ArgumentError("Pencil hybrid checkpoint contains unsupported fields"))
    return nothing
end

function _pencil_hybrid_checkpoint_common(
    record,
    ::Type{T},
    expected::NamedTuple,
    antenna,
    collision = nothing,
) where {T}
    for name in keys(expected)
        value, reference = getproperty(record, name), getproperty(expected, name)
        typeof(value) === typeof(reference) && isequal(value, reference) ||
            throw(ArgumentError("Pencil hybrid checkpoint $name does not match the model"))
    end
    record.initialized === true &&
        record.primed isa Bool &&
        record.last_dt isa T &&
        record.time isa T &&
        record.step isa Int ||
        throw(ArgumentError("Pencil hybrid checkpoint requires typed initialized phase and clock"))
    _pencil_hybrid_phase_values(
        record.initialized,
        record.primed,
        record.last_dt,
        record.time,
        record.step,
    )
    base_schema = get(expected, :base_schema, expected.schema)
    if base_schema == 7
        _pencil_check_cgl_history(record.electron_thermal, record.step)
    elseif base_schema >= 2
        transport = base_schema == 4
        capped =
            hasproperty(expected, :conduction_policy) &&
            expected.conduction_policy === _PENCIL_CAPPED_HEAT_POLICY
        history_type =
            capped ? _PencilCappedHistory :
            transport ? _PencilTransportHistory :
            (base_schema == 3 ? _PencilConductingHistory : _PencilPressureHistory)
        _pencil_check_pressure_history(
            record.electron_thermal,
            record.step;
            history_type,
            active = if capped
                !iszero(expected.κ_parallel) || !iszero(expected.κ_perpendicular)
            elseif hasproperty(expected, :directional_gain)
                !iszero(expected.directional_gain)
            elseif hasproperty(expected, :κ_parallel)
                expected.κ_parallel == expected.κ_perpendicular && !iszero(expected.κ_parallel)
            else
                hasproperty(expected, :κ) && !iszero(expected.κ)
            end,
            resistive = transport && !iszero(expected.grid_resistivity),
        )
    end
    if antenna !== nothing
        _pencil_check_antenna_history(
            antenna,
            record.antenna_source,
            record.time,
            record.step,
            record.last_dt,
        )
    end
    if collision !== nothing
        _pencil_chy_validate_checkpoint_phase(collision, record)
    end
    return nothing
end

function _pencil_hybrid_checkpoint_layout(model::DistributedHybrid)
    field = model.fields.n
    ranges = PencilArrays.range_local(field, PencilArrays.LogicalOrder())
    return (
        logical_ranges = ntuple(d -> (Int(first(ranges[d])), Int(last(ranges[d]))), 3),
        permutation = PencilArrays.permutation(field) * (1, 2, 3),
        parent_size = size(parent(field)),
    )
end

_pencil_hybrid_generation_name(name) =
    _pencil_checkpoint_generation_name(name, _PENCIL_HYBRID_GENERATION, "Pencil hybrid")
_pencil_hybrid_generation_path(dir, name) =
    _pencil_checkpoint_generation_path(dir, name, _PENCIL_HYBRID_GENERATION, "Pencil hybrid")
_pencil_hybrid_digest(value) = _pencil_checkpoint_digest(value, "Pencil hybrid")
_pencil_hybrid_file_digest(path) = _pencil_checkpoint_file_digest(path, "Pencil hybrid")
_pencil_hybrid_broadcast_generation(name, comm, rank) = _pencil_checkpoint_broadcast_generation(
    name,
    comm,
    rank,
    _PENCIL_HYBRID_GENERATION,
    "Pencil hybrid",
)
_pencil_hybrid_remove_generation(dir, generation, nranks) = _pencil_checkpoint_remove_generation(
    dir,
    generation,
    nranks,
    _PENCIL_HYBRID_GENERATION,
    "Pencil hybrid",
)
_pencil_hybrid_rank_state(path, digest) =
    _pencil_checkpoint_rank_state(path, digest, "Pencil hybrid")

function _pencil_hybrid_manifest(
    path,
    model::DistributedHybrid{T},
    nranks,
    collision = nothing;
    repartition = false,
) where {T}
    envelope = HybridPlasmaPIC.Serialization.deserialize(path)
    _pencil_hybrid_checkpoint_keys(envelope, (:schema, :model, :payload, :sha256))
    envelope.schema === 1 && envelope.model === :pencil_hybrid_manifest ||
        throw(ArgumentError("unsupported Pencil hybrid manifest envelope"))
    envelope.payload isa Vector{UInt8} ||
        throw(ArgumentError("Pencil hybrid manifest payload must be serialized bytes"))
    digest = _pencil_hybrid_digest(envelope.sha256)
    bytes2hex(HybridPlasmaPIC.SHA.sha256(envelope.payload)) == digest ||
        throw(ArgumentError("Pencil hybrid manifest checksum mismatch"))
    record = HybridPlasmaPIC._deserialize_mpi_payload(NamedTuple, envelope.payload)
    configuration = _pencil_hybrid_checkpoint_config(model, nranks, collision)
    _pencil_hybrid_checkpoint_keys(
        record,
        (
            keys(configuration)...,
            _pencil_hybrid_checkpoint_phase(model, collision)...,
            :generation,
            :rank_files,
            :rank_sha256,
        ),
    )
    source_ranks = nranks
    if repartition
        source_ranks = record.nranks
        source_ranks isa Int && source_ranks > 0 ||
            throw(ArgumentError("Pencil hybrid saved rank count must be a positive Int"))
        owned = _pencil_checkpoint_source_ranges(
            record.owned_ranges,
            model.g.n,
            source_ranks,
            "Pencil hybrid",
        )
        configuration = merge(configuration, (owned_ranges = owned, nranks = source_ranks))
    end
    _pencil_hybrid_checkpoint_common(record, T, configuration, model._antenna, collision)
    record.generation isa String || throw(ArgumentError("checkpoint generation must be a String"))
    _pencil_hybrid_generation_name(record.generation)
    files = ntuple(r -> HybridPlasmaPIC._mpi_checkpoint_rank_filename(r), source_ranks)
    record.rank_files isa Tuple && isequal(record.rank_files, files) ||
        throw(ArgumentError("Pencil hybrid manifest requires canonical ordered rank filenames"))
    record.rank_sha256 isa Tuple && length(record.rank_sha256) == source_ranks ||
        throw(ArgumentError("Pencil hybrid manifest requires one digest per saved rank"))
    foreach(_pencil_hybrid_digest, record.rank_sha256)
    return record
end

function _pencil_hybrid_envelope(manifest)
    payload = HybridPlasmaPIC._serialize_mpi_payload(manifest)
    HybridPlasmaPIC._check_mpi_count(length(payload), "Pencil hybrid manifest payload")
    return (
        schema = 1,
        model = :pencil_hybrid_manifest,
        payload = payload,
        sha256 = bytes2hex(HybridPlasmaPIC.SHA.sha256(payload)),
    )
end

# Preserve the canonical named physical inventory, copying every owned parent.
_pencil_hybrid_checkpoint_fields(fields) =
    map(fields) do value
        value isa Tuple ? map(a -> copy(parent(a)), value) : copy(parent(value))
    end

function _pencil_hybrid_checkpoint_live_fields(model)
    source = model._antenna
    source === nothing && return model.fields
    fields = merge(model.fields, (antenna_curl = source.curl,))
    reservoir = source.reservoir
    return reservoir === nothing ? fields : merge(fields, (antenna_before = reservoir.before,))
end

function _pencil_hybrid_checkpoint_arrays(fields)
    base = _pencil_hybrid_field_arrays(fields)
    hasproperty(fields, :antenna_curl) || return base
    with_curl = (base..., fields.antenna_curl...)
    return hasproperty(fields, :antenna_before) ? (with_curl..., fields.antenna_before...) :
           with_curl
end

function _pencil_hybrid_saved_antenna_operands(source, fields)
    source === nothing && return nothing
    source.reservoir === nothing && return nothing
    return (curl = fields.antenna_curl, before = fields.antenna_before)
end

"""
    save_mpi_checkpoint(dir, model::DistributedHybrid) -> manifest_path

Collectively save the carried hybrid fields, complete ordered
local particles and actual initialized/primed/last_dt/time/step. Evolving
pressure adds an exact thermal history in schema 2. Conducting pressure
adds the conductivity, conduction policy and complete thermal ledger in
schema 3. Schema 4 also retains the separate carried force and Joule ledger.
Schema 5 adds the configured antenna mode, its actual rounded source curl and
the exact external-work phase while retaining the selected base closure.
Schema 6 records TSC deposition and interpolation along with the selected
closure and any prescribed antenna. Base schema 7 adds the magnetic floor, both
gyrotropic pressures, carried pressure force and gyrotropic work ledger.
Prescribed antenna and TSC configurations retain their existing outer schemas.
Opt-in finite-reservoir schema 8 also stores the original pre-source magnetic
field, exact midpoint receipt and the global energy guard's rounding decision.
Positive constant reservoir power uses schema 9 and binds the exact supply
to the retained source clock and midpoint replay. A piecewise-linear power
schedule uses schema 11.
Harmonic field-aligned conduction adds 88, binds the prepared-flux policy
and persists the exact conductive entropy receipt with the thermal history.
Directional conduction binds a normalized diagonal Fourier multiplier;
its schema adds 11 to the corresponding scalar pressure/source layout.
PCS adds 44 to the native CIC schema, including any conduction offset.
Matching cached physics/qm, layout, counts and finite density>=nfloor are required.
Predictor ui/E and stored half-time velocities persist verbatim.

Each rank file closes before a checksummed manifest atomically publishes its unique
generation. Earlier failures preserve the previous manifest; superseded cleanup
failure reports the new checkpoint usable. Shared filesystem, exclusive access,
trusted Serialization and recoverable-local/MPI/fatal-resource limits apply.
"""
function HybridPlasmaPIC.save_mpi_checkpoint(dir, model::DistributedHybrid)
    return _pencil_hybrid_save_checkpoint(dir, model, nothing)
end

function _pencil_hybrid_save_checkpoint(dir, model::DistributedHybrid, collision)
    comm = model.g.fft.comm
    rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    context = "Pencil hybrid checkpoint"
    raw_dir, common, _ = _pencil_hybrid_checkpoint_agreement(model, dir, nranks, collision)
    _pencil_hybrid_agreement(model, model.owners, context)
    _pencil_validate_saved_pressure(
        model,
        _pencil_hybrid_stored_pressure(model, model.fields),
        _pencil_hybrid_thermal(model._pressure),
        model.step[],
        context,
    )
    _pencil_validate_saved_antenna(
        model,
        map(parent, model.fields.B),
        _pencil_antenna_history(model._antenna),
        model.time[],
        model.step[],
        model.last_dt[],
        context,
        _pencil_antenna_owned_operands(model._antenna),
    )
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "save particle ownership") do
        _pencil_owned_particles(model.owners, model.g, model._layout)
    end
    state, phase = HybridPlasmaPIC._mpi_collective_stage(comm, context, "snapshot preparation") do
        phase = (
            initialized = model.initialized[],
            primed = model.primed[],
            last_dt = model.last_dt[],
            time = model.time[],
            step = model.step[],
        )
        if model._pressure !== nothing
            phase = merge(
                phase,
                (electron_thermal = deepcopy(_pencil_hybrid_thermal(model._pressure)),),
            )
        end
        if model._antenna !== nothing
            phase = merge(phase, (antenna_source = deepcopy(_pencil_antenna_history(model._antenna)),))
        end
        if collision !== nothing
            phase = merge(phase, (collision_source = _pencil_chy_checkpoint_phase(collision),))
            _pencil_chy_validate_checkpoint_phase(collision, phase)
        end
        state = merge(
            common,
            phase,
            (rank = rank,),
            _pencil_hybrid_checkpoint_layout(model),
            (
                fields = _pencil_hybrid_checkpoint_fields(
                    _pencil_hybrid_checkpoint_live_fields(model),
                ),
                species = deepcopy([
                    HybridPlasmaPIC._checkpoint_particle_state(ps) for ps in model.owners
                ]),
            ),
        )
        state, phase
    end
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "directory setup") do
        rank == 0 && mkpath(raw_dir)
    end
    directory = first(_agree_configuration(comm, context) do
        (realpath(raw_dir),)
    end)
    manifest_path = joinpath(directory, _PENCIL_HYBRID_MANIFEST)
    previous, owned_generation =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation setup") do
            if rank == 0
                old = if ispath(manifest_path)
                    _pencil_hybrid_manifest(manifest_path, model, nranks, collision)
                else
                    nothing
                end
                if old !== nothing
                    location = _pencil_hybrid_generation_path(directory, old.generation)
                    for r = 1:nranks
                        _pencil_hybrid_file_digest(joinpath(location, old.rank_files[r])) ==
                        old.rank_sha256[r] || throw(
                            ArgumentError(
                                "superseded Pencil hybrid checkpoint rank checksum mismatch",
                            ),
                        )
                    end
                end
                old,
                basename(mktempdir(directory; prefix = _PENCIL_HYBRID_GENERATION, cleanup = false))
            else
                nothing, ""
            end
        end
    try
        generation = _pencil_hybrid_broadcast_generation(owned_generation, comm, rank)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank write") do
            location = _pencil_hybrid_generation_path(directory, generation)
            path = joinpath(location, HybridPlasmaPIC._mpi_checkpoint_rank_filename(rank + 1))
            !ispath(path) && !islink(path) ||
                throw(ArgumentError("new Pencil hybrid rank file already exists"))
            HybridPlasmaPIC._atomic_serialize(path, state)
        end
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "manifest publication") do
            if rank == 0
                location = _pencil_hybrid_generation_path(directory, owned_generation)
                files = ntuple(r -> HybridPlasmaPIC._mpi_checkpoint_rank_filename(r), nranks)
                digests = map(name -> _pencil_hybrid_file_digest(joinpath(location, name)), files)
                manifest = merge(
                    common,
                    phase,
                    (generation = owned_generation, rank_files = files, rank_sha256 = digests),
                )
                HybridPlasmaPIC._atomic_serialize(manifest_path, _pencil_hybrid_envelope(manifest))
            end
        end
    catch original
        (
            original isa InterruptException ||
            original isa OutOfMemoryError ||
            original isa StackOverflowError
        ) && rethrow()
        trace = catch_backtrace()
        try
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "failed generation cleanup") do
                rank == 0 && _pencil_hybrid_remove_generation(directory, owned_generation, nranks)
            end
        catch cleanup_error
            (
                cleanup_error isa InterruptException ||
                cleanup_error isa OutOfMemoryError ||
                cleanup_error isa StackOverflowError
            ) && rethrow()
            throw(
                CompositeException([
                    CapturedException(original, trace),
                    CapturedException(cleanup_error, catch_backtrace()),
                ]),
            )
        end
        rethrow()
    end
    try
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "superseded generation cleanup") do
            rank == 0 &&
                previous !== nothing &&
                _pencil_hybrid_remove_generation(directory, previous.generation, nranks)
        end
    catch cleanup_error
        (
            cleanup_error isa InterruptException ||
            cleanup_error isa OutOfMemoryError ||
            cleanup_error isa StackOverflowError
        ) && rethrow()
        throw(
            CompositeException([
                ErrorException(
                    "Pencil hybrid checkpoint was published, but superseded-file cleanup failed",
                ),
                CapturedException(cleanup_error, catch_backtrace()),
            ]),
        )
    end
    return manifest_path
end

function _pencil_hybrid_validate_rank_state(
    state,
    manifest,
    model::DistributedHybrid{T,G,R,P},
    rank,
    configuration,
    layout,
    owned,
    collision = nothing,
) where {T,G,R,P}
    _pencil_hybrid_checkpoint_keys(
        state,
        (
            keys(configuration)...,
            _pencil_hybrid_checkpoint_phase(model, collision)...,
            :rank,
            keys(layout)...,
            :fields,
            :species,
        ),
    )
    _pencil_hybrid_checkpoint_common(state, T, configuration, model._antenna, collision)
    if collision !== nothing
        _pencil_collision_incoming_configuration(
            collision,
            (state.fields, state.species),
            state.collision.coulomb_log,
            nothing,
        )
    end
    state.rank isa Int && state.rank == rank ||
        throw(ArgumentError("Pencil hybrid checkpoint rank mismatch"))
    for name in _pencil_hybrid_checkpoint_phase(model, collision)
        isequal(getproperty(state, name), getproperty(manifest, name)) ||
            throw(ArgumentError("Pencil hybrid rank phase differs from manifest"))
    end
    for name in keys(layout)
        value, expected = getproperty(state, name), getproperty(layout, name)
        typeof(value) === typeof(expected) && isequal(value, expected) ||
            throw(ArgumentError("Pencil hybrid checkpoint $name differs from current layout"))
    end
    transport = _pencil_hybrid_has_force(model.fields)
    field_names = keys(_pencil_hybrid_checkpoint_live_fields(model))
    _pencil_hybrid_checkpoint_keys(state.fields, field_names)
    vectors = (:B, :E, :ui, :J, :gradp)
    vector_names = transport ? (vectors..., :E_force) : vectors
    gyrotropic = model._pressure isa _PencilCGLPressure
    if gyrotropic
        vector_names = (vector_names..., :pforce)
    end
    source = model._antenna
    if source !== nothing
        vector_names = (vector_names..., :antenna_curl)
        if source.reservoir !== nothing
            vector_names = (vector_names..., :antenna_before)
        end
    end
    for name in vector_names
        getproperty(state.fields, name) isa NTuple{3,Array{T,3}} || throw(
            ArgumentError(
                "Pencil hybrid checkpoint requires ordinary three-component Array fields",
            ),
        )
    end
    scalars = (:n, :pe, :ninv)
    for name in (gyrotropic ? (scalars..., :cgl_dp) : scalars)
        getproperty(state.fields, name) isa Array{T,3} ||
            throw(ArgumentError("Pencil hybrid checkpoint requires ordinary scalar Array fields"))
    end
    fields = _pencil_hybrid_checkpoint_arrays(state.fields)
    destination = (
        _pencil_hybrid_arrays(model)...,
        _pencil_hybrid_metadata(model)...,
        _pencil_hybrid_particle_work(model)...,
    )
    for (i, array) in enumerate(fields)
        size(array) == layout.parent_size ||
            throw(DimensionMismatch("Pencil hybrid incoming field shape mismatch"))
        for j = 1:(i-1)
            HybridPlasmaPIC._particle_arrays_mightalias(array, fields[j]) &&
                throw(ArgumentError("Pencil hybrid incoming fields must be independent"))
        end
        for other in destination
            HybridPlasmaPIC._particle_arrays_mightalias(array, parent(other)) && throw(
                ArgumentError("Pencil hybrid incoming fields must be detached from model storage"),
            )
        end
        _aliases_workspace(array, model.g) && throw(
            ArgumentError("Pencil hybrid incoming fields must be detached from Fourier storage"),
        )
    end
    _pencil_hybrid_finite_fields(state.fields, model)
    if source !== nothing
        _pencil_antenna_check_curl(source, state.fields.antenna_curl)
        if source.reservoir !== nothing
            all(a -> all(isfinite, a), state.fields.antenna_before) || throw(
                ArgumentError("saved antenna reservoir requires finite pre-source magnetic fields"),
            )
        end
    end
    state.species isa Vector && length(state.species) == length(model.owners) || throw(
        ArgumentError("Pencil hybrid checkpoint requires matching ordered population records"),
    )
    populations = P[]
    for (s, record) in enumerate(state.species)
        _pencil_hybrid_checkpoint_keys(record, HybridPlasmaPIC._CHECKPOINT_PARTICLE_FIELDS)
        ps = HybridPlasmaPIC._checkpoint_species(record, Val(3), T)
        ps isa P || throw(
            ArgumentError("Pencil hybrid checkpoint requires ordinary Vector particle leaves"),
        )
        isequal((ps.q, ps.m), model._species_scalars[s]) ||
            throw(ArgumentError("Pencil hybrid incoming q/m differs from cached binding"))
        push!(populations, ps)
    end
    _pencil_hybrid_species(
        model,
        populations;
        bound = false,
        values = true,
        factors = true,
        counts = false,
    )
    _pencil_owned_particles(populations, model.g, owned)
    for ps in populations, live in model.owners
        HybridPlasmaPIC._particle_sets_mightalias(ps, live) && throw(
            ArgumentError("Pencil hybrid incoming particles must be detached from destination"),
        )
    end
    for array in fields, species in (populations, model.owners, model._staged), ps in species
        HybridPlasmaPIC._mightalias_particle_storage(array, ps) &&
            throw(ArgumentError("Pencil hybrid incoming fields must not alias particle storage"))
    end
    return populations
end

function _pencil_hybrid_prepared_restore(
    model::DistributedHybrid{T},
    state,
    particles,
    fields,
    pressure,
    antenna_operands,
) where {T}
    scalars = Tuple{T,T}[(ps.q, ps.m) for ps in particles]
    counts = Int[length(ps.weight) for ps in particles]
    targets =
        map(parent, _pencil_hybrid_checkpoint_arrays(_pencil_hybrid_checkpoint_live_fields(model)))
    return (
        state = state,
        particles = particles,
        scalars = scalars,
        counts = counts,
        fields = fields,
        targets = targets,
        pressure = pressure,
        antenna_operands = antenna_operands,
    )
end

function _pencil_hybrid_prepare_rank_state(
    state,
    manifest,
    model::DistributedHybrid{T,G,R,P},
    rank,
    nranks,
    collision = nothing,
) where {T,G,R,P}
    populations = _pencil_hybrid_validate_rank_state(
        state,
        manifest,
        model,
        rank,
        _pencil_hybrid_checkpoint_config(model, nranks, collision),
        _pencil_hybrid_checkpoint_layout(model),
        model._layout.by_rank[rank+1],
        collision,
    )
    prepared = P[
        HybridPlasmaPIC._prepare_particle_replacement(ps, eachindex(ps.weight)) for
        ps in populations
    ]
    return _pencil_hybrid_prepared_restore(
        model,
        state,
        prepared,
        _pencil_hybrid_checkpoint_arrays(state.fields),
        _pencil_hybrid_stored_pressure(model, state.fields),
        _pencil_hybrid_saved_antenna_operands(model._antenna, state.fields),
    )
end

function _pencil_hybrid_restore_staging(model)
    source_model = model._antenna
    fields = _pencil_hybrid_field_arrays(model._candidate)
    antenna_operands = nothing
    if source_model !== nothing
        # The reused derivative pencils stage the incoming source curl.
        # The carried source is published before stepping reuses this scratch.
        fields = (fields..., model._lapJ...)
        reservoir = source_model.reservoir
        if reservoir !== nothing
            fields = (fields..., reservoir.staged_before...)
            antenna_operands =
                (curl = map(parent, model._lapJ), before = map(parent, reservoir.staged_before))
        end
    end
    return fields, antenna_operands
end

function _pencil_hybrid_repartition_rank(
    model::DistributedHybrid{T,G,R,P},
    manifest,
    location,
    collision = nothing,
) where {T,G,R,P}
    owned = model._layout.by_rank[model._layout.rank]
    fields, antenna_operands = _pencil_hybrid_restore_staging(model)
    targets = map(PencilArrays.global_view, fields)
    populations = P[HybridPlasmaPIC.ParticleSet{3,T}(0; q, m) for (q, m) in model._species_scalars]
    configuration = merge(
        _pencil_hybrid_checkpoint_config(model, manifest.nranks, collision),
        (owned_ranges = manifest.owned_ranges,),
    )
    copied = 0
    for (s, source) in enumerate(manifest.owned_ranges)
        overlap = ntuple(
            d -> max(first(owned[d]), first(source[d])):min(last(owned[d]), last(source[d])),
            3,
        )
        any(isempty, overlap) && continue
        path = joinpath(location, manifest.rank_files[s])
        state = _pencil_hybrid_rank_state(path, manifest.rank_sha256[s])
        layout = _pencil_checkpoint_saved_layout(state, source, "Pencil hybrid")
        incoming = _pencil_hybrid_validate_rank_state(
            state,
            manifest,
            model,
            s - 1,
            configuration,
            layout,
            source,
            collision,
        )
        _pencil_checkpoint_copy_intersection!(
            targets,
            _pencil_hybrid_checkpoint_arrays(state.fields),
            overlap,
            source,
            layout.permutation,
        )
        copied += length(CartesianIndices(overlap))
        for (destination, ps) in zip(populations, incoming)
            _pencil_checkpoint_append_owned!(destination, ps, model.g, owned)
        end
    end
    copied == length(parent(model.fields.n)) ||
        throw(ArgumentError("Pencil hybrid saved fields do not cover this destination pencil"))
    _pencil_hybrid_finite_fields(model._candidate, model)
    if model._antenna !== nothing
        _pencil_antenna_check_curl(model._antenna, map(parent, model._lapJ))
    end
    _pencil_hybrid_species(model, populations; bound = false, values = true, counts = false)
    _pencil_owned_particles(populations, model.g, owned)
    return _pencil_hybrid_prepared_restore(
        model,
        manifest,
        populations,
        map(parent, fields),
        _pencil_hybrid_stored_pressure(model, model._candidate),
        antenna_operands,
    )
end

"""
    load_mpi_checkpoint!(model::DistributedHybrid, dir; repartition=false) -> model

Restore exact typed cached physics/qm, the configured shape and complete
carried fields, particles and phase. The default requires matching rank count
and layout. Old destination field/qm/count/cache/clock/phase values may
be stale; ordinary representation and immutable configuration remain required.
Deserialize into private rank data, check all aliases, and prepare replacement
leaves/count rows on every rank before any public store. No reconstruction, deposition,
Poisson, curl, Ohm, predictor, recentering, priming or field projection occurs.
Finite-reservoir antenna policies replay the last substep in scratch to
validate the saved operands and work.

With `repartition=true`, allow a different rank count or physical pencil layout
on the same global grid. Each destination reads the old rank files intersecting
its box and restores their fields and marker records before publication. All
ranks must agree on the restore mode.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(model::DistributedHybrid, dir; repartition = false)
    return _pencil_hybrid_load_checkpoint!(model, dir, nothing; repartition)
end

function _pencil_hybrid_load_checkpoint!(model::DistributedHybrid, dir, collision; repartition)
    comm = model.g.fft.comm
    rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    context = "Pencil hybrid checkpoint"
    raw_dir, _, repartition =
        _pencil_hybrid_checkpoint_agreement(model, dir, nranks, collision; repartition)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "restore destination storage") do
        _pencil_hybrid_storage(model)
        _pencil_hybrid_species(
            model,
            model.owners;
            bound = true,
            values = false,
            factors = false,
            counts = false,
        )
    end
    directory = first(_agree_configuration(comm, context) do
        (realpath(raw_dir),)
    end)
    manifest = first(
        _agree_configuration(comm, context) do
            record = _pencil_hybrid_manifest(
                joinpath(directory, _PENCIL_HYBRID_MANIFEST),
                model,
                nranks,
                collision;
                repartition,
            )
            _pencil_hybrid_generation_path(directory, record.generation)
            (record,)
        end,
    )
    saved = HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank restore preparation") do
        location = _pencil_hybrid_generation_path(directory, manifest.generation)
        repartition &&
            return _pencil_hybrid_repartition_rank(model, manifest, location, collision)
        path = joinpath(location, manifest.rank_files[rank+1])
        incoming = _pencil_hybrid_rank_state(path, manifest.rank_sha256[rank+1])
        # File decoding owns these arrays. Preparation checks the incoming
        # aliases and builds independent, ready-to-publish particle leaves.
        _pencil_hybrid_prepare_rank_state(incoming, manifest, model, rank, nranks, collision)
    end
    return _pencil_hybrid_restore_prepared!(model, saved, collision, context)
end

function _pencil_hybrid_restore_prepared!(model::DistributedHybrid, saved, collision, context)
    comm = model.g.fft.comm
    thermal = get(saved.state, :electron_thermal, nothing)
    _pencil_validate_saved_pressure(model, saved.pressure, thermal, saved.state.step, context)
    antenna = get(saved.state, :antenna_source, nothing)
    _pencil_validate_saved_antenna(
        model,
        (saved.fields[1], saved.fields[2], saved.fields[3]),
        antenna,
        saved.state.time,
        saved.state.step,
        saved.state.last_dt,
        context,
        saved.antenna_operands,
    )
    # This final all-rank gate has no field reconstruction or neutrality policy.
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "complete publication preflight") do
        _pencil_hybrid_storage(model)
        _pencil_hybrid_species(
            model,
            model.owners;
            bound = true,
            values = false,
            factors = false,
            counts = false,
        )
        if collision !== nothing
            _pencil_chy_roles(collision, saved.particles)
            _pencil_collision_cell_admission(model, saved.particles)
        end
    end
    for s in eachindex(model.owners)
        replacement = saved.particles[s]
        HybridPlasmaPIC._publish_particle_replacement!(model.owners[s], replacement)
        model.owners[s].q = replacement.q
        model.owners[s].m = replacement.m
    end
    foreach(copyto!, saved.targets, saved.fields)
    copyto!(model._species_scalars, saved.scalars)
    copyto!(model._population_counts, saved.counts)
    model.initialized[] = saved.state.initialized
    model.primed[] = saved.state.primed
    model.last_dt[] = saved.state.last_dt
    model.time[] = saved.state.time
    model.step[] = saved.state.step
    model._floor_count[] = 0
    _pencil_publish_pressure!(model._pressure, thermal)
    _pencil_publish_antenna!(model._antenna, antenna)
    if collision !== nothing
        _pencil_chy_publish_checkpoint_phase!(collision, saved.state.collision_source)
    end
    return model
end
