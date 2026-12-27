# Complete carried hybrid state; field and phase reconstruction is absent.
const _PENCIL_HYBRID_POLICY = (
    manifest = "pencil_hybrid_manifest.ser",
    prefix = "_pencil_hybrid_",
    tag = :pencil_hybrid_manifest,
    label = "Pencil hybrid",
)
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
        faraday_policy = :reject_underflowing_ohm_field,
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
            integrator_policy = collision.split === :coulomb_boris_coulomb ?
                                :synchronous_boris_half_kick_native_hybrid_v1 :
                                collision.split === :coulomb_joined_boris_coulomb ?
                                :initial_boris_half_kick_joined_native_hybrid_v1 :
                                synchronized ?
                                :synchronized_coulomb_halves_around_native_hybrid_v2 :
                                :after_field_subcycles_coulomb_before_carried_ohm_v1,
            base_schema = schema,
            collision = _pencil_chy_config(collision),
        ),
    )
    # Ideal isothermal CIC or TSC records without an antenna keep the original
    # schema-10 identity. Every other composition also binds the native
    # identity that the collision keys replace.
    fixed = collision.step_policy === :fixed
    sha = collision.stream_policy === _PENCIL_SHA_COLLISION_POLICY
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
        _pencil_checkpoint_check_options(dir, repartition)
        String(dir), _pencil_hybrid_checkpoint_config(model, nranks, collision), repartition
    end
end

# Check the clock of a record and the histories that belong to it.
function _pencil_hybrid_checkpoint_clock(record, model, collision)
    (; primed, last_dt, time, step) = record
    _pencil_checkpoint_clock(record, eltype(model.g.L), _PENCIL_HYBRID_POLICY.label)
    _pencil_pic_phase_values(primed, last_dt, time, step)
    pressure, antenna = model._pressure, model._antenna
    pressure === nothing || _pencil_check_pressure_history(pressure, record.electron_thermal, step)
    antenna === nothing ||
        _pencil_check_antenna_history(antenna, record.antenna_source, time, step, last_dt)
    collision === nothing || _pencil_chy_validate_checkpoint_phase(collision, record)
    _pencil_hybrid_clock(time, step, last_dt)
    return nothing
end

function _pencil_hybrid_manifest(path, model, nranks, collision = nothing; repartition = false)
    return _pencil_checkpoint_model_manifest(
        record -> _pencil_hybrid_checkpoint_clock(record, model, collision),
        path,
        _pencil_hybrid_checkpoint_config(model, nranks, collision),
        _pencil_hybrid_checkpoint_phase(model, collision),
        model.g.n,
        _PENCIL_HYBRID_POLICY;
        repartition,
    )
end

# The clock of a live model and its histories, named as in `_pencil_hybrid_checkpoint_phase`.
function _pencil_hybrid_saved_clock(model, collision = nothing)
    clock = (
        initialized = model.initialized[],
        primed = model.primed[],
        last_dt = model.last_dt[],
        time = model.time[],
        step = model.step[],
    )
    if model._pressure !== nothing
        clock = merge(clock, (electron_thermal = _pencil_hybrid_thermal(model._pressure),))
    end
    if model._antenna !== nothing
        clock = merge(clock, (antenna_source = _pencil_antenna_history(model._antenna),))
    end
    collision === nothing && return clock
    return merge(clock, (collision_source = _pencil_chy_checkpoint_phase(collision),))
end

# The fields of a checkpoint. A field that the model does not use has no entry.
function _pencil_hybrid_checkpoint_live_fields(model)
    source = model._antenna
    reservoir = source === nothing ? nothing : source.reservoir
    fields = (;
        model.fields...,
        antenna_curl = source === nothing ? nothing : source.curl,
        antenna_before = reservoir === nothing ? nothing : reservoir.before,
    )
    # Not `filter(…, keys(fields))`: for a tuple, the compiler follows every possible result.
    used = [name for name in keys(fields) if getproperty(fields, name) !== nothing]
    return NamedTuple{Tuple(used)}(fields)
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
    clock = HybridPlasmaPIC._mpi_collective_stage(comm, context, "save particle ownership") do
        _pencil_owned_particles(model.owners, model.g, model._layout)
        phase = _pencil_hybrid_saved_clock(model, collision)
        collision === nothing || _pencil_chy_validate_checkpoint_phase(collision, phase)
        phase
    end
    fields = map(_pencil_hybrid_checkpoint_live_fields(model)) do value
        value isa Tuple ? map(parent, value) : parent(value)
    end
    return _pencil_checkpoint_publish(
        path -> _pencil_hybrid_manifest(path, model, nranks, collision),
        _ -> (;
            common...,
            clock...,
            rank,
            _pencil_checkpoint_layout(model.fields.n)...,
            fields,
            species = map(HybridPlasmaPIC._checkpoint_particle_state, model.owners),
        ),
        (generation, rank_files, rank_sha256) ->
            merge(common, clock, (; generation, rank_files, rank_sha256)),
        raw_dir,
        _PENCIL_HYBRID_POLICY,
        comm,
    )
end

# A restore and a repartition stage the fields of the model in its candidate. The curl of
# the antenna uses scratch pencils that the next step overwrites.
function _pencil_hybrid_restore_staging(model)
    fields = _pencil_hybrid_field_arrays(model._candidate)
    source = model._antenna
    source === nothing && return fields
    append!(fields, model._lapJ)
    source.reservoir === nothing || append!(fields, source.reservoir.staged_before)
    return fields
end

function _pencil_hybrid_read_ranks(
    model::DistributedHybrid{T},
    manifest,
    location,
    collision,
) where {T}
    (; label) = _PENCIL_HYBRID_POLICY
    phases = _pencil_hybrid_checkpoint_phase(model, collision)
    live = _pencil_hybrid_checkpoint_live_fields(model)
    configuration = merge(
        _pencil_hybrid_checkpoint_config(model, manifest.nranks, collision),
        (; manifest.owned_ranges),
    )
    function check(@nospecialize(state), rank, layout, owned)
        fields = (keys(configuration)..., keys(layout)..., :fields, :species)
        _pencil_checkpoint_rank_header(state, manifest, rank, fields, phases, label)
        _pencil_checkpoint_matches(state, configuration, label)
        _pencil_checkpoint_rank_fields(state, live, layout, T, label)
        _pencil_hybrid_finite_fields(state.fields, model)
        model._antenna === nothing ||
            _pencil_antenna_check_curl(model._antenna, state.fields.antenna_curl)
        return _pencil_checkpoint_rank_species(state, model, owned, label)
    end
    particles = _pencil_checkpoint_read_model!(
        check,
        _pencil_hybrid_field_arrays,
        _pencil_hybrid_restore_staging(model),
        model,
        manifest,
        location,
        label,
    )
    return (; particles, clock = manifest)
end

"""
    load_mpi_checkpoint!(model::DistributedHybrid, dir; repartition=false) -> model

Collectively restore a checkpoint of [`save_mpi_checkpoint`](@ref). The grid, the physics, the
shape, the antenna and the charge and mass of every species must match the model. Its present
fields, particles, histories and clock are replaced and can hold any value.

Each rank reads the saved files that intersect its pencil. It checks their digests, fields and
particles. All ranks compare the thermal and antenna histories with the saved fields before any
rank changes the model. For an antenna with a finite reservoir, they repeat its last update in
scratch arrays. All fields keep the saved bits, because no moment, curl, Ohm's law or predictor
is evaluated.

By default the number of ranks and their pencils must match, and the particles keep their order.
With `repartition=true` both can differ. All ranks must agree on the mode.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(model::DistributedHybrid, dir; repartition = false)
    return _pencil_hybrid_load_checkpoint!(model, dir, nothing; repartition)
end

function _pencil_hybrid_load_checkpoint!(model::DistributedHybrid, dir, collision; repartition)
    comm = model.g.fft.comm
    nranks = Int(MPI.Comm_size(comm))
    context = "Pencil hybrid checkpoint"
    raw_dir, _ = _pencil_hybrid_checkpoint_agreement(model, dir, nranks, collision; repartition)
    manifest, location = _pencil_checkpoint_open(raw_dir, _PENCIL_HYBRID_POLICY, comm) do path
        _pencil_hybrid_manifest(path, model, nranks, collision; repartition)
    end
    saved = HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank restore preparation") do
        _pencil_hybrid_read_ranks(model, manifest, location, collision)
    end
    return _pencil_hybrid_restore_prepared!(model, saved, collision, context)
end

# Compare the histories with the staged fields. Afterwards nothing can fail.
function _pencil_hybrid_restore_prepared!(model::DistributedHybrid, saved, collision, context)
    (; clock) = saved
    thermal, antenna = get(clock, :electron_thermal, nothing), get(clock, :antenna_source, nothing)
    source, staged = model._antenna, model._candidate
    stored = _pencil_hybrid_stored_pressure(model, staged)
    _pencil_validate_saved_pressure(model, stored, thermal, clock.step, context)
    operands = if source === nothing
        nothing
    elseif source.reservoir === nothing
        (curl = map(parent, model._lapJ),)
    else
        (curl = map(parent, model._lapJ), before = map(parent, source.reservoir.staged_before))
    end
    _pencil_validate_saved_antenna(
        model,
        map(parent, staged.B),
        antenna,
        clock.time,
        clock.step,
        clock.last_dt,
        context,
        operands,
    )
    _pencil_restore_particles!(model, saved)
    map!(ps -> length(ps.weight), model._population_counts, model.owners)
    _pencil_hybrid_copy_fields!(
        _pencil_hybrid_field_arrays(_pencil_hybrid_checkpoint_live_fields(model)),
        _pencil_hybrid_restore_staging(model),
    )
    _pencil_publish_pressure!(model._pressure, thermal)
    _pencil_publish_antenna!(source, antenna)
    collision === nothing ||
        _pencil_chy_publish_checkpoint_phase!(collision, clock.collision_source)
    return model
end
