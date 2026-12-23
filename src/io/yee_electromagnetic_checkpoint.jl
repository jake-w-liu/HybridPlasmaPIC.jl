# Synchronized full-vector cloud PIC has a distinct schema. Closed-source
# configuration/storage/restore mechanics are shared with longitudinal IO;
# file publication, archive metadata and checksums keep their existing owners.
const _YE_CHECKPOINT_POLICY_VERSION = 1
const _YE_CHECKPOINT_POLICY_FIELDS = (
    :gather_policy_version,
    :current_policy_version,
    :pec_policy_version,
    :event_policy_version,
    :integrator_policy_version,
    :arithmetic_policy_version,
)
const _YE_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :D,
    :T,
    :ncell,
    :L,
    :dx,
    :periodic,
    :shape,
    :shape_width_type,
    :shape_width_bits,
    :background_charge,
    :background_charge_type,
    :background_charge_bits,
    :left_plate_charge,
    :left_plate_charge_type,
    :left_plate_charge_bits,
    :c,
    :c_type,
    :c_bits,
    :gauss_policy,
    :plate_policy,
    :gather_policy,
    :current_policy,
    :pec_policy,
    :event_policy,
    :integrator_policy,
    :velocity_phase,
    :field_phase,
    :timestep_policy,
    :arithmetic_policy,
    :force_policy,
    :force_policy_version,
    _YE_CHECKPOINT_POLICY_FIELDS...,
    :particle_layout,
    :species,
    :fields,
    :initialized,
    :phase,
    :time,
    :step,
    :last_dt,
    :right_plate_charge,
    :last_impulse,
    :last_work,
    :last_modified_energy_defect,
    :last_physical_energy_change,
)

function _ye_checkpoint_boundary_policies(st)
    if st._specular !== nothing
        event = if st.relativistic && _ye_mixed_reflection(st) !== nothing
            :stationary_relativistic_thermal_flux_single_contact
        elseif st.relativistic
            _ye_restitution_coefficients(st) === nothing ?
            :stationary_relativistic_specular_single_contact :
            :stationary_relativistic_passive_proper_normal_restitution_single_contact
        elseif _ye_sheath_mixed(st)
            :prescribed_thin_sheath_escaping_flux_v1
        elseif _ye_drifting_thermal_mixed(st)
            :mixed_thermal_tangential_drift_bounded_reflection
        elseif _ye_rough_mixed(st)
            :stationary_mixed_tangential_restitution_bounded_reflection
        elseif _ye_mixed_reflection(st) !== nothing
            :stationary_mixed_bounded_reflection
        elseif _ye_multi_reflection(st)
            _ye_restitution_coefficients(st) === nothing ?
            :stationary_specular_bounded_multi_contact :
            :stationary_passive_restitution_bounded_multi_contact
        elseif _ye_restitution_coefficients(st) === nothing
            :stationary_specular_single_contact_per_marker
        else
            :stationary_passive_restitution_single_contact_per_marker
        end
        return (:isolated_left_derived_right, :signed_reflected_cloud_path_exact_rounded, event)
    end
    if st._inflow !== nothing
        source = st._inflow_source
        event = if source === nothing
            :prescribed_opening_inflow_grouped_drift_capture
        elseif source isa _YeeEMScheduledInflow
            :scheduled_opening_inflow_grouped_drift_capture
        elseif _ye_profiled_thermal_state(source)
            :profiled_thermal_state_inflow_grouped_drift_capture
        elseif _ye_profiled_thermal(source)
            :profiled_thermal_inflow_grouped_drift_capture
        else
            :deterministic_thermal_inflow_grouped_drift_capture
        end
        current =
            st.capture_newborns ? :grouped_opening_birth_and_complete_first_drift_with_capture :
            :grouped_opening_birth_and_segmented_live_path_and_death
        return (:isolated_dynamic_free_plates, current, event)
    end
    if st._capture === nothing
        event = st.relativistic ? :strict_subluminal_interior_drift : :strict_event_free
        return (:isolated_left_derived_right, :original_source_path_exact_rounded, event)
    end
    if st._capture_opening !== nothing
        return st._drift_contact === nothing ?
               (
            :isolated_dynamic_free_plates,
            :live_path_then_stationary_death,
            :relativistic_terminal_passive_capture,
        ) :
               (
            :isolated_dynamic_free_plates,
            :segmented_live_path_and_stationary_death,
            :relativistic_single_drift_capture,
        )
    end
    if st._drift_contact === nothing
        return (
            :isolated_dynamic_free_plates,
            :live_path_then_stationary_death,
            :terminal_passive_capture,
        )
    end
    if _ye_clustered_capture(st)
        return (
            :isolated_dynamic_free_plates,
            :segmented_live_path_and_combined_stationary_death,
            :grouped_drift_capture,
        )
    end
    return (
        :isolated_dynamic_free_plates,
        :segmented_live_path_and_stationary_death,
        :earliest_drift_capture,
    )
end

_ye_checkpoint_integrator_policy(st) =
    st._capture_opening !== nothing && st._drift_contact !== nothing ?
    :synchronized_relativistic_boris_segmented_drift_whole_wave_yee :
    st.relativistic ? :synchronized_relativistic_boris_kdk_yee :
    st._drift_contact === nothing ? :synchronized_boris_kdk_yee :
    :synchronized_boris_segmented_drift_whole_wave_yee

_ye_checkpoint_force_policy(st) =
    st.relativistic ? :original_geometry_wide_relativistic_boris :
    :original_geometry_boris_nearest_even

function _ye_validate_checkpoint_configuration(s, st::YeeElectromagneticPIC)
    _yee_closed_validate_checkpoint_configuration(s, st, _ye_checkpoint_force_policy(st))
    _yl_validate_checkpoint_ieee(:c, s.c, s.c_type, s.c_bits, st.c)
    plate, current, event = _ye_checkpoint_boundary_policies(st)
    s.gauss_policy === :original_source_exact_rounded &&
        s.plate_policy === plate &&
        s.gather_policy === :matched_cloud_edge_nodal &&
        s.current_policy === current &&
        s.pec_policy === :stored_zero_tangent_E_Bx &&
        s.event_policy === event &&
        s.integrator_policy === _ye_checkpoint_integrator_policy(st) &&
        s.velocity_phase === :synchronized &&
        s.field_phase === :synchronized &&
        s.timestep_policy === :fixed_after_first_success &&
        s.arithmetic_policy === :nearest_gradual || throw(
        ArgumentError("checkpoint Yee electromagnetic source or stepping policy is unsupported"),
    )
    all(
        name -> getproperty(s, name) === _YE_CHECKPOINT_POLICY_VERSION,
        _YE_CHECKPOINT_POLICY_FIELDS,
    ) || throw(ArgumentError("unsupported Yee electromagnetic checkpoint policy version"))
    restitution = _ye_restitution_coefficients(st)
    if restitution === nothing
        !haskey(s, :normal_restitution) ||
            throw(ArgumentError("checkpoint normal restitution requires the passive wall policy"))
    else
        _validate_checkpoint_container(s, (:normal_restitution,))
        typeof(s.normal_restitution) === typeof(restitution) &&
            isequal(s.normal_restitution, restitution) ||
            throw(ArgumentError("checkpoint normal restitution coefficients differ"))
    end
    wall = st._specular
    mixed = _ye_mixed_reflection(st)
    if mixed === nothing
        !haskey(s, :mixed_wall) ||
            throw(ArgumentError("checkpoint mixed plate laws require their wall policy"))
    else
        _validate_checkpoint_container(s, (:mixed_wall,))
        expected = _ye_mixed_wall_checkpoint_configuration(mixed)
        typeof(s.mixed_wall) === typeof(expected) && isequal(s.mixed_wall, expected) ||
            throw(ArgumentError("checkpoint mixed plate laws, seed or RNG runtime differ"))
    end
    if wall !== nothing && (wall.max_contacts > 1 || mixed !== nothing)
        _validate_checkpoint_container(s, (:max_wall_contacts,))
        s.max_wall_contacts === wall.max_contacts ||
            throw(ArgumentError("checkpoint reflection contact limit differs"))
    elseif haskey(s, :max_wall_contacts)
        throw(ArgumentError("checkpoint contact limit requires a multi-contact reflection policy"))
    end
    _ye_validate_checkpoint_inflow_configuration(s, st._inflow_source)
    return nothing
end

function _ye_validate_checkpoint_inflow_configuration(s, source)
    scheduled = source isa _YeeEMScheduledInflow
    thermal = source isa NamedTuple
    haskey(s, :thermal_inflow) == thermal && haskey(s, :scheduled_inflow) == scheduled ||
        throw(ArgumentError("checkpoint inflow source kind differs"))
    source === nothing && return nothing
    key = scheduled ? :scheduled_inflow : :thermal_inflow
    expected = _ye_checkpoint_inflow_configuration(source)
    saved = getproperty(s, key)
    typeof(saved) === typeof(expected) && isequal(saved, expected) ||
        throw(ArgumentError("checkpoint inflow source configuration or RNG runtime differs"))
    return nothing
end

function _ye_mixed_wall_checkpoint_configuration(mixed)
    runtime = mixed.seed === nothing ? nothing : _collisional_runtime()
    return (laws = mixed.laws, seed = mixed.seed, runtime = runtime)
end

function _ye_checkpoint_inflow_configuration(inflow::_YeeEMScheduledInflow)
    sources = map(inflow.sources) do source
        return merge(source, (flux = _ye_thermal_checkpoint_flux(source.flux),))
    end
    return (;
        max_births = inflow.max_births,
        sources,
        policy = :floor_exact_flux_with_prescribed_opening_velocity,
    )
end

function _ye_checkpoint_inflow_configuration(thermal::NamedTuple)
    if _ye_profiled_thermal_state(thermal)
        sources = map(thermal.sources) do source
            return merge(
                source,
                (
                    flux = _ye_thermal_checkpoint_flux(source.flux),
                    temperature = _ye_thermal_checkpoint_profile(source.temperature),
                    drift = _ye_thermal_checkpoint_profile(source.drift),
                ),
            )
        end
        return merge(
            thermal,
            (
                sources = sources,
                policy = :floor_exact_flux_with_profiled_thermal_opening_and_keyed_draws,
                runtime = _collisional_runtime(),
            ),
        )
    end
    if _ye_profiled_thermal(thermal)
        sources = map(
            source -> merge(source, (flux = _ye_thermal_checkpoint_flux(source.flux),)),
            thermal.sources,
        )
        return merge(
            thermal,
            (
                sources = sources,
                policy = :floor_exact_piecewise_linear_zero_exterior_flux_with_keyed_thermal_draws,
                runtime = _collisional_runtime(),
            ),
        )
    end
    return merge(
        thermal,
        (
            policy = :floor_exact_fixed_flux_with_keyed_thermal_draws,
            runtime = _collisional_runtime(),
        ),
    )
end

function _ye_checkpoint_inflow_opening(source, step, dt)
    duration = _exact_rational(dt)
    opening, closing = _ye_thermal_opening_window(step, duration)
    evidence = (
        step = step,
        phase = :opening,
        opening_time = opening,
        closing_time = closing,
        channels = _ye_inflow_schedule(source, step, duration),
    )
    (source isa _YeeEMScheduledInflow || !_ye_profiled_thermal_state(source)) && return evidence
    temperatures =
        map(channel -> _ye_thermal_at_opening(channel.temperature, opening), source.sources)
    drifts = map(channel -> _ye_thermal_at_opening(channel.drift, opening), source.sources)
    return (; evidence..., temperatures, drifts)
end

function _ye_validate_checkpoint_inflow_opening(s, source)
    scheduled = source isa _YeeEMScheduledInflow
    thermal = !scheduled && _ye_thermal_opening_evidence(source)
    haskey(s, :thermal_opening_schedule) == thermal &&
        haskey(s, :scheduled_opening_schedule) == scheduled ||
        throw(ArgumentError("checkpoint inflow opening schedule kind differs"))
    (thermal || scheduled) || return nothing
    key = scheduled ? :scheduled_opening_schedule : :thermal_opening_schedule
    expected = _ye_checkpoint_inflow_opening(source, s.step, s.last_dt)
    saved = getproperty(s, key)
    typeof(saved) === typeof(expected) && isequal(saved, expected) ||
        throw(ArgumentError("checkpoint inflow opening schedule differs from its flux integral"))
    return nothing
end

function _ye_checkpoint_schema(st)
    if st.relativistic
        if st._capture_opening !== nothing
            schema = st._drift_contact === nothing ? 29 : 30
            return st._layer === nothing ? schema : schema + 2
        end
        if st._specular === nothing
            return st._layer === nothing ? 19 : 28
        end
        schema = if _ye_mixed_reflection(st) !== nothing
            22
        else
            _ye_restitution_coefficients(st) === nothing ? 20 : 21
        end
        return st._layer === nothing ? schema : schema + 5
    end
    _ye_sheath_mixed(st) && return st._layer === nothing ? 33 : 34
    _ye_drifting_thermal_mixed(st) && return st._layer === nothing ? 23 : 24
    # The legacy layer schema binds stationary reflecting laws; the event
    # policy still distinguishes the laws.
    st._specular !== nothing && st._layer !== nothing && return 17
    _ye_mixed_reflection(st) !== nothing && return _ye_rough_mixed(st) ? 16 : 13
    _ye_multi_reflection(st) && return 12
    _ye_restitution_coefficients(st) !== nothing && return 11
    st._specular !== nothing && return 10
    source = st._inflow_source
    source isa _YeeEMScheduledInflow && return 18
    st.capture_newborns && return 15
    _ye_profiled_thermal_state(source) && return 14
    _ye_profiled_thermal(source) && return 9
    source !== nothing && return 8
    st._inflow !== nothing && return 7
    st._capture === nothing && return st._layer === nothing ? 2 : 3
    st._drift_contact === nothing && return 4
    return _ye_clustered_capture(st) ? 6 : 5
end

function _ye_layer_checkpoint_config(layer)
    return (
        cells = layer.cells,
        peak_rate = layer.peak_rate,
        profile = layer.profile,
        policy = :symmetric_graded_transverse_cayley,
        policy_version = 1,
    )
end

_ye_layer_checkpoint_history(ledger) = (
    initial_energy = ledger.initial_energy,
    last_face_loss = ledger.last_face_loss,
    total_face_loss = ledger.total_face_loss,
    last_work = ledger.last_work,
    total_work = ledger.total_work,
    last_defect = ledger.last_defect,
    total_defect = ledger.total_defect,
)

function _ye_read_layer_ledger(history)
    names = fieldnames(_YeeEMLayerLedger)
    _validate_checkpoint_container(history, names)
    all(name -> getproperty(history, name) isa fieldtype(_YeeEMLayerLedger, name), names) ||
        throw(ArgumentError("checkpoint transverse layer ledger types are invalid"))
    return _YeeEMLayerLedger(map(name -> getproperty(history, name), names)...)
end

function _ye_validate_layer_checkpoint(s, st, fields)
    layer = st._layer
    if layer === nothing
        !haskey(s, :layer) && !haskey(s, :layer_history) ||
            throw(ArgumentError("plain Yee electromagnetic checkpoints cannot contain layer state"))
        return nothing
    end
    _validate_checkpoint_container(s, (:layer, :layer_history))
    expected = _ye_layer_checkpoint_config(layer)
    typeof(s.layer) === typeof(expected) && isequal(s.layer, expected) || throw(
        ArgumentError("checkpoint transverse layer profile or policy does not match destination"),
    )
    ledger = _ye_read_layer_ledger(s.layer_history)
    _ye_validate_layer_ledger(
        st,
        ledger,
        _yee_layer_energy(fields, st),
        s.time,
        s.step,
        s.last_dt,
        s.last_work,
    )
    return ledger
end

function _ye_validate_capture_checkpoint(s, st, populations, layer, fields)
    inflow = if st._inflow === nothing
        !haskey(s, :inflow_history) ||
            throw(ArgumentError("checkpoint inflow history requires the open policy"))
        nothing
    else
        _validate_checkpoint_container(s, (:inflow_history,))
        s.inflow_history
    end
    _ye_validate_checkpoint_inflow_opening(s, st._inflow_source)
    opening = _ye_validate_inflow(st, inflow, populations, s.step, s.last_dt; source_replay = true)
    clustered = _ye_clustered_capture(st)
    if clustered
        _validate_checkpoint_container(s, (:max_drift_captures,))
        s.max_drift_captures === st.max_drift_captures ||
            throw(ArgumentError("checkpoint electromagnetic drift capture limit differs"))
    else
        !haskey(s, :max_drift_captures) || throw(
            ArgumentError("checkpoint drift capture limit requires the grouped capture policy"),
        )
    end
    if st._drift_contact === nothing
        !haskey(s, :drift_contact) ||
            throw(ArgumentError("checkpoint drift phase requires the drift capture policy"))
    else
        _validate_checkpoint_container(s, (:drift_contact,))
    end
    if st._capture === nothing
        !haskey(s, :capture_history) ||
            throw(ArgumentError("event-free Yee checkpoints cannot contain capture state"))
        right = _yee_closed_right_plate(
            st.left_plate_charge,
            st.background_charge,
            st.g.L[1],
            populations,
        )
        s.right_plate_charge isa _YeeLayerQ && s.right_plate_charge == right ||
            throw(ArgumentError("checkpoint right plate charge is inconsistent with sources"))
        return nothing
    end
    _validate_checkpoint_container(s, (:capture_history,))
    history = s.capture_history
    grouped =
        clustered ?
        _ye_cluster_capture_totals(st, populations, s.drift_contact, s.last_dt, opening) : nothing
    loss = layer === nothing ? zero(_YeeLayerQ) : sum(layer.last_face_loss)
    _ye_validate_capture_ledger(
        st,
        history,
        populations,
        s.right_plate_charge,
        s.time,
        s.step,
        s.last_dt,
        s.last_work,
        s.last_physical_energy_change,
        loss,
        _yee_layer_energy(fields, st),
        grouped;
        inflow,
        opening,
    )
    layer === nothing ||
        layer.last_defect == history.last_field_defect ||
        throw(ArgumentError("checkpoint layer and capture field budgets differ"))
    if st._drift_contact !== nothing && !clustered
        _ye_validate_drift_contact(st, s.drift_contact, history, s.last_dt)
    end
    return nothing
end

_ye_capture_receipt_values(::Nothing) = nothing
_ye_capture_receipt_values(value) = ntuple(i -> getfield(value, i), fieldcount(typeof(value)))

function _ye_capture_ledger_values(history::_YeeEMCaptureLedger)
    return map(fieldnames(typeof(history))) do name
        value = getfield(history, name)
        return name === :last_event ? _ye_capture_receipt_values(value) : value
    end
end

function _ye_validate_relativistic_capture_checkpoint(
    s,
    st::YeeElectromagneticPIC{T},
    populations,
    fields,
    layer,
) where {T}
    key = :relativistic_capture_opening
    haskey(s, key) == (st._capture_opening !== nothing) ||
        throw(ArgumentError("checkpoint opening capture witness differs from its particle policy"))
    st._capture_opening === nothing && return nothing
    opening = getproperty(s, key)
    if s.step == 0
        opening === nothing ||
            throw(ArgumentError("unadvanced relativistic Yee capture has an opening witness"))
        return nothing
    end
    opening isa _YeeEMRelativisticCaptureOpening{T} &&
        length(opening.species) == length(populations) &&
        all(i -> isassigned(opening.species, i), eachindex(opening.species)) &&
        all(isfinite, (opening.work, opening.physical)) ||
        throw(ArgumentError("advanced relativistic Yee capture requires a typed opening witness"))
    previous_step = s.step - 1
    previous_time = _fixed_step_replayed_time(s.last_dt, previous_step)
    time, _ = _validated_step_clock(previous_time, previous_step, s.last_dt)
    isequal(previous_time, opening.time) && isequal(time, s.time) && time > previous_time ||
        throw(ArgumentError("checkpoint relativistic capture opening clock differs"))
    (previous_step > 0 || isequal((opening.work, opening.physical), (zero(T), zero(T)))) ||
        throw(ArgumentError("initial relativistic Yee capture has an advanced opening history"))
    before = opening.fields
    _ye_validate_fields(st, before)
    _yl_validate_populations(st, opening.species)
    for (old, new) in zip(opening.species, populations)
        isequal((old.q, old.m), (new.q, new.m)) ||
            throw(ArgumentError("checkpoint relativistic capture changed species factors"))
    end

    arrays = Any[before.E..., before.B...]
    for ps in opening.species
        append!(arrays, _yl_particle_arrays(ps))
    end
    _yee_check_independent_arrays((arrays..., fields.E..., fields.B..., s.last_impulse...))
    for a in arrays
        any(ps -> _mightalias_particle_storage(a, ps), populations) &&
            throw(ArgumentError("checkpoint opening capture storage aliases closing particles"))
    end
    previous_dt = iszero(previous_step) ? zero(T) : s.last_dt
    _ye_validate_relativistic_capture_source(
        st,
        before,
        opening.species,
        opening.capture,
        opening.layer,
        opening.time,
        previous_step,
        previous_dt,
        opening.work,
        opening.physical,
    )
    candidate = _ye_relativistic_capture_candidate(
        st,
        opening.species,
        before,
        opening.capture,
        opening.layer,
        s.last_dt,
        s.time,
        s.step,
    )
    isequal(candidate.fields.E, fields.E) &&
        isequal(candidate.fields.B, fields.B) &&
        isequal(candidate.impulse, s.last_impulse) &&
        candidate.right == s.right_plate_charge || throw(
        ArgumentError(
            "checkpoint relativistic capture fields, current or plate charge differ on replay",
        ),
    )
    for (expected, closing) in zip(candidate.stage.candidates, populations)
        all(
            isequal(a, b) for
            (a, b) in zip(_yl_particle_arrays(expected), _yl_particle_arrays(closing))
        ) || throw(
            ArgumentError("checkpoint relativistic capture closing particles differ on replay"),
        )
    end
    isequal(
            _ye_capture_ledger_values(candidate.history),
            _ye_capture_ledger_values(s.capture_history),
        ) &&
        isequal(
            _ye_capture_receipt_values(candidate.contact),
            _ye_capture_receipt_values(get(s, :drift_contact, nothing)),
        ) &&
        isequal(_ye_capture_receipt_values(candidate.layer), _ye_capture_receipt_values(layer)) &&
        isequal(
            (candidate.work, candidate.defect, candidate.physical),
            (s.last_work, s.last_modified_energy_defect, s.last_physical_energy_change),
        ) || throw(ArgumentError("checkpoint relativistic capture receipts differ on replay"))
    return nothing
end

function _ye_validate_specular_checkpoint(
    s,
    st::YeeElectromagneticPIC{T},
    populations,
    fields,
    layer,
    ::Nothing,
) where {T}
    !haskey(s, :specular_history) ||
        throw(ArgumentError("checkpoint specular history requires the specular wall policy"))
    if _ye_replay_free_drift(st)
        _validate_checkpoint_container(s, (:free_drift_opening,))
        _ye_replay_closed_drift(
            s,
            st,
            populations,
            fields,
            layer,
            s.free_drift_opening,
            _YeeEMDriftOpening{T},
        )
    end
    return nothing
end

function _ye_validate_specular_checkpoint(
    s,
    st::YeeElectromagneticPIC{T},
    populations,
    fields,
    layer,
    ::_YeeEMReflectingWall{C,R},
) where {T,C,R}
    _validate_checkpoint_container(s, (:specular_history,))
    return _ye_replay_closed_drift(s, st, populations, fields, layer, s.specular_history, R)
end

function _ye_replay_closed_drift(
    s,
    st::YeeElectromagneticPIC{T},
    populations,
    fields,
    layer,
    receipt,
    ::Type{R},
) where {T,R}
    if s.step == 0
        receipt === nothing ||
            throw(ArgumentError("unadvanced closed electromagnetic checkpoint has a drift history"))
        return nothing
    end
    receipt isa R || throw(
        ArgumentError("advanced closed electromagnetic checkpoint requires its opening state"),
    )
    time = _fixed_step_replayed_time(s.last_dt, s.step - 1)
    next_time, _ = _validated_step_clock(time, s.step - 1, s.last_dt)
    isequal(receipt.time, time) && isequal(next_time, s.time) && next_time > time ||
        throw(ArgumentError("checkpoint drift clock differs from its fixed schedule"))
    _ye_validate_fields(st, receipt.fields)
    length(receipt.positions) == length(receipt.velocities) == length(populations) &&
        all(i -> isassigned(receipt.positions, i), eachindex(receipt.positions)) &&
        all(i -> isassigned(receipt.velocities, i), eachindex(receipt.velocities)) ||
        throw(ArgumentError("checkpoint opening population storage differs"))

    opening_arrays = Any[receipt.fields.E..., receipt.fields.B...]
    append!(opening_arrays, receipt.positions)
    for velocity in receipt.velocities
        append!(opening_arrays, velocity)
    end
    if receipt isa Union{_YeeEMMultiReflectionReceipt,_YeeEMMixedReflectionReceipt}
        push!(opening_arrays, receipt.contacts, receipt.legs)
    elseif receipt isa Union{
        _YeeEMRelativisticSpecularReceipt,
        _YeeEMRelativisticRestitutionReceipt,
        _YeeEMRelativisticThermalReceipt,
    }
        push!(opening_arrays, receipt.contacts)
    end
    _yee_check_independent_arrays((opening_arrays..., fields.E..., fields.B..., s.last_impulse...))
    for ps in populations, a in opening_arrays
        _mightalias_particle_storage(a, ps) &&
            throw(ArgumentError("checkpoint opening arrays alias closing particles"))
    end
    opening = ParticleSet{1,T}[]
    for (ps, x, v) in zip(populations, receipt.positions, receipt.velocities)
        push!(opening, ParticleSet{1,T}((x,), v, ps.weight, ps.id, ps.tag, ps.q, ps.m))
    end
    _yl_validate_populations(st, opening)
    _ye_admit_rest(st, opening, s.last_dt)
    candidates = _ElectrostaticHostParticle{1,T}[]
    _pic_prepare_species_stages!(candidates, opening)
    closing = YeeFields(st.g)
    impulse = map(a -> similar(a), closing.E)
    factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in opening]
    duration = _exact_rational(s.last_dt)
    # The receipt holds the undamped opening. A layer replays its first
    # half-step into private scratch before the charged drift. `layer` is the
    # validated ledger, present exactly when the destination has a layer.
    damping = layer === nothing ? nothing : _ye_layer_damping_factors(st, s.last_dt)
    before, first_loss = if damping === nothing
        receipt.fields, nothing
    else
        damped = YeeFields(st.g)
        damped, _ye_layer_damp!(damped, receipt.fields, st, damping)
    end
    workspace = YeeChargeWorkspace(st.g)
    contacts = if receipt isa _YeeEMDriftOpening{T}
        _ye_relativistic_free_drift!(
            impulse,
            workspace,
            st,
            before,
            opening,
            candidates,
            factors,
            s.last_dt,
            duration,
        )
    else
        result = _ye_specular_drift!(
            impulse,
            workspace,
            st,
            opening,
            candidates,
            before,
            factors,
            duration,
            s.step,
        )
        recorded =
            receipt isa Union{_YeeEMMultiReflectionReceipt,_YeeEMMixedReflectionReceipt} ?
            (contacts = receipt.contacts, legs = receipt.legs) : receipt.contacts
        isequal(result, recorded) ||
            throw(ArgumentError("checkpoint wall contacts differ on replay"))
        result
    end
    isequal(impulse, s.last_impulse) ||
        throw(ArgumentError("checkpoint drift current differs on replay"))
    if receipt isa _YeeEMRelativisticSpecularReceipt
        isequal(receipt.wall_momentum, _ye_relativistic_wall_momentum(T, contacts)) ||
            throw(ArgumentError("checkpoint relativistic wall momentum differs on replay"))
    elseif receipt isa Union{_YeeEMRelativisticRestitutionReceipt,_YeeEMRelativisticThermalReceipt}
        isequal(receipt.balance, _ye_relativistic_contact_balance(st.c, contacts)) ||
            throw(ArgumentError("checkpoint relativistic contact transfer differs on replay"))
    end
    _yee_candidate_step!(closing, before, st.g, s.last_dt, st.c, impulse)
    transport = nothing
    field_delta = nothing
    if damping !== nothing
        _ye_validate_fields(st, closing)
        # Source work brackets the sourced map, and the final kick gathers from
        # the sourced field, both before the second damping half-step.
        transport = _yee_source_work_rational(before.E, closing.E, impulse, st.g.dx[1])
        _ye_finish_live_kick!(st, candidates, closing, factors, duration / 2)
        losses = map(+, first_loss, _ye_layer_damp!(closing, closing, st, damping))
        oldfield = _yee_layer_energy(receipt.fields, st)
        newfield = _yee_layer_energy(closing, st)
        field_delta = newfield - oldfield
        layer.last_face_loss == losses &&
            layer.last_work == transport &&
            layer.last_defect == field_delta + sum(losses) + transport ||
            throw(ArgumentError("checkpoint layer receipts differ on replay"))
    end
    isequal(closing.E, fields.E) && isequal(closing.B, fields.B) ||
        throw(ArgumentError("checkpoint Yee fields differ on replay"))
    # Without a layer the sourced field is already the stored closing field.
    damping === nothing && _ye_finish_live_kick!(st, candidates, closing, factors, duration / 2)
    for (candidate, ps) in zip(candidates, populations)
        isequal(candidate.x, ps.x) && isequal(candidate.v, ps.v) ||
            throw(ArgumentError("checkpoint closing particles differ on replay"))
    end

    # Work rounding mirrors step!: a layer rounds the exact transport once.
    work = if transport === nothing
        yee_source_work(receipt.fields.E, closing.E, impulse, st.g)
    else
        _from_exact(T, transport)
    end
    defect, physical = if st.relativistic
        delta =
            field_delta === nothing ?
            _yee_layer_energy(closing, st) - _yee_layer_energy(receipt.fields, st) : field_delta
        _ye_relativistic_energy_histories(st, opening, candidates, delta, work)
    else
        oldkinetic = _kinetic_energy_checked(opening, T, Val(false))
        newkinetic = kinetic_energy(candidates)
        all(isfinite, (oldkinetic, newkinetic, work)) ||
            throw(ArgumentError("checkpoint work/kinetic diagnostics must round finite"))
        Q = _exact_rational
        defect = _from_exact(T, Q(newkinetic) - Q(oldkinetic) - Q(work))
        physical = _from_exact(
            T,
            _ye_physical_energy(st, candidates, closing) -
            _ye_physical_energy(st, opening, receipt.fields),
        )
        (defect, physical)
    end
    expected = (s.last_work, s.last_modified_energy_defect, s.last_physical_energy_change)
    isequal((work, defect, physical), expected) ||
        throw(ArgumentError("checkpoint energy histories differ on replay"))
    return nothing
end

function _validate_checkpoint_state(s, st::YeeElectromagneticPIC{T}) where {T}
    _validate_checkpoint_container(s, (:integrator, :schema_version))
    s.integrator === :yee_electromagnetic_pic && s.schema_version === _ye_checkpoint_schema(st) ||
        throw(ArgumentError("unsupported Yee electromagnetic checkpoint integrator or schema"))
    _validate_checkpoint_container(s, _YE_CHECKPOINT_FIELDS)
    _ye_validate_checkpoint_configuration(s, st)
    s.initialized === true && s.phase === :ready || throw(
        ArgumentError("Yee electromagnetic checkpoint must be an initialized completed boundary"),
    )
    s.time isa T &&
        s.step isa Int &&
        s.last_dt isa T &&
        s.last_work isa T &&
        s.last_modified_energy_defect isa T &&
        s.last_physical_energy_change isa T ||
        throw(ArgumentError("checkpoint clock and diagnostics must have destination precision"))
    # Re-derive the owner bound from immutable grid/c, not a saved cache.
    _ye_validate_phase_values(
        s.initialized,
        s.time,
        s.step,
        s.last_dt,
        s.last_work,
        s.last_modified_energy_defect,
        s.last_physical_energy_change,
        s.last_impulse,
        st.g,
        _yee_cfl(st.g, st.c),
    )
    populations = _yl_checkpoint_populations(s, T)
    _yl_validate_populations(st, populations)
    fields = _yee_closed_checkpoint_arrays(s, st, populations)
    _ye_validate_fields(st, fields)
    layer = _ye_validate_layer_checkpoint(s, st, fields)
    _ye_validate_capture_checkpoint(s, st, populations, layer, fields)
    _ye_validate_relativistic_capture_checkpoint(s, st, populations, fields, layer)
    haskey(s, :free_drift_opening) == _ye_replay_free_drift(st) ||
        throw(ArgumentError("checkpoint event-free opening differs from its layer policy"))
    _ye_validate_specular_checkpoint(s, st, populations, fields, layer, st._specular)
    return nothing
end

function _ye_checkpoint_state(st::YeeElectromagneticPIC{T}, species, layout) where {T}
    populations = _yl_species(species)
    _yl_validate_populations(st, populations)
    _ye_validate_phase(st)
    st.initialized[] ||
        throw(ArgumentError("Yee electromagnetic checkpoints require initialized state"))
    _yl_validate_bound(st, populations)
    _ye_validate_fields(st, st.fields)
    plate, current, event = _ye_checkpoint_boundary_policies(st)
    config = (
        integrator = :yee_electromagnetic_pic,
        schema_version = _ye_checkpoint_schema(st),
        D = 1,
        T = T,
        ncell = st.g.n,
        L = st.g.L,
        dx = st.g.dx,
        periodic = st.g.periodic,
        shape = st.shape,
        shape_width_type = typeof(st.shape.half_width),
        shape_width_bits = _yl_checkpoint_bits(st.shape.half_width),
        background_charge = st.background_charge,
        background_charge_type = typeof(st.background_charge),
        background_charge_bits = _yl_checkpoint_bits(st.background_charge),
        left_plate_charge = st.left_plate_charge,
        left_plate_charge_type = typeof(st.left_plate_charge),
        left_plate_charge_bits = _yl_checkpoint_bits(st.left_plate_charge),
        c = st.c,
        c_type = typeof(st.c),
        c_bits = _yl_checkpoint_bits(st.c),
        gauss_policy = :original_source_exact_rounded,
        plate_policy = plate,
        gather_policy = :matched_cloud_edge_nodal,
        current_policy = current,
        pec_policy = :stored_zero_tangent_E_Bx,
        event_policy = event,
        integrator_policy = _ye_checkpoint_integrator_policy(st),
        velocity_phase = :synchronized,
        field_phase = :synchronized,
        timestep_policy = :fixed_after_first_success,
        arithmetic_policy = :nearest_gradual,
        force_policy = _ye_checkpoint_force_policy(st),
        force_policy_version = 1,
        gather_policy_version = _YE_CHECKPOINT_POLICY_VERSION,
        current_policy_version = _YE_CHECKPOINT_POLICY_VERSION,
        pec_policy_version = _YE_CHECKPOINT_POLICY_VERSION,
        event_policy_version = _YE_CHECKPOINT_POLICY_VERSION,
        integrator_policy_version = _YE_CHECKPOINT_POLICY_VERSION,
        arithmetic_policy_version = _YE_CHECKPOINT_POLICY_VERSION,
        particle_layout = layout,
        species = [_checkpoint_particle_state(ps) for ps in populations],
        fields = _yl_checkpoint_fields(st),
        initialized = true,
        phase = :ready,
        time = st.time[],
        step = st.step[],
        last_dt = st.last_dt[],
        right_plate_charge = st.right_plate_charge[],
        last_impulse = st.last_impulse,
        last_work = st.last_work[],
        last_modified_energy_defect = st.last_modified_energy_defect[],
        last_physical_energy_change = st.last_physical_energy_change[],
    )
    layer = st._layer
    ledger = nothing
    if layer !== nothing
        ledger = layer.ledger[]
        _ye_validate_layer_ledger(
            st,
            ledger,
            _yee_layer_energy(st.fields, st),
            st.time[],
            st.step[],
            st.last_dt[],
            st.last_work[],
        )
        config = merge(
            config,
            (
                layer = _ye_layer_checkpoint_config(layer),
                layer_history = _ye_layer_checkpoint_history(ledger),
            ),
        )
    end
    if st._capture !== nothing
        config = merge(config, (; capture_history = deepcopy(st._capture[])))
        if st._drift_contact !== nothing
            config = merge(config, (; drift_contact = deepcopy(st._drift_contact[])))
        end
        if _ye_clustered_capture(st)
            config = merge(config, (; max_drift_captures = st.max_drift_captures))
        end
        if st._inflow !== nothing
            config = merge(config, (; inflow_history = deepcopy(st._inflow[])))
        end
        source = st._inflow_source
        if source !== nothing
            configured = deepcopy(_ye_checkpoint_inflow_configuration(source))
            if source isa _YeeEMScheduledInflow
                opening = _ye_checkpoint_inflow_opening(source, st.step[], st.last_dt[])
                config = merge(
                    config,
                    (scheduled_inflow = configured, scheduled_opening_schedule = opening),
                )
            else
                config = merge(config, (thermal_inflow = configured,))
                if _ye_thermal_opening_evidence(source)
                    opening = _ye_checkpoint_inflow_opening(source, st.step[], st.last_dt[])
                    config = merge(config, (thermal_opening_schedule = opening,))
                end
            end
        end
        _ye_validate_capture_checkpoint(config, st, populations, ledger, st.fields)
    end
    if _ye_replay_free_drift(st)
        config = merge(config, (free_drift_opening = deepcopy(layer.free_opening[]),))
    end
    if st._capture_opening !== nothing
        config = merge(config, (relativistic_capture_opening = deepcopy(st._capture_opening[]),))
    end
    if st._specular !== nothing
        config = merge(config, (specular_history = deepcopy(st._specular.history[]),))
        restitution = _ye_restitution_coefficients(st)
        restitution === nothing || (config = merge(config, (normal_restitution = restitution,)))
        mixed = _ye_mixed_reflection(st)
        if _ye_multi_reflection(st) || mixed !== nothing
            config = merge(config, (max_wall_contacts = st._specular.max_contacts,))
        end
        if mixed !== nothing
            config = merge(config, (mixed_wall = _ye_mixed_wall_checkpoint_configuration(mixed),))
        end
    end
    return config
end

_checkpoint_state(st::YeeElectromagneticPIC, ps::ParticleSet) =
    _ye_checkpoint_state(st, ps, :scalar)
_checkpoint_state(st::YeeElectromagneticPIC, species::AbstractVector) =
    _ye_checkpoint_state(st, species, :collection)

_ye_saved_specular_history(s, ::Nothing) = nothing
function _ye_saved_specular_history(s, ::_YeeEMReflectingWall{C,R}) where {C,R}
    return s.specular_history::Union{Nothing,R}
end

function _ye_restore_checkpoint!(st::YeeElectromagneticPIC, species, s, layout)
    _ye_capture_vectors(st, _yl_species(species))
    populations, saved, stage = _yee_closed_checkpoint_restore_data(st, species, s, layout)
    layer = st._layer
    ledger = layer === nothing ? nothing : _ye_read_layer_ledger(saved.layer_history)
    wall = st._specular
    specular = _ye_saved_specular_history(saved, wall)
    free_opening = _ye_replay_free_drift(st) ? saved.free_drift_opening : nothing
    _yee_closed_restore_checkpoint_values!(st, populations, saved, stage)
    st.last_modified_energy_defect[] = saved.last_modified_energy_defect
    st.last_physical_energy_change[] = saved.last_physical_energy_change
    if layer !== nothing
        layer.ledger[] = ledger
        layer.free_opening[] = free_opening
    end
    st._capture === nothing || (st._capture[] = saved.capture_history)
    st._capture_opening === nothing || (st._capture_opening[] = saved.relativistic_capture_opening)
    st._drift_contact === nothing || (st._drift_contact[] = saved.drift_contact)
    st._inflow === nothing || (st._inflow[] = saved.inflow_history)
    wall === nothing || (wall.history[] = specular)
    return st
end

_restore_checkpoint_state!(st::YeeElectromagneticPIC, ps::ParticleSet, s) =
    _ye_restore_checkpoint!(st, ps, s, :scalar)
_restore_checkpoint_state!(st::YeeElectromagneticPIC, species::AbstractVector, s) =
    _ye_restore_checkpoint!(st, species, s, :collection)

function save_checkpoint(path::AbstractString, st::YeeElectromagneticPIC, species)
    return _save_checkpoint(path, st, _checkpoint_state(st, species))
end

function load_checkpoint!(st::YeeElectromagneticPIC, species, path::AbstractString)
    return _restore_checkpoint_state!(st, species, deserialize(path))
end

"""Verify the archive checksum and restore completed electromagnetic PIC state."""
function load_archive!(st::YeeElectromagneticPIC, species, path::AbstractString)
    return _restore_checkpoint_state!(st, species, load_run(path).state)
end

function _ye_archive_boundary(st::YeeElectromagneticPIC)
    if st.relativistic
        if st._capture_opening !== nothing
            policy =
                st._drift_contact === nothing ? "PEC with relativistic terminal capture" :
                "PEC with relativistic single-event drift capture"
            return st._layer === nothing ? policy : policy * " with transverse conductive layer"
        end
        if st._specular === nothing
            policy = "closed PEC with event-free relativistic particles"
            return st._layer === nothing ? policy : policy * " with transverse conductive layer"
        end
        walls = if _ye_mixed_reflection(st) !== nothing
            "closed PEC with relativistic Maxwell–Jüttner wall emission"
        elseif _ye_restitution_coefficients(st) !== nothing
            "closed PEC with relativistic stationary passive restitution"
        else
            "closed PEC with relativistic stationary specular particle walls"
        end
        return st._layer === nothing ? walls : walls * " with transverse conductive layer"
    end
    if st._specular === nothing
        st._inflow_source isa _YeeEMScheduledInflow &&
            return "PEC with scheduled plasma inflow and capture"
        return st._inflow === nothing ? "closed PEC" : "PEC with plasma inflow and capture"
    end
    walls = if _ye_sheath_mixed(st)
        "closed PEC with prescribed thin-sheath thermal particle walls"
    elseif _ye_drifting_thermal_mixed(st)
        "closed PEC with tangentially drifting thermal particle reservoirs"
    elseif _ye_rough_mixed(st)
        "closed PEC with independent stationary plate laws and tangential restitution"
    elseif _ye_mixed_reflection(st) !== nothing
        "closed PEC with independent stationary plate laws"
    elseif _ye_restitution_coefficients(st) !== nothing
        _ye_multi_reflection(st) ?
        "closed PEC with bounded multi-contact stationary restitution" :
        "closed PEC with stationary passive restitution"
    else
        _ye_multi_reflection(st) ?
        "closed PEC with bounded multi-contact stationary specular walls" :
        "closed PEC with stationary specular particle walls"
    end
    return st._layer === nothing ? walls : walls * " with transverse conductive layer"
end

function archive_run(
    path::AbstractString,
    st::YeeElectromagneticPIC,
    species;
    boundary_desc::AbstractString = _ye_archive_boundary(st),
    kwargs...,
)
    return _archive_run(
        path,
        st,
        _checkpoint_state(st, species);
        boundary_desc = boundary_desc,
        kwargs...,
    )
end
