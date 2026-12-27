const _AYHYM_CHECKPOINT_FIELDS = (:integrator, :schema_version, :policy, :configuration, :phase)
const _AYHYM_TRIAL_POLICY = :one_coupled_evaluation_per_iteration_v1
const _AYHYM_COMMON_PHASE_FIELDS =
    (:time, :step, :magnetic, :electric, :ions, :paths, :current, :receipt)
const _AYHYM_CHECKPOINT_POLICY = :periodic_prescribed_density_latest_transition_v1
const _AYHYM_PATH_CHECKPOINT_POLICY = :periodic_path_density_latest_transition_v1
# Shift the existing material/thermal schema without changing either branch's
# legacy layout. Schemas 59 and 60 remain the original ideal local-ion cases.
const _AYHYM_LOCAL_ION_MATERIAL_SCHEMA_OFFSET = 128
# Named ion species change the friction and add their record to any path-density layout.
const _AYHYM_ION_SPECIES_SCHEMA_OFFSET = 256
const _AYHYM_REGRID_CHECKPOINT_FIELDS =
    (_AYHYM_CHECKPOINT_FIELDS..., :origin, :meshes, :mesh_work, :last_regrid)
const _AYHYM_REGRID_REPORT_FIELDS = (
    :time,
    :step,
    :before_refinements,
    :after_refinements,
    :magnetic_energy_before,
    :magnetic_energy_after,
    :mesh_work,
)
const _AYHYM_REGRID_CHECKPOINT_POLICY = :periodic_completed_remesh_v1

_ayhym_named_species(density) = nothing
_ayhym_named_species(density::AdaptiveYeePathIonDensity) = density.species
function _ayhym_species_format((schema, policy), density)
    _ayhym_named_species(density) === nothing && return schema, policy
    return schema + _AYHYM_ION_SPECIES_SCHEMA_OFFSET, :periodic_path_density_ion_species_v1
end

function _ayhym_checkpoint_format(
    operator,
    density,
    heating::Bool,
    diffusion,
    external_heat,
    electron_pressure = nothing;
    adiabatic::Bool = false,
    conduction::Union{Nothing,_AYHYMAdiabaticConduction} = nothing,
    ion_substeps = nothing,
)
    if ion_substeps !== nothing
        schema, policy = _ayhym_checkpoint_format(
            operator,
            density,
            heating,
            diffusion,
            external_heat,
            electron_pressure;
            adiabatic,
            conduction,
        )
        policy === _AYHYM_PATH_CHECKPOINT_POLICY &&
            return (59, :periodic_path_density_local_ion_intervals_v1)
        return (
            schema + _AYHYM_LOCAL_ION_MATERIAL_SCHEMA_OFFSET,
            :periodic_path_density_local_ion_material_intervals_v2,
        )
    end
    if adiabatic
        conduction === nothing || return (57, :periodic_adiabatic_tracer_conduction_v2)
        operator._resistivity === nothing || return (55, :periodic_adiabatic_tracer_joule_heat_v2)
        return external_heat === nothing ? (51, :periodic_adiabatic_tracer_path_density_v2) :
               (53, :periodic_adiabatic_tracer_external_heat_v2)
    end
    electron_pressure === nothing || return (37, :periodic_barotropic_path_density_v1)
    if _ayhym_diffusivity(diffusion) isa _AYHYMLimitedHeatLaw
        return density isa AdaptiveYeePathIonDensity ?
               (62, :periodic_reconstructed_electron_heat_path_density_v1) :
               (61, :periodic_reconstructed_electron_heat_prescribed_density_v1)
    end
    if external_heat isa _AYHYMExternalHeatSchedule
        return density isa AdaptiveYeePathIonDensity ?
               (49, :periodic_scheduled_electron_heat_path_density_v2) :
               (48, :periodic_scheduled_electron_heat_prescribed_density_v2)
    end
    if diffusion !== nothing && diffusion.substeps !== nothing
        return density isa AdaptiveYeePathIonDensity ?
               (46, :periodic_subcycled_electron_diffusion_path_density_v2) :
               (45, :periodic_subcycled_electron_diffusion_prescribed_density_v2)
    end
    diffusivity = _ayhym_diffusivity(diffusion)
    if diffusivity isa _AYHYMAlignedHeatLaw
        if diffusivity.parallel_diffusivity isa _AYHYMHeatSpitzer
            return density isa AdaptiveYeePathIonDensity ?
                   (43, :periodic_aligned_spitzer_electron_diffusion_path_density_v2) :
                   (42, :periodic_aligned_spitzer_electron_diffusion_prescribed_density_v2)
        end
        return density isa AdaptiveYeePathIonDensity ?
               (40, :periodic_aligned_electron_diffusion_path_density_v2) :
               (39, :periodic_aligned_electron_diffusion_prescribed_density_v2)
    end
    if external_heat !== nothing
        if external_heat.envelope !== nothing
            return density isa AdaptiveYeePathIonDensity ?
                   (35, :periodic_pulsed_electron_heat_path_density_v2) :
                   (34, :periodic_pulsed_electron_heat_prescribed_density_v2)
        end
        return density isa AdaptiveYeePathIonDensity ?
               (32, :periodic_external_electron_heat_path_density_v2) :
               (31, :periodic_external_electron_heat_prescribed_density_v2)
    end
    if diffusivity isa _AYHYMHeatTensor
        return density isa AdaptiveYeePathIonDensity ?
               (29, :periodic_tensor_electron_diffusion_path_density_v2) :
               (28, :periodic_tensor_electron_diffusion_prescribed_density_v2)
    end
    if diffusivity isa _AYHYMHeatSpitzer
        if diffusivity.interpolate_face_temperature
            return density isa AdaptiveYeePathIonDensity ?
                   (26, :periodic_spitzer_face_temperature_path_density_v2) :
                   (25, :periodic_spitzer_face_temperature_prescribed_density_v2)
        end
        return density isa AdaptiveYeePathIonDensity ?
               (23, :periodic_spitzer_electron_diffusion_path_density_v2) :
               (22, :periodic_spitzer_electron_diffusion_prescribed_density_v2)
    end
    if diffusion !== nothing && diffusion.flux_cap !== nothing
        return density isa AdaptiveYeePathIonDensity ?
               (20, :periodic_limited_electron_diffusion_path_density_v2) :
               (19, :periodic_limited_electron_diffusion_prescribed_density_v2)
    end
    if diffusion !== nothing && operator._resistivity === nothing
        return density isa AdaptiveYeePathIonDensity ?
               (17, :periodic_passive_electron_diffusion_path_density_v2) :
               (16, :periodic_passive_electron_diffusion_prescribed_density_v2)
    end
    if diffusivity isa _AYHYMHeatRegions
        return density isa AdaptiveYeePathIonDensity ?
               (14, :periodic_regional_electron_diffusion_path_density_v2) :
               (13, :periodic_regional_electron_diffusion_prescribed_density_v2)
    end
    if diffusion !== nothing
        return density isa AdaptiveYeePathIonDensity ?
               (11, :periodic_electron_diffusion_path_density_v2) :
               (10, :periodic_electron_diffusion_prescribed_density_v2)
    end
    if heating
        return density isa AdaptiveYeePathIonDensity ? (8, :periodic_joule_heat_path_density_v1) :
               (7, :periodic_joule_heat_prescribed_density_v1)
    end
    if operator._resistivity !== nothing
        return density isa AdaptiveYeePathIonDensity ? (5, :periodic_resistive_path_density_v1) :
               (4, :periodic_resistive_prescribed_density_v1)
    end
    if density isa AdaptiveYeePathIonDensity
        return (2, _AYHYM_PATH_CHECKPOINT_POLICY)
    end
    return (1, _AYHYM_CHECKPOINT_POLICY)
end

function _ayhym_regrid_format(
    operator,
    heating::Bool,
    diffusion,
    external_heat,
    pressure = nothing;
    adiabatic::Bool = false,
    conduction::Union{Nothing,_AYHYMAdiabaticConduction} = nothing,
    ion_substeps = nothing,
)
    if ion_substeps !== nothing
        schema, policy = _ayhym_regrid_format(
            operator,
            heating,
            diffusion,
            external_heat,
            pressure;
            adiabatic,
            conduction,
        )
        policy === _AYHYM_REGRID_CHECKPOINT_POLICY &&
            return (60, :periodic_local_ion_intervals_completed_remesh_v1)
        return (
            schema + _AYHYM_LOCAL_ION_MATERIAL_SCHEMA_OFFSET,
            :periodic_local_ion_material_intervals_completed_remesh_v2,
        )
    end
    if adiabatic
        conduction === nothing ||
            return (58, :periodic_adiabatic_tracer_conduction_completed_remesh_v2)
        operator._resistivity === nothing ||
            return (56, :periodic_adiabatic_tracer_joule_heat_completed_remesh_v2)
        return external_heat === nothing ? (52, :periodic_adiabatic_tracer_completed_remesh_v2) :
               (54, :periodic_adiabatic_tracer_external_heat_completed_remesh_v2)
    end
    pressure === nothing || return (38, :periodic_barotropic_completed_remesh_v1)
    _ayhym_diffusivity(diffusion) isa _AYHYMLimitedHeatLaw &&
        return (63, :periodic_reconstructed_electron_heat_completed_remesh_v1)
    external_heat isa _AYHYMExternalHeatSchedule &&
        return (50, :periodic_scheduled_electron_heat_completed_remesh_v2)
    if diffusion !== nothing && diffusion.substeps !== nothing
        return (47, :periodic_subcycled_electron_diffusion_completed_remesh_v2)
    end
    diffusivity = _ayhym_diffusivity(diffusion)
    if diffusivity isa _AYHYMAlignedHeatLaw
        return diffusivity.parallel_diffusivity isa _AYHYMHeatSpitzer ?
               (44, :periodic_aligned_spitzer_electron_diffusion_completed_remesh_v2) :
               (41, :periodic_aligned_electron_diffusion_completed_remesh_v2)
    end
    if external_heat !== nothing
        return external_heat.envelope === nothing ?
               (33, :periodic_external_electron_heat_completed_remesh_v2) :
               (36, :periodic_pulsed_electron_heat_completed_remesh_v2)
    end
    if diffusivity isa _AYHYMHeatTensor
        return (30, :periodic_tensor_electron_diffusion_completed_remesh_v2)
    end
    if diffusivity isa _AYHYMHeatSpitzer
        return diffusivity.interpolate_face_temperature ?
               (27, :periodic_spitzer_face_temperature_completed_remesh_v2) :
               (24, :periodic_spitzer_electron_diffusion_completed_remesh_v2)
    end
    if diffusion !== nothing && diffusion.flux_cap !== nothing
        return (21, :periodic_limited_electron_diffusion_completed_remesh_v2)
    end
    if diffusion !== nothing && operator._resistivity === nothing
        return (18, :periodic_passive_electron_diffusion_completed_remesh_v2)
    end
    if diffusivity isa _AYHYMHeatRegions
        return (15, :periodic_regional_electron_diffusion_completed_remesh_v2)
    end
    diffusion === nothing || return (12, :periodic_electron_diffusion_completed_remesh_v2)
    heating && return (9, :periodic_joule_heat_completed_remesh_v1)
    return operator._resistivity === nothing ? (3, _AYHYM_REGRID_CHECKPOINT_POLICY) :
           (6, :periodic_resistive_completed_remesh_v1)
end

function _ayhym_configuration(
    operator::AdaptiveYeeHallInduction{T},
    coupling,
    density,
    dt,
    controls;
    heating::Bool = false,
    diffusion::Union{Nothing,_AYHYMHeatDiffusion} = nothing,
    external_heat::Union{Nothing,_AYHYMExternalHeat} = nothing,
    electron_pressure::Union{Nothing,_CompositeQ} = nothing,
    adiabatic::Bool = false,
    conduction::Union{Nothing,_AYHYMAdiabaticConduction} = nothing,
) where {T}
    topology = operator.topology
    geometry = (;
        coupled_trial_policy = _AYHYM_TRIAL_POLICY,
        T,
        topology.nbase,
        lengths = topology.L,
        topology.periodic_axes,
        topology.addresses,
        refinements = coupling.mesh.refinements,
        dt,
        # Restore replays the last step, whose bits depend on the solver of the orbits.
        ion_orbit_policy = :midpoint_broyden_v1,
    )
    geometry = _ayt_geometry_record(geometry, topology)
    configuration = if density isa AdaptiveYeePathIonDensity
        (; geometry..., background_charge_density = density.background, controls)
    else
        (; geometry..., ion_charge_density = density, controls)
    end
    species = _ayhym_named_species(density)
    if species !== nothing
        configuration = (; configuration..., ion_species = _ayhy_species_record(species))
    end
    ion_substeps = get(controls, :ion_substeps, nothing)
    if ion_substeps !== nothing
        schedule = _ayhy_local_ion_schedule(coupling, dt, ion_substeps)
        configuration = (; configuration..., ion_subcycle_schedule = schedule)
    end
    resistivity = operator._resistivity
    resistivity === nothing || (configuration = (; configuration..., resistivity))
    electron_pressure === nothing || (configuration = (; configuration..., electron_pressure))
    if adiabatic
        configuration = (;
            configuration...,
            electron_adiabatic_policy = :gamma2_centered_specific_whitney_tracer_v1,
        )
        if resistivity !== nothing
            configuration = (;
                configuration...,
                electron_adiabatic_heat_policy = :post_step_whitney_joule_external_projection_v1,
            )
        elseif external_heat !== nothing
            configuration = (;
                configuration...,
                electron_adiabatic_heat_policy = :post_step_whitney_energy_projection_v1,
            )
        end
    end
    if conduction !== nothing
        configuration = (;
            configuration...,
            electron_adiabatic_conductivity = conduction.coefficient,
            electron_adiabatic_conduction_policy = :paired_whitney_temperature_v1,
        )
    end
    if external_heat isa _AYHYMExternalHeatSchedule
        configuration = (;
            configuration...,
            electron_external_heat_policy = :scheduled_base_cell_power_density_v1,
            electron_heat_sources = map(_ayhym_heat_source_record, external_heat.sources),
        )
    elseif external_heat !== nothing
        configuration = (;
            configuration...,
            electron_external_heat_policy = :fixed_base_cell_power_density_v1,
            electron_heat_power_density = external_heat.power_density,
        )
        envelope = external_heat.envelope
        if envelope !== nothing
            configuration = (;
                configuration...,
                electron_heat_envelope = (
                    times = Tuple(envelope.times),
                    gains = Tuple(envelope.gains),
                ),
            )
        end
    end
    if diffusion !== nothing
        diffusivity = _ayhym_diffusivity(diffusion)
        policy = if diffusivity isa _AYHYMAlignedHeatLaw
            if diffusivity.parallel_diffusivity isa _AYHYMHeatSpitzer
                resistivity === nothing ? :leaf_aligned_spitzer_diffusion_v1 :
                :leaf_joule_work_and_aligned_spitzer_diffusion_v1
            else
                resistivity === nothing ? :leaf_aligned_diffusion_v1 :
                :leaf_joule_work_and_aligned_diffusion_v1
            end
        elseif diffusivity isa _AYHYMLimitedHeatLaw
            resistivity === nothing ? :leaf_reconstructed_diffusion_v1 :
            :leaf_joule_work_and_reconstructed_diffusion_v1
        elseif diffusivity isa _AYHYMHeatTensor
            resistivity === nothing ? :leaf_tensor_diffusion_v1 :
            :leaf_joule_work_and_tensor_diffusion_v1
        elseif diffusivity isa _AYHYMHeatSpitzer
            resistivity === nothing ? :leaf_spitzer_diffusion_v1 :
            :leaf_joule_work_and_spitzer_diffusion_v1
        else
            resistivity === nothing ? :leaf_diffusion_v1 : :leaf_joule_work_and_diffusion_v1
        end
        configuration = (;
            configuration...,
            electron_heat_policy = policy,
            electron_diffusivity = _ayhym_diffusivity_record(diffusivity),
        )
        cap = diffusion.flux_cap
        cap === nothing || (configuration = (; configuration..., electron_heat_flux_cap = cap))
        schedule = diffusion.substeps
        schedule === nothing && return configuration
        return (; configuration..., electron_diffusion_substeps = schedule.policy)
    end
    heating || return configuration
    policy = resistivity === nothing ? :leaf_external_heat_v1 : :leaf_joule_work_v1
    return (; configuration..., electron_heat_policy = policy)
end

function _ayhym_configuration(context::_AdaptiveYeeHybridContext, dt, controls)
    return _ayhym_configuration(
        context.operator,
        context.coupling,
        context.density,
        dt,
        controls;
        heating = context.phase.electron_heat !== nothing,
        diffusion = context.diffusion,
        external_heat = context.external_heat,
        electron_pressure = _ayhy_pressure_setting(context.pressure),
        adiabatic = _ayhym_adiabatic(context),
        conduction = context.adiabatic_conduction,
    )
end

_ayhym_adiabatic(context) = context.phase.electron_adiabatic !== nothing

_ayhym_checkpoint_phase(state) = (; _ayhym_phase_data(state)..., state.previous)

function _ayhym_fixed_checkpoint(context, dt, controls)
    layout = _ayhym_checkpoint_format(
        context.operator,
        context.density,
        context.phase.electron_heat !== nothing,
        context.diffusion,
        context.external_heat,
        _ayhy_pressure_setting(context.pressure);
        adiabatic = _ayhym_adiabatic(context),
        conduction = context.adiabatic_conduction,
        ion_substeps = get(controls, :ion_substeps, nothing),
    )
    schema_version, policy = _ayhym_species_format(layout, context.density)
    return (
        integrator = :adaptive_yee_hybrid_pic,
        schema_version = schema_version,
        policy = policy,
        configuration = _ayhym_configuration(context, dt, controls),
        phase = _ayhym_checkpoint_phase(context.phase),
    )
end

function _ayhym_checkpoint_snapshot(model)
    context = model._state[]
    remesh = context.remesh
    if remesh === nothing
        return deepcopy(_ayhym_fixed_checkpoint(context, model.dt, model._controls))
    end
    layout = _ayhym_regrid_format(
        context.operator,
        context.phase.electron_heat !== nothing,
        context.diffusion,
        context.external_heat,
        context.pressure;
        adiabatic = _ayhym_adiabatic(context),
        conduction = context.adiabatic_conduction,
        ion_substeps = get(model._controls, :ion_substeps, nothing),
    )
    schema_version, policy = _ayhym_species_format(layout, context.density)
    snapshot = (
        integrator = :adaptive_yee_hybrid_pic,
        schema_version = schema_version,
        policy = policy,
        configuration = _ayhym_configuration(context, model.dt, model._controls),
        phase = _ayhym_checkpoint_phase(context.phase),
        origin = remesh.origin,
        meshes = remesh.meshes,
        mesh_work = remesh.mesh_work,
        last_regrid = _ayhym_regrid_report(remesh.last),
    )
    if _ayhym_pressure_receipt(context.phase) !== nothing
        pressure_mesh_work = remesh.pressure_mesh_work
        pressure_mesh_work === nothing &&
            throw(ArgumentError("adaptive Yee checkpoint lacks electron pressure mesh work"))
        snapshot = (; snapshot..., pressure_mesh_work)
    end
    return deepcopy(snapshot)
end

function _checkpoint_state(model::AdaptiveYeeHybridPIC)
    _ayhym_acquire(model)
    try
        return _ayhym_checkpoint_snapshot(model)
    finally
        _ayhym_release(model)
    end
end

function _ayhym_checkpoint_density(phase, policy::AdaptiveYeePathIonDensity, topology)
    density = phase.ion_charge_density
    charge = phase.live_leaf_charge
    volumes = topology.cell_volumes
    density isa Vector{_CompositeQ} &&
        charge isa Vector{_CompositeQ} &&
        length(density) == length(charge) == length(volumes) &&
        all(isfinite, density) &&
        all(isfinite, charge) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint path density storage differs"))
    background = policy.background
    for i in eachindex(volumes)
        density[i] > 0 && density[i] == background[i] + charge[i] / volumes[i] ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint path density is inconsistent"))
    end
    sum(charge) == sum(phase.current.charge_before) == sum(phase.current.charge_after) || throw(
        ArgumentError("adaptive Yee hybrid checkpoint path charge disagrees with its deposit"),
    )
    return nothing
end

function _ayhym_checkpoint_heat(
    heat,
    count,
    joule_work,
    stationary,
    transfer,
    external_heat,
    dt,
    step,
)
    heat isa _AYHYMElectronHeat &&
        length(heat.energy) == length(heat.deposited) == count &&
        all(q -> isfinite(q) && q >= 0, heat.energy) &&
        all(q -> isfinite(q) && q >= 0, heat.deposited) &&
        sum(heat.deposited; init = zero(_CompositeQ)) == joule_work ||
        throw(ArgumentError("adaptive Yee checkpoint contains invalid electron heat"))
    previous = heat.previous
    if stationary
        previous === nothing &&
            all(iszero, heat.deposited) &&
            (transfer === nothing || all(iszero, transfer)) ||
            throw(ArgumentError("adaptive Yee stationary electron heat has a physical debit"))
    else
        previous isa Vector{_CompositeQ} &&
            length(previous) == count &&
            all(q -> isfinite(q) && q >= 0, previous) ||
            throw(ArgumentError("adaptive Yee checkpoint preceding electron heat differs"))
        updated = map(+, previous, heat.deposited)
        _ayhym_add_external_heat!(updated, external_heat, dt, step)
        transfer === nothing || map!(+, updated, updated, transfer)
        updated == heat.energy ||
            throw(ArgumentError("adaptive Yee checkpoint electron heat balance differs"))
    end
    return nothing
end

function _ayhym_checkpoint_ion_substeps(phase, coupling, dt::T, cap) where {T}
    steps = phase.ion_substeps
    schedule = _ayhy_local_ion_schedule(coupling, dt, cap)
    steps isa _AYHYLocalIonSteps{T} &&
        length(steps.counts) == length(phase.ions) &&
        length(steps.durations) == length(phase.paths) &&
        all(n -> 1 <= n <= schedule.ticks, steps.counts) &&
        sum(Int128, steps.counts; init = Int128(0)) == length(phase.paths) ||
        throw(ArgumentError("adaptive Yee checkpoint local ion segment inventory differs"))
    if phase.receipt === nothing
        all(isone, steps.counts) && all(iszero, steps.durations) || throw(
            ArgumentError(
                "adaptive Yee checkpoint stationary local ion steps have physical intervals",
            ),
        )
        return nothing
    end
    factor = schedule.ticks / _exact_rational(dt)
    index = 0
    for count in steps.counts
        cursor = 0
        for _ = 1:count
            index += 1
            duration = steps.durations[index]
            isfinite(duration) && duration > 0 ||
                throw(ArgumentError("adaptive Yee checkpoint local ion duration is invalid"))
            width = factor * _exact_rational(duration)
            isinteger(width) && 1 <= width <= schedule.ticks || throw(
                ArgumentError("adaptive Yee checkpoint local ion interval is off its dyadic clock"),
            )
            ticks = Int(width)
            ispow2(ticks) && iszero(rem(cursor, ticks)) && cursor <= schedule.ticks - ticks ||
                throw(ArgumentError("adaptive Yee checkpoint local ion interval is misaligned"))
            cursor += ticks
        end
        cursor == schedule.ticks || throw(
            ArgumentError(
                "adaptive Yee checkpoint local ion intervals do not cover the macro step",
            ),
        )
    end
    return nothing
end

function _ayhym_checkpoint_validate_storage(
    phase,
    operator::AdaptiveYeeHallInduction{T},
    coupling,
    density,
    dt;
    remesh::Bool = false,
    heating::Bool = false,
    diffusion = nothing,
    external_heat = nothing,
    electron_pressure = nothing,
    adiabatic::Bool = false,
    conduction::Union{Nothing,_AYHYMAdiabaticConduction} = nothing,
    ion_substeps = nothing,
) where {T}
    fields = _AYHYM_COMMON_PHASE_FIELDS
    ion_substeps === nothing || (fields = (fields..., :ion_substeps))
    if density isa AdaptiveYeePathIonDensity
        fields = (fields..., :ion_charge_density, :live_leaf_charge)
    end
    resistive = operator._resistivity !== nothing
    heating &&
        !resistive &&
        diffusion === nothing &&
        external_heat === nothing &&
        throw(
            ArgumentError(
                "adaptive Yee checkpoint electron heat requires resistivity, diffusion or external power",
            ),
        )
    resistive && (fields = (fields..., :ohmic))
    exchanging = resistive && _ayhym_named_species(density) !== nothing
    exchanging && (fields = (fields..., :ion_exchange))
    heating && (fields = (fields..., :electron_heat))
    if diffusion !== nothing
        heating || throw(ArgumentError("adaptive Yee checkpoint diffusion requires electron heat"))
        fields = (fields..., :electron_diffusion)
    end
    electron_pressure === nothing || (fields = (fields..., :electron_pressure))
    adiabatic && (fields = (fields..., :electron_adiabatic))
    heated_adiabatic = adiabatic && (resistive || external_heat !== nothing)
    heated_adiabatic && (fields = (fields..., :electron_adiabatic_heat))
    conduction === nothing || (fields = (fields..., :electron_adiabatic_conduction))
    phase_fields = (fields..., :previous)
    _validate_checkpoint_container(phase, phase_fields)
    keys(phase) == phase_fields ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint phase keys differ"))
    phase.time isa T &&
        phase.step isa Int &&
        phase.magnetic isa Vector{_CompositeQ} &&
        phase.electric isa Vector{T} &&
        phase.ions isa Vector{_AdaptiveYeeHybridIon{T}} &&
        phase.paths isa Vector{_AYHYMPath} &&
        phase.current isa _AYHYMCurrent &&
        phase.receipt isa Union{Nothing,_AYHYMReceipt{T}} &&
        phase.previous isa Union{Nothing,_AYHYMPrevious{T}} ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint phase storage types differ"))
    isfinite(phase.time) && phase.time >= 0 && phase.step >= 0 ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint clock must be nonnegative and finite"))
    if phase.step == 0 || remesh
        phase.previous === nothing && phase.receipt === nothing ||
            throw(ArgumentError("adaptive Yee hybrid stationary checkpoint has step history"))
    else
        phase.previous !== nothing && phase.receipt !== nothing ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint requires its latest step history"))
        isequal(phase.receipt.dt, dt) && all(isfinite, phase.receipt) ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint receipt is outside its phase"))
    end

    topology = operator.topology
    _ayhi_magnetic_values(operator, phase.magnetic)
    if electron_pressure !== nothing
        pressure = phase.electron_pressure
        pressure isa _AdaptiveYeePressureReceipt &&
            length(pressure.electric) == length(topology.edges) &&
            all(isfinite, pressure.electric) &&
            0 < pressure.energy_before &&
            0 < pressure.energy_after &&
            pressure.energy_after - pressure.energy_before == pressure.energy_change &&
            pressure.ion_work == -pressure.energy_change &&
            (!remesh || (iszero(pressure.energy_change) && iszero(pressure.coupled_energy_change))) ||
            throw(ArgumentError("adaptive Yee checkpoint pressure state or work differs"))
    end
    adiabatic && _ayhym_validate_adiabatic_storage(phase, topology)
    length(phase.electric) == length(topology.edges) && all(isfinite, phase.electric) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint electric cochain differs"))
    joule_work = zero(_CompositeQ)
    if resistive
        ohmic = phase.ohmic
        ohmic isa _AYHYMOhmic &&
            length(ohmic.electric) == length(topology.edges) &&
            all(isfinite, ohmic.electric) &&
            isfinite(ohmic.joule_work) &&
            ohmic.joule_work >= 0 ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint resistive work is invalid"))
        if phase.receipt === nothing
            all(iszero, ohmic.electric) && iszero(ohmic.joule_work) ||
                throw(ArgumentError("adaptive Yee hybrid stationary phase has resistive work"))
        end
        joule_work = ohmic.joule_work
    end
    if exchanging
        exchange = phase.ion_exchange
        exchange isa _AYHYIonExchangeWork &&
            all(isfinite, exchange) &&
            (phase.receipt !== nothing || all(iszero, exchange)) ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint ion exchange is invalid"))
    end
    if heated_adiabatic
        _ayhym_validate_adiabatic_heat_storage(phase, topology, resistive, joule_work)
    end
    conduction === nothing || _ayhym_validate_conduction_storage(phase, topology)
    if heating
        leaves = length(topology.addresses)
        transfer = if diffusion === nothing
            nothing
        else
            row = phase.electron_diffusion
            row isa Vector{_CompositeQ} &&
                length(row) == leaves &&
                all(isfinite, row) &&
                iszero(sum(row; init = zero(_CompositeQ))) || throw(
                ArgumentError("adaptive Yee checkpoint contains invalid electron diffusion"),
            )
            row
        end
        _ayhym_checkpoint_heat(
            phase.electron_heat,
            leaves,
            joule_work,
            phase.receipt === nothing,
            transfer,
            external_heat,
            dt,
            phase.step,
        )
    end
    _ayhy_ions(coupling, phase.ions, T)
    finite_paths = all(eachindex(phase.paths)) do i
        isassigned(phase.paths, i) || return false
        path = phase.paths[i]
        all(isfinite, path.start) && all(isfinite, path.finish) && isfinite(path.charge)
    end
    finite_paths ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint paths differ from its ion phase"))
    if ion_substeps === nothing
        length(phase.paths) == length(phase.ions) || throw(
            ArgumentError(
                "adaptive Yee hybrid checkpoint path count differs from the ion inventory",
            ),
        )
    else
        _ayhym_checkpoint_ion_substeps(phase, coupling, dt, ion_substeps)
    end
    current = phase.current
    _ams_continuity(topology, current.charge_before, current.charge_after, current.impulse)
    if remesh
        all(iszero, phase.electric) &&
            all(iszero, current.impulse) &&
            current.charge_before == current.charge_after ||
            throw(ArgumentError("adaptive Yee hybrid remesh checkpoint has a physical increment"))
    end
    density isa AdaptiveYeePathIonDensity && _ayhym_checkpoint_density(phase, density, topology)
    if phase.previous !== nothing
        length(phase.previous.ions) == length(phase.ions) ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint changed the ion count"))
        _ayhi_magnetic_values(operator, phase.previous.magnetic)
        _ayhy_ions(coupling, phase.previous.ions, T)
    end
    return nothing
end

function _ayhym_validate_adiabatic_storage(phase, topology)
    ledger = phase.electron_adiabatic
    ledger isa _AdaptiveYeeAdiabaticReceipt ||
        throw(ArgumentError("adaptive Yee checkpoint has invalid adiabatic receipt types"))
    nodal = (
        ledger.nodal_volume,
        ledger.number_before,
        ledger.number_after,
        ledger.entropy_before,
        ledger.entropy_after,
    )
    edge = (ledger.electric, ledger.entropy_impulse, ledger.electron_number_impulse)
    work = (
        ledger.energy_before,
        ledger.energy_after,
        ledger.energy_change,
        ledger.ion_work,
        ledger.magnetic_work,
        ledger.coupled_energy_change,
    )
    all(a -> length(a) == length(topology.vertices) && all(x -> isfinite(x) && x > 0, a), nodal) &&
        all(a -> length(a) == length(topology.edges) && all(isfinite, a), edge) &&
        length(ledger.magnetic_rate) == length(topology.faces) &&
        all(isfinite, ledger.magnetic_rate) &&
        all(isfinite, work) &&
        ledger.energy_before > 0 &&
        ledger.energy_after > 0 ||
        throw(ArgumentError("adaptive Yee checkpoint has inadmissible adiabatic storage"))
    ledger.energy_after - ledger.energy_before == ledger.energy_change &&
        ledger.ion_work + ledger.magnetic_work == -ledger.energy_change &&
        sum(ledger.entropy_before) == sum(ledger.entropy_after) ||
        throw(ArgumentError("adaptive Yee checkpoint adiabatic work or tracer does not close"))
    if phase.receipt === nothing
        ledger.number_before == ledger.number_after &&
            ledger.entropy_before == ledger.entropy_after &&
            all(iszero, ledger.entropy_impulse) &&
            all(iszero, ledger.electron_number_impulse) &&
            all(iszero, (ledger.ion_work, ledger.magnetic_work, ledger.coupled_energy_change)) ||
            throw(ArgumentError("adaptive Yee checkpoint stationary adiabatic state carries work"))
    end
    return nothing
end

function _ayhym_validate_adiabatic_heat_storage(phase, topology, resistive, joule_work)
    heat, adiabatic = phase.electron_adiabatic_heat, phase.electron_adiabatic
    receipt_type = resistive ? _AYHYMAdiabaticJouleReceipt : _AYHYMAdiabaticHeatReceipt
    heat isa receipt_type ||
        throw(ArgumentError("adaptive Yee checkpoint has invalid adiabatic heater receipt types"))
    length(heat.leaf_heat) == length(topology.addresses) &&
        length(heat.nodal_heat) == length(heat.entropy_after) == length(topology.vertices) &&
        all(x -> isfinite(x) && x >= 0, heat.leaf_heat) &&
        all(x -> isfinite(x) && x >= 0, heat.nodal_heat) &&
        all(x -> isfinite(x) && x > 0, heat.entropy_after) &&
        all(isfinite, (heat.energy_before, heat.energy_after, heat.storage_rounding)) ||
        throw(ArgumentError("adaptive Yee checkpoint has inadmissible adiabatic heater storage"))
    if resistive
        joule, external = heat.leaf_joule_heat, heat.leaf_external_heat
        length(joule) == length(external) == length(heat.leaf_heat) &&
            all(x -> isfinite(x) && x >= 0, joule) &&
            all(x -> isfinite(x) && x >= 0, external) &&
            sum(joule) == joule_work &&
            map(+, joule, external) == heat.leaf_heat ||
            throw(ArgumentError("adaptive Yee checkpoint adiabatic leaf source split differs"))
    end
    deposited = sum(heat.leaf_heat)
    gain = sum(eachindex(heat.entropy_after)) do i
        old, new = adiabatic.entropy_after[i], heat.entropy_after[i]
        new >= old && (!iszero(heat.nodal_heat[i]) || new == old) || throw(
            ArgumentError("adaptive Yee checkpoint heater changed an inadmissible tracer row"),
        )
        (new^2 - old^2) / (2 * adiabatic.nodal_volume[i])
    end
    deposited == sum(heat.nodal_heat) &&
        heat.energy_before == adiabatic.energy_after &&
        heat.energy_after - heat.energy_before == gain &&
        heat.storage_rounding == gain - deposited &&
        (phase.receipt !== nothing || iszero(deposited)) ||
        throw(ArgumentError("adaptive Yee checkpoint adiabatic heater work does not close"))
    return nothing
end

function _ayhym_validate_conduction_storage(phase, topology)
    conduction = phase.electron_adiabatic_conduction
    conduction isa _AYHYMAdiabaticConductionReceipt ||
        throw(ArgumentError("adaptive Yee checkpoint has invalid conduction receipt types"))
    heat = get(phase, :electron_adiabatic_heat, nothing)
    adiabatic = phase.electron_adiabatic
    tracer = heat === nothing ? adiabatic.entropy_after : heat.entropy_after
    opening = heat === nothing ? adiabatic.energy_after : heat.energy_after
    length(conduction.nodal_heat) ==
    length(conduction.entropy_after) ==
    length(topology.vertices) &&
        all(isfinite, conduction.nodal_heat) &&
        all(x -> isfinite(x) && x > 0, conduction.entropy_after) &&
        all(
            isfinite,
            (
                conduction.energy_before,
                conduction.energy_after,
                conduction.entropy_production,
                conduction.storage_rounding,
            ),
        ) || throw(ArgumentError("adaptive Yee checkpoint has inadmissible conduction storage"))
    total = sum(eachindex(tracer)) do i
        accepted = conduction.entropy_after[i]
        change = conduction.nodal_heat[i]
        valid_sign =
            iszero(change) ? accepted == tracer[i] : (accepted - tracer[i]) * change >= 0
        valid_sign ||
            throw(ArgumentError("adaptive Yee checkpoint conduction reversed a transfer"))
        accepted^2 / (2 * adiabatic.nodal_volume[i])
    end
    iszero(sum(conduction.nodal_heat)) &&
        conduction.entropy_production >= 0 &&
        conduction.energy_before == opening &&
        conduction.energy_after == total &&
        conduction.energy_after - opening == conduction.storage_rounding ||
        throw(ArgumentError("adaptive Yee checkpoint conductive heat or energy balance differs"))
    if phase.receipt === nothing || iszero(conduction.entropy_production)
        all(iszero, conduction.nodal_heat) &&
            iszero(conduction.entropy_production) &&
            iszero(conduction.storage_rounding) ||
            throw(ArgumentError("adaptive Yee checkpoint inactive conduction has physical work"))
    end
    return nothing
end

function _ayhym_fixed_checkpoint_candidate(
    saved,
    operator::AdaptiveYeeHallInduction{T},
    coupling,
    density,
    dt,
    controls;
    heating::Bool = false,
    diffusion = nothing,
    external_heat = nothing,
    pressure = nothing,
    adiabatic::Bool = false,
    conduction::Union{Nothing,_AYHYMAdiabaticConduction} = nothing,
) where {T}
    _validate_checkpoint_container(saved, _AYHYM_CHECKPOINT_FIELDS)
    electron_pressure = _ayhy_pressure_setting(pressure)
    ion_substeps = get(controls, :ion_substeps, nothing)
    layout = _ayhym_checkpoint_format(
        operator,
        density,
        heating,
        diffusion,
        external_heat,
        electron_pressure;
        adiabatic,
        conduction,
        ion_substeps,
    )
    schema_version, policy = _ayhym_species_format(layout, density)
    keys(saved) == _AYHYM_CHECKPOINT_FIELDS &&
        saved.integrator === :adaptive_yee_hybrid_pic &&
        saved.schema_version === schema_version &&
        saved.policy === policy ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint schema or policy differs"))
    expected = _ayhym_configuration(
        operator,
        coupling,
        density,
        dt,
        controls;
        heating,
        diffusion,
        external_heat,
        electron_pressure,
        adiabatic,
        conduction,
    )
    _ayt_check_numbering(saved.configuration, operator.topology)
    typeof(saved.configuration) === typeof(expected) && isequal(saved.configuration, expected) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint configuration differs"))
    phase = saved.phase
    _ayhym_checkpoint_validate_storage(
        phase,
        operator,
        coupling,
        density,
        dt;
        heating,
        diffusion,
        external_heat,
        electron_pressure,
        adiabatic,
        conduction,
        ion_substeps,
    )
    isequal(phase.time, _fixed_step_replayed_time(dt, phase.step)) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint clock differs from fixed-step replay"))

    # Rebuild the entire latest transition through the original coupled solve.
    # Publish the rebuilt state, with a detached witness for a subsequent save.
    input = phase.previous
    pressure_input = adiabatic ? phase.electron_adiabatic.entropy_before : pressure
    heat = heating ? phase.electron_heat::_AYHYMElectronHeat : nothing
    electron_heat = nothing
    transfer = nothing
    if input === nothing
        previous = nothing
        solved = _ayhym_solve(
            operator,
            coupling,
            density,
            controls,
            phase.magnetic,
            phase.ions,
            zero(T);
            pressure = pressure_input,
        )
        heat === nothing || (electron_heat = _ayhym_stationary_heat(copy(heat.energy)))
        transfer = _ayhym_stationary_diffusion(diffusion)
    else
        previous = deepcopy(input)
        solved = _ayhym_solve(
            operator,
            coupling,
            density,
            controls,
            previous.magnetic,
            previous.ions,
            dt;
            heating,
            pressure = pressure_input,
        )
        if heat !== nothing
            energy = heat.previous::Vector{_CompositeQ}
            resistive = operator._resistivity !== nothing
            electron_heat, transfer = _ayhym_advance_heat(
                copy(energy),
                solved,
                coupling,
                diffusion,
                resistive,
                external_heat,
                dt,
                phase.step,
            )
        end
    end
    source_step = phase.receipt === nothing ? nothing : phase.step
    adiabatic_heat = _ayhym_adiabatic_heating(solved, coupling, external_heat, source_step)
    conductive = _ayhym_conduct_adiabatic(solved, adiabatic_heat, conduction, input !== nothing)
    candidate = _ayhym_phase(
        phase.time,
        phase.step,
        solved,
        previous,
        electron_heat,
        transfer,
        adiabatic_heat,
        conductive,
    )
    isequal(phase, _ayhym_checkpoint_phase(candidate)) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint differs from its latest step replay"))
    return _AdaptiveYeeHybridContext(
        operator,
        coupling,
        density,
        candidate,
        nothing,
        diffusion,
        external_heat,
        pressure,
        conduction,
    )
end

function _ayhym_regrid_origin(origin, target::_AdaptiveYeeHybridContext{T}, dt, controls) where {T}
    _validate_checkpoint_container(origin, _AYHYM_CHECKPOINT_FIELDS)
    heating = target.phase.electron_heat !== nothing
    coefficient = _ayhy_pressure_setting(target.pressure)
    adiabatic = _ayhym_adiabatic(target)
    layout = _ayhym_checkpoint_format(
        target.operator,
        target.density,
        heating,
        target.diffusion,
        target.external_heat,
        coefficient;
        adiabatic,
        conduction = target.adiabatic_conduction,
        ion_substeps = get(controls, :ion_substeps, nothing),
    )
    version, policy = _ayhym_species_format(layout, target.density)
    keys(origin) == _AYHYM_CHECKPOINT_FIELDS &&
        origin.integrator === :adaptive_yee_hybrid_pic &&
        origin.schema_version === version &&
        origin.policy === policy ||
        throw(ArgumentError("adaptive Yee hybrid remesh origin has a different Hall policy"))
    path_density = target.density isa AdaptiveYeePathIonDensity
    density_key = path_density ? :background_charge_density : :ion_charge_density
    configuration = origin.configuration
    _ayt_check_numbering(configuration, target.operator.topology)
    required = (:T, :nbase, :lengths, :periodic_axes, :refinements, :dt, :controls, density_key)
    _validate_checkpoint_container(configuration, required)
    target_mesh = target.coupling.mesh
    configuration.T === T &&
        isequal(configuration.nbase, target_mesh.nbase) &&
        isequal(configuration.lengths, target_mesh.L) &&
        isequal(configuration.periodic_axes, target_mesh.periodic_axes) &&
        isequal(configuration.dt, dt) &&
        isequal(configuration.controls, controls) &&
        configuration.refinements isa Tuple ||
        throw(ArgumentError("adaptive Yee hybrid remesh origin configuration differs"))
    profile = getproperty(configuration, density_key)
    profile isa Vector{_CompositeQ} ||
        throw(ArgumentError("adaptive Yee hybrid remesh origin has invalid density storage"))
    resistivity = get(configuration, :resistivity, nothing)
    if target.operator._resistivity !== nothing
        resistivity isa Union{_CompositeQ,Vector{_CompositeQ}} || throw(
            ArgumentError("adaptive Yee hybrid remesh origin has invalid resistivity storage"),
        )
    end
    mesh = _camr_rebuild(target_mesh, configuration.refinements)
    coupling = AdaptiveYeeCoupling(mesh; legacy_numbering = _ayt_legacy_record(configuration))
    operator = AdaptiveYeeHallInduction{T}(coupling; resistivity)
    species = _ayhym_named_species(target.density)
    input = path_density ? AdaptiveYeePathIonDensity(profile, species) : profile
    density = _ayhym_density(input, length(mesh.addresses))
    diffusion = _ayhym_rebuild_heat_diffusion(coupling.mesh, dt, target.diffusion)
    external_heat = _ayhym_rebuild_heat_power(coupling.mesh, dt, target.external_heat)
    conduction = _ayhym_rebuild_adiabatic_conduction(coupling, dt, target.adiabatic_conduction)
    pressure = _ayhym_build_pressure(operator, coupling, density, coefficient)
    return _ayhym_fixed_checkpoint_candidate(
        origin,
        operator,
        coupling,
        density,
        dt,
        controls;
        heating,
        diffusion,
        external_heat,
        pressure,
        adiabatic,
        conduction,
    )
end

function _ayhym_regrid_checkpoint_candidate(
    saved,
    target::_AdaptiveYeeHybridContext{T},
    dt,
    controls,
) where {T}
    electron_pressure = _ayhy_pressure_setting(target.pressure)
    adiabatic = _ayhym_adiabatic(target)
    ion_substeps = get(controls, :ion_substeps, nothing)
    active_pressure = electron_pressure !== nothing || adiabatic
    fields =
        active_pressure ? (_AYHYM_REGRID_CHECKPOINT_FIELDS..., :pressure_mesh_work) :
        _AYHYM_REGRID_CHECKPOINT_FIELDS
    _validate_checkpoint_container(saved, fields)
    heating = target.phase.electron_heat !== nothing
    layout = _ayhym_regrid_format(
        target.operator,
        heating,
        target.diffusion,
        target.external_heat,
        target.pressure;
        adiabatic,
        conduction = target.adiabatic_conduction,
        ion_substeps,
    )
    schema_version, policy = _ayhym_species_format(layout, target.density)
    keys(saved) == fields &&
        saved.integrator === :adaptive_yee_hybrid_pic &&
        saved.schema_version === schema_version &&
        saved.policy === policy &&
        saved.meshes isa Vector{Tuple} &&
        !isempty(saved.meshes) &&
        saved.mesh_work isa _CompositeQ &&
        isfinite(saved.mesh_work) ||
        throw(ArgumentError("adaptive Yee hybrid remesh checkpoint schema or work differs"))
    expected = _ayhym_configuration(target, dt, controls)
    _ayt_check_numbering(saved.configuration, target.operator.topology)
    typeof(saved.configuration) === typeof(expected) && isequal(saved.configuration, expected) ||
        throw(ArgumentError("adaptive Yee hybrid remesh target configuration differs"))
    phase = saved.phase
    _ayhym_checkpoint_validate_storage(
        phase,
        target.operator,
        target.coupling,
        target.density,
        dt;
        remesh = true,
        heating,
        diffusion = target.diffusion,
        external_heat = target.external_heat,
        electron_pressure,
        adiabatic,
        conduction = target.adiabatic_conduction,
        ion_substeps,
    )
    report_fields =
        active_pressure ? (_AYHYM_REGRID_REPORT_FIELDS..., :electron_pressure) :
        _AYHYM_REGRID_REPORT_FIELDS
    report = saved.last_regrid
    _validate_checkpoint_container(report, report_fields)
    keys(report) == report_fields &&
        report.time isa T &&
        report.step isa Int &&
        isequal(report.time, phase.time) &&
        report.step == phase.step &&
        report.before_refinements isa Tuple &&
        report.after_refinements isa Tuple &&
        report.magnetic_energy_before isa _CompositeQ &&
        report.magnetic_energy_after isa _CompositeQ &&
        report.mesh_work isa _CompositeQ &&
        isfinite(report.magnetic_energy_before) &&
        isfinite(report.magnetic_energy_after) &&
        isfinite(report.mesh_work) ||
        throw(ArgumentError("adaptive Yee hybrid remesh checkpoint receipt differs"))
    pressure_mesh_work = if active_pressure
        last = report.electron_pressure
        cumulative = saved.pressure_mesh_work
        last isa _AYHYMPressureMeshWork &&
            all(isfinite, last) &&
            0 < last.energy_before &&
            0 < last.energy_after &&
            last.mesh_work == last.energy_after - last.energy_before &&
            cumulative isa _CompositeQ &&
            isfinite(cumulative) || throw(
            ArgumentError("adaptive Yee checkpoint has invalid electron pressure mesh work"),
        )
        cumulative
    else
        nothing
    end
    isequal(phase.time, _fixed_step_replayed_time(dt, phase.step)) ||
        throw(ArgumentError("adaptive Yee hybrid remesh clock differs from fixed-step replay"))

    origin = deepcopy(saved.origin)
    replay = _ayhym_regrid_origin(origin, target, dt, controls)
    replay.phase.step == phase.step && isequal(replay.phase.time, phase.time) ||
        throw(ArgumentError("adaptive Yee hybrid remesh changed the physical clock"))
    for refinements in saved.meshes
        mesh = _camr_rebuild(replay.coupling.mesh, refinements)
        isequal(mesh.refinements, refinements) ||
            throw(ArgumentError("adaptive Yee hybrid remesh checkpoint mesh is not canonical"))
        replay = _ayhym_prepare_regrid(replay, mesh, controls, origin, dt)
    end
    remesh = replay.remesh
    remesh !== nothing &&
        remesh.mesh_work == saved.mesh_work &&
        remesh.pressure_mesh_work == pressure_mesh_work &&
        isequal(report, _ayhym_regrid_report(remesh.last)) &&
        isequal(expected, _ayhym_configuration(replay, dt, controls)) &&
        isequal(phase, _ayhym_checkpoint_phase(replay.phase)) ||
        throw(ArgumentError("adaptive Yee hybrid remesh differs from exact transfer replay"))
    return replay
end

# Earlier Broyden checkpoints counted one extra trial on every physical step.
# Check that old convention before converting the count. Full replay below
# still checks the iteration count, all physical data and the entire receipt.
function _ayhym_migrate_trial_count(saved, ::Type{T}) where {T}
    _validate_checkpoint_container(saved, _AYHYM_CHECKPOINT_FIELDS)
    config, phase = saved.configuration, saved.phase
    config isa NamedTuple &&
        !haskey(config, :coupled_trial_policy) &&
        get(config, :ion_orbit_policy, nothing) === :midpoint_broyden_v1 || return saved
    _validate_checkpoint_container(phase, (:receipt,))
    receipt = phase.receipt
    if receipt !== nothing
        receipt isa _AYHYMReceipt{T} &&
            receipt.coupled_evaluations > 1 &&
            receipt.iterations == receipt.coupled_evaluations - 1 ||
            throw(ArgumentError("adaptive Yee legacy coupled evaluation count differs"))
        receipt = (; receipt..., coupled_evaluations = receipt.iterations)
        phase = (; phase..., receipt)
    end
    configuration = (; coupled_trial_policy = _AYHYM_TRIAL_POLICY, config...)
    return (; saved..., configuration, phase)
end

function _ayhym_checkpoint_candidate(saved, model::AdaptiveYeeHybridPIC{T}) where {T}
    _amv_mode(T)
    saved = _ayhym_migrate_trial_count(saved, T)
    context = model._state[]
    heating = context.phase.electron_heat !== nothing
    layout = _ayhym_regrid_format(
        context.operator,
        heating,
        context.diffusion,
        context.external_heat,
        context.pressure;
        adiabatic = _ayhym_adiabatic(context),
        conduction = context.adiabatic_conduction,
        ion_substeps = get(model._controls, :ion_substeps, nothing),
    )
    regrid_schema, _ = _ayhym_species_format(layout, context.density)
    if saved.schema_version === regrid_schema
        _validate_checkpoint_container(saved, (:origin,))
        origin = _ayhym_migrate_trial_count(saved.origin, T)
        saved = (; saved..., origin)
        return _ayhym_regrid_checkpoint_candidate(saved, context, model.dt, model._controls)
    end
    return _ayhym_fixed_checkpoint_candidate(
        saved,
        context.operator,
        context.coupling,
        context.density,
        model.dt,
        model._controls;
        heating,
        diffusion = context.diffusion,
        external_heat = context.external_heat,
        pressure = context.pressure,
        adiabatic = _ayhym_adiabatic(context),
        conduction = context.adiabatic_conduction,
    )
end

function _validate_checkpoint_state(saved, model::AdaptiveYeeHybridPIC)
    _ayhym_checkpoint_candidate(saved, model)
    return nothing
end

function _ayhym_restore_locked!(model, saved)
    candidate = _ayhym_checkpoint_candidate(saved, model)
    model._state[] = candidate
    return model
end

function _restore_checkpoint_state!(model::AdaptiveYeeHybridPIC, saved)
    _ayhym_acquire(model)
    try
        return _ayhym_restore_locked!(model, saved)
    finally
        _ayhym_release(model)
    end
end

"""Save a replay-verified raw checkpoint of the accepted adaptive Yee hybrid phase."""
function save_checkpoint(path::AbstractString, model::AdaptiveYeeHybridPIC)
    _ayhym_acquire(model)
    try
        return _save_checkpoint(path, model, _ayhym_checkpoint_snapshot(model))
    finally
        _ayhym_release(model)
    end
end

"""Replay and restore a raw checkpoint into a matching adaptive Yee hybrid model."""
function load_checkpoint!(model::AdaptiveYeeHybridPIC, path::AbstractString)
    _ayhym_acquire(model)
    try
        return _ayhym_restore_locked!(model, deserialize(path))
    finally
        _ayhym_release(model)
    end
end
