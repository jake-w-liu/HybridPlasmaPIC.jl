const _AYHYM_CHECKPOINT_FIELDS = (:integrator, :schema_version, :policy, :configuration, :phase)
const _AYHYM_COMMON_PHASE_FIELDS =
    (:time, :step, :magnetic, :electric, :ions, :paths, :current, :receipt)
const _AYHYM_PHASE_FIELDS = (_AYHYM_COMMON_PHASE_FIELDS..., :previous)
const _AYHYM_PATH_PHASE_FIELDS =
    (_AYHYM_COMMON_PHASE_FIELDS..., :ion_charge_density, :live_leaf_charge, :previous)
const _AYHYM_CHECKPOINT_POLICY = :periodic_prescribed_density_latest_transition_v1
const _AYHYM_PATH_CHECKPOINT_POLICY = :periodic_path_density_latest_transition_v1

function _ayhym_checkpoint_format(model)
    if model._density isa AdaptiveYeePathIonDensity
        return (2, _AYHYM_PATH_CHECKPOINT_POLICY)
    end
    return (1, _AYHYM_CHECKPOINT_POLICY)
end

function _ayhym_configuration(model::AdaptiveYeeHybridPIC{T}) where {T}
    topology = model._operator.topology
    geometry = (;
        T,
        topology.nbase,
        lengths = topology.L,
        topology.periodic_axes,
        topology.addresses,
        refinements = model._coupling.mesh.refinements,
        model.dt,
    )
    density = model._density
    if density isa AdaptiveYeePathIonDensity
        return (;
            geometry...,
            background_charge_density = density.background,
            controls = model._controls,
        )
    end
    return (;
        geometry...,
        ion_charge_density = model._density,
        controls = model._controls,
    )
end

_ayhym_checkpoint_phase(state) = (; _ayhym_phase_data(state)..., state.previous)

function _ayhym_checkpoint_snapshot(model)
    schema_version, policy = _ayhym_checkpoint_format(model)
    return deepcopy((
        integrator = :adaptive_yee_hybrid_pic,
        schema_version = schema_version,
        policy = policy,
        configuration = _ayhym_configuration(model),
        phase = _ayhym_checkpoint_phase(model._phase[]),
    ))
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
    density isa Vector{_CompositeQ} && charge isa Vector{_CompositeQ} &&
        length(density) == length(charge) == length(volumes) &&
        all(isfinite, density) && all(isfinite, charge) || throw(
        ArgumentError("adaptive Yee hybrid checkpoint path density storage differs"),
    )
    background = policy.background
    for i in eachindex(volumes)
        density[i] > 0 && density[i] == background[i] + charge[i] / volumes[i] ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint path density is inconsistent"))
    end
    sum(charge) == sum(phase.current.charge_before) == sum(phase.current.charge_after) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint path charge disagrees with its deposit"))
    return nothing
end

function _ayhym_checkpoint_validate_storage(phase, model::AdaptiveYeeHybridPIC{T}) where {T}
    density = model._density
    phase_fields =
        density isa AdaptiveYeePathIonDensity ? _AYHYM_PATH_PHASE_FIELDS : _AYHYM_PHASE_FIELDS
    _validate_checkpoint_container(phase, phase_fields)
    keys(phase) == phase_fields ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint phase keys differ"))
    phase.time isa T && phase.step isa Int && phase.magnetic isa Vector{_CompositeQ} &&
        phase.electric isa Vector{T} && phase.ions isa Vector{_AdaptiveYeeHybridIon{T}} &&
        phase.paths isa Vector{_AYHYMPath} && phase.current isa _AYHYMCurrent &&
        phase.receipt isa Union{Nothing,_AYHYMReceipt{T}} &&
        phase.previous isa Union{Nothing,_AYHYMPrevious{T}} ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint phase storage types differ"))
    isfinite(phase.time) && phase.time >= 0 && phase.step >= 0 ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint clock must be nonnegative and finite"))
    if phase.step == 0
        phase.previous === nothing && phase.receipt === nothing ||
            throw(ArgumentError("adaptive Yee hybrid initial checkpoint has step history"))
    else
        phase.previous !== nothing && phase.receipt !== nothing ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint requires its latest step history"))
        isequal(phase.receipt.dt, model.dt) && all(isfinite, phase.receipt) ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint receipt is outside its phase"))
    end

    topology = model._operator.topology
    _ayhi_magnetic_values(model._operator, phase.magnetic)
    length(phase.electric) == length(topology.edges) && all(isfinite, phase.electric) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint electric cochain differs"))
    _ayhy_ions(model._coupling, phase.ions, T)
    finite_paths = all(phase.paths) do path
        all(isfinite, path.start) && all(isfinite, path.finish) && isfinite(path.charge)
    end
    length(phase.paths) == length(phase.ions) && finite_paths ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint paths differ from its ion phase"))
    current = phase.current
    _ams_continuity(topology, current.charge_before, current.charge_after, current.impulse)
    density isa AdaptiveYeePathIonDensity && _ayhym_checkpoint_density(phase, density, topology)
    if phase.previous !== nothing
        length(phase.previous.ions) == length(phase.ions) ||
            throw(ArgumentError("adaptive Yee hybrid checkpoint changed the ion count"))
        _ayhi_magnetic_values(model._operator, phase.previous.magnetic)
        _ayhy_ions(model._coupling, phase.previous.ions, T)
    end
    return nothing
end

function _ayhym_checkpoint_candidate(saved, model::AdaptiveYeeHybridPIC{T}) where {T}
    _amv_mode(T)
    _validate_checkpoint_container(saved, _AYHYM_CHECKPOINT_FIELDS)
    schema_version, policy = _ayhym_checkpoint_format(model)
    keys(saved) == _AYHYM_CHECKPOINT_FIELDS &&
        saved.integrator === :adaptive_yee_hybrid_pic &&
        saved.schema_version === schema_version &&
        saved.policy === policy ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint schema or policy differs"))
    expected = _ayhym_configuration(model)
    typeof(saved.configuration) === typeof(expected) && isequal(saved.configuration, expected) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint configuration differs"))
    phase = saved.phase
    _ayhym_checkpoint_validate_storage(phase, model)
    isequal(phase.time, _fixed_step_replayed_time(model.dt, phase.step)) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint clock differs from fixed-step replay"))

    # Rebuild the entire latest transition through the original coupled solve.
    # Publish the rebuilt state, with a detached witness for a subsequent save.
    input = phase.previous
    if input === nothing
        previous = nothing
        solved = _ayhym_solve(model, phase.magnetic, phase.ions, zero(T))
    else
        previous = deepcopy(input)
        solved = _ayhym_solve(model, previous.magnetic, previous.ions, model.dt)
    end
    candidate = _ayhym_phase(phase.time, phase.step, solved, previous)
    isequal(phase, _ayhym_checkpoint_phase(candidate)) ||
        throw(ArgumentError("adaptive Yee hybrid checkpoint differs from its latest step replay"))
    return candidate
end

function _validate_checkpoint_state(saved, model::AdaptiveYeeHybridPIC)
    _ayhym_checkpoint_candidate(saved, model)
    return nothing
end

function _ayhym_restore_locked!(model, saved)
    candidate = _ayhym_checkpoint_candidate(saved, model)
    model._phase[] = candidate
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
