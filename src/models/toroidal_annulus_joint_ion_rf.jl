function _tah_joint_ion_rf_zero_partition(count)
    z = zero(_CompositeQ)
    return _TAHJointIonRFPartition(fill((z, z), count), z, z)
end

function _tah_ion_rf_initial(mesh::ToroidalAnnulusGrid{T}, heat::_TAHJointIonRFHeating{T}) where {T}
    count = length(heat.receivers)
    receivers = Vector{_TAHIonRFPhase{T}}(undef, count)
    for i in eachindex(receivers)
        receivers[i] = _tah_ion_rf_empty_receiver(mesh)
    end
    return _TAHJointIonRFPhase(
        receivers,
        _tah_multi_ion_rf_moment_storage(heat, 0),
        nothing,
        _tah_joint_ion_rf_zero_partition(count),
        _tah_joint_ion_rf_zero_partition(count),
        _tah_joint_ion_rf_zero_partition(count),
    )
end

_tah_ion_rf_last_stored(history::_TAHJointIonRFPhase) =
    sum(_tah_ion_rf_last_stored, history.receivers)
_tah_ion_rf_stored(history::_TAHJointIonRFPhase) = sum(_tah_ion_rf_stored, history.receivers)

function _tah_ion_rf_phase_arrays!(arrays, history::_TAHJointIonRFPhase)
    push!(
        arrays,
        history.receivers,
        history.moments,
        history.power.receivers,
        history.opening.receivers,
        history.total.receivers,
    )
    all(i -> isassigned(history.receivers, i), eachindex(history.receivers)) ||
        throw(ArgumentError("joint Raycon receiver storage has unassigned entries"))
    for phase in history.receivers
        _tah_ion_rf_phase_arrays!(arrays, phase)
    end
    node_power = history.node_power
    if node_power !== nothing
        all(i -> isassigned(node_power, i), eachindex(node_power)) ||
            throw(ArgumentError("joint Raycon power map storage has unassigned entries"))
        push!(arrays, node_power)
        append!(arrays, node_power)
    end
    return nothing
end

function _tah_ion_rf_config(heat::_TAHJointIonRFHeating)
    envelope = heat.envelope
    return (;
        policy = :raycon_joint_ion_thermal_feedback_v1,
        heat.geometry,
        heat.receivers,
        heat.launch_power,
        heat.calibration,
        envelope = envelope === nothing ? nothing :
                   (times = envelope.times, gains = envelope.gains),
        heat.exposure_limit,
        heat.ray,
        heat.projection,
    )
end

function _tah_joint_ion_rf_update(
    opening::_TAHJointIonRFPartition,
    power::_TAHJointIonRFPartition,
    exposure,
)
    receivers = Vector{_TAHReceiverRFShares}(undef, length(power.receivers))
    for i in eachindex(receivers)
        receivers[i] = map((m, p) -> m + exposure * p, opening.receivers[i], power.receivers[i])
    end
    return _TAHJointIonRFPartition(
        receivers,
        opening.other + exposure * power.other,
        opening.unallocated + exposure * power.unallocated,
    )
end

function _tah_joint_ion_rf_step!(st, stage, time, h, heat, old::_TAHJointIonRFPhase{T}) where {T}
    elapsed = first(old.receivers).elapsed + _exact_rational(h)
    exposure = _tah_rf_interval_exposure(heat, time, h, elapsed, st.time)
    exposure >= 0 || throw(ArgumentError("joint Raycon exposure cannot decrease"))
    moments =
        iszero(exposure) ? _tah_multi_ion_rf_moment_storage(heat, 0) :
        _tah_multi_ion_rf_sample_opening(st, heat)
    maps, power = _tah_joint_ion_rf_trace(st.mesh, heat, moments)
    receivers = Vector{_TAHIonRFPhase{T}}(undef, length(heat.receivers))
    for (i, binding) in enumerate(heat.receivers)
        node_power = maps === nothing ? nothing : maps[i]
        receivers[i] = _tah_ion_rf_receive!(
            st.mesh,
            stage.species[binding.population],
            old.receivers[i],
            elapsed,
            st.time,
            exposure,
            node_power,
        )
    end
    total = _tah_joint_ion_rf_update(old.total, power, exposure)
    return _TAHJointIonRFPhase(receivers, moments, maps, power, old.total, total)
end

function _tah_joint_ion_rf_validate_partition(partition, count, launch)
    shares = partition.receivers
    length(shares) == count &&
        all(i -> isassigned(shares, i), eachindex(shares)) &&
        all(pair -> all(q -> _sce_q_finite(q) && q >= 0, pair), shares) &&
        all(q -> _sce_q_finite(q) && q >= 0, (partition.other, partition.unallocated)) &&
        sum(sum, shares) + partition.other + partition.unallocated == launch ||
        throw(ArgumentError("joint Raycon per-species partition does not close its launch balance"))
    return nothing
end

function _tah_joint_ion_rf_validate(st, heat, history::_TAHJointIonRFPhase, time, count, h)
    n = length(heat.receivers)
    phases = history.receivers
    length(phases) == n >= 2 && all(i -> isassigned(phases, i), eachindex(phases)) ||
        throw(ArgumentError("joint Raycon receiver phase count differs from its bindings"))
    elapsed, opening_time = first(phases).elapsed, first(phases).opening
    _tah_ion_rf_validate_clock(elapsed, opening_time, time, count, h)
    exposure = _tah_rf_delivered_exposure(heat, time, elapsed)
    increment = _tah_rf_interval_exposure(heat, time, h, elapsed, opening_time)
    increment >= 0 || throw(ArgumentError("joint Raycon exposure cannot decrease"))
    power, opening, total = history.power, history.opening, history.total
    _tah_joint_ion_rf_validate_partition(
        power,
        n,
        iszero(increment) ? zero(_CompositeQ) : heat.launch_power,
    )
    _tah_joint_ion_rf_validate_partition(opening, n, (exposure - increment) * heat.launch_power)
    _tah_joint_ion_rf_validate_partition(total, n, exposure * heat.launch_power)
    total.other == opening.other + increment * power.other &&
        total.unallocated == opening.unallocated + increment * power.unallocated ||
        throw(ArgumentError("joint Raycon residuals differ from the delivered interval"))
    maps = history.node_power
    if iszero(increment)
        size(history.moments) == (1 + 2length(heat.ray.ion_populations), 0) && maps === nothing ||
            throw(ArgumentError("unexposed joint Raycon launch has a trace witness"))
    else
        _tah_ion_rf_check_samples(heat, history.moments)
        maps !== nothing && length(maps) == n && all(i -> isassigned(maps, i), eachindex(maps)) ||
            throw(ArgumentError("joint Raycon power maps differ from their receiver count"))
    end
    for (i, binding) in enumerate(heat.receivers)
        a, b, c = opening.receivers[i], power.receivers[i], total.receivers[i]
        c == map((available, supplied) -> available + increment * supplied, a, b) &&
            (maps === nothing || _tah_ion_rf_power_map_valid(st.mesh, maps[i], first(b))) ||
            throw(ArgumentError("joint Raycon receiver power map or exposure ledger differs"))
        phase = phases[i]
        phase.elapsed == elapsed && isequal(phase.opening, opening_time) ||
            throw(ArgumentError("joint Raycon receivers do not share one exposure clock"))
        _tah_ion_rf_validate_receiver(st, phase, binding.population, first(a), first(c))
    end
    return nothing
end

function _tah_joint_ion_rf_replay(st, heat, history::_TAHJointIonRFPhase, time, count, h, species)
    ray = heat.ray
    _tah_joint_ion_rf_bind_populations(
        typeof(time),
        heat,
        PlasmaUnits(ray.units...),
        _tah_rf_ray_problem(ray.problem),
        species,
    )
    expected = history.power
    maps = _tah_rf_replay_map(
        (history.node_power, expected.receivers, expected.other, expected.unallocated),
        "joint Raycon maps or full launch partition differ from trace replay",
        _tah_rf_deposition(heat),
    ) do
        nodes, power = _tah_joint_ion_rf_trace(st.mesh, heat, history.moments)
        return nodes, power.receivers, power.other, power.unallocated
    end
    first_phase = first(history.receivers)
    exposure = _tah_rf_interval_exposure(heat, time, h, first_phase.elapsed, first_phase.opening)
    steps = max(0, count - 1)
    for (i, binding) in enumerate(heat.receivers)
        node_power = maps === nothing ? nothing : maps[i]
        _tah_ion_rf_pending_bounds(
            history.receivers[i].opening_pending,
            first(history.opening.receivers[i]),
            steps;
            site_limit = _tah_ion_rf_site_limit(species[binding.population], steps),
        )
        _tah_ion_rf_replay_receiver(
            st.mesh,
            species[binding.population],
            history.receivers[i],
            exposure,
            node_power,
            steps,
        )
    end
    return nothing
end
