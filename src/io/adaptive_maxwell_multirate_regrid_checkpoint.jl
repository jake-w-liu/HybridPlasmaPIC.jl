const _AMR_MAXWELL_REGRID_POLICY = :dyadic_leaf_magnetic_hodge_compatible_regrid_v1
const _AMR_MAXWELL_REGRID_FIELDS = (
    _AMR_MAXWELL_CHECKPOINT_FIELDS...,
    :origin,
    :retiming,
    :opening_electric,
    :opening_magnetic,
    :mesh_work,
)

function _amr_maxwell_hierarchy_snapshot(snapshot, history)
    return merge(
        snapshot,
        (
            schema_version = 3,
            policy = _AMR_MAXWELL_REGRID_POLICY,
            origin = deepcopy(history.origin),
            retiming = deepcopy(history.entries),
            opening_electric = copy(history.opening_electric),
            opening_magnetic = copy(history.opening_magnetic),
            mesh_work = deepcopy(history.mesh_work),
        ),
    )
end

function _amr_maxwell_checkpoint_cadence!(cache, origin, origin_mesh, mesh, dt, limit)
    return get!(cache, mesh.refinements) do
        field = _amr_maxwell_mesh_field(origin, origin_mesh, mesh)
        _, _, fast, count = _amr_maxwell_schedule(field, dt, limit)
        return fast, count
    end
end

function _amr_maxwell_checkpoint_timeline(origin, origin_mesh, entries, dt::T, limit) where {T}
    mesh = before = origin_mesh
    cache = Dict{Tuple,Tuple{T,Int}}()
    fast, substeps = _amr_maxwell_checkpoint_cadence!(cache, origin, origin_mesh, mesh, dt, limit)
    clock = (time = zero(dt), step = 0, finest_step = 0)
    work = zero(_CompositeQ)
    previous = nothing
    for entry in entries
        entry.clock.step >= clock.step ||
            throw(ArgumentError("adaptive Maxwell checkpoint regrid calendar moves backward"))
        count = entry.clock.step - clock.step
        isequal(entry.clock, _amr_maxwell_segment_clock(clock, fast, substeps, count)) ||
            throw(ArgumentError("adaptive Maxwell checkpoint regrid calendar is stale"))
        all(v -> isfinite(v) && v >= 0, entry.work) ||
            throw(ArgumentError("adaptive Maxwell checkpoint regrid energies are invalid"))
        if previous !== nothing && iszero(count)
            entry.work.before == previous.work.stored ||
                throw(ArgumentError("adaptive Maxwell checkpoint consecutive mesh work differs"))
        end
        before = mesh
        mesh = CartesianAMRHierarchy(
            origin.nbase, origin.lengths, entry.refinements; periodic = origin.periodic_axes,
        )
        isequal(mesh.refinements, entry.refinements) && mesh.addresses != before.addresses ||
            throw(ArgumentError("adaptive Maxwell checkpoint retiming needs a canonical changed mesh"))
        fast, substeps = _amr_maxwell_checkpoint_cadence!(cache, origin, origin_mesh, mesh, dt, limit)
        isequal((fast, substeps), (entry.fast_dt, entry.substeps)) ||
            throw(ArgumentError("adaptive Maxwell checkpoint retiming cadence differs from its levels"))
        _amr_maxwell_segment_clock(entry.clock, fast, substeps, 1)
        clock = entry.clock
        work += entry.work.stored - entry.work.before
        previous = entry
    end
    return (; before, mesh, clock, work)
end

function _amr_maxwell_prepare_hierarchy_checkpoint(saved, st::AdaptiveMaxwellMultirate{T}) where {T}
    st._source === nothing ||
        throw(ArgumentError("adaptive Maxwell hierarchy checkpoint requires a source-free destination"))
    _validate_checkpoint_container(saved, _AMR_MAXWELL_REGRID_FIELDS)
    keys(saved) == _AMR_MAXWELL_REGRID_FIELDS &&
        saved.integrator === :adaptive_maxwell_multirate &&
        saved.schema_version === 3 && saved.policy === _AMR_MAXWELL_REGRID_POLICY &&
        saved.dt isa T && isequal(saved.dt, st.dt) &&
        saved.retiming isa Vector{_AdaptiveMaxwellRetiming{T}} && !isempty(saved.retiming) &&
        all(i -> isassigned(saved.retiming, i), eachindex(saved.retiming)) &&
        saved.opening_electric isa Vector{T} && saved.opening_magnetic isa Vector{T} &&
        all(x -> x isa _CompositeQ && isfinite(x),
            (saved.initial_energy, saved.splitting_work, saved.rounding_work, saved.mesh_work)) &&
        saved.initial_energy >= 0 ||
        throw(ArgumentError("adaptive Maxwell hierarchy checkpoint policy, layout or work differs"))
    history = st._hierarchy_changes
    origin = history === nothing ? _amr_maxwell_origin(st._field) : history.origin
    typeof(saved.origin) === typeof(origin) && isequal(saved.origin, origin) ||
        throw(ArgumentError("adaptive Maxwell hierarchy checkpoint origin mesh or medium differs"))
    origin_mesh = CartesianAMRHierarchy(
        origin.nbase, origin.lengths, origin.refinements; periodic = origin.periodic_axes,
    )
    timeline = _amr_maxwell_checkpoint_timeline(
        origin, origin_mesh, saved.retiming, st.dt, st._max_substeps,
    )
    saved.mesh_work == timeline.work ||
        throw(ArgumentError("adaptive Maxwell checkpoint cumulative mesh work differs"))
    first_entry = first(saved.retiming)
    if iszero(first_entry.clock.step)
        first_entry.work.before == saved.initial_energy ||
            throw(ArgumentError("adaptive Maxwell checkpoint initial regrid energy differs"))
    end

    endpoint = saved.field
    _validate_checkpoint_container(endpoint, (:electric, :magnetic))
    endpoint.electric isa Vector{T} && endpoint.magnetic isa Vector{T} ||
        throw(ArgumentError("adaptive Maxwell hierarchy checkpoint endpoint fields differ"))
    arrays = Any[endpoint.electric, endpoint.magnetic, saved.opening_electric, saved.opening_magnetic]
    if saved.latest !== nothing
        saved.latest isa _AdaptiveMaxwellMultirateStep{T} ||
            throw(ArgumentError("adaptive Maxwell checkpoint needs an active-mesh macro opening phase"))
        append!(arrays, (saved.latest.electric, saved.latest.magnetic))
    end
    _yee_check_independent_arrays(arrays)

    previous = _amr_maxwell_mesh_field(origin, origin_mesh, timeline.before)
    _amv_fields(previous, saved.opening_electric, saved.opening_magnetic)
    _amv_publish!(
        previous, saved.opening_electric, saved.opening_magnetic, zero(T), 0, zero(T), zero(_CompositeQ),
    )
    candidate = _amr_maxwell_regrid_candidate(
        previous, origin, origin_mesh, timeline.before, timeline.mesh, st.dt, st._max_substeps,
    )
    entry = last(saved.retiming)
    isequal(candidate.work, entry.work) &&
        isequal(candidate.fast_dt, entry.fast_dt) && candidate.substeps == entry.substeps &&
        isequal(_amr_maxwell_level_layout(candidate.levels), saved.levels) ||
        throw(ArgumentError("adaptive Maxwell checkpoint target schedule or transfer work differs"))

    field = candidate.field
    _validate_checkpoint_state(endpoint, field)
    count, remainder = divrem(endpoint.step, candidate.substeps)
    iszero(remainder) &&
        (iszero(count) ? saved.latest === nothing :
         saved.latest !== nothing && isequal(endpoint.last_dt, candidate.fast_dt)) ||
        throw(ArgumentError("adaptive Maxwell checkpoint endpoint is outside the new macro schedule"))
    clock = _amr_maxwell_segment_clock(timeline.clock, candidate.fast_dt, candidate.substeps, count)
    if iszero(clock.step)
        iszero(saved.splitting_work) && iszero(saved.rounding_work) ||
            throw(ArgumentError("unadvanced adaptive Maxwell checkpoint has evolution work"))
    end
    e, b = _amv_fields(field, endpoint.electric, endpoint.magnetic)
    _amr_maxwell_energy(field, e, b) ==
        saved.initial_energy + saved.splitting_work + saved.rounding_work + saved.mesh_work ||
        throw(ArgumentError("adaptive Maxwell checkpoint cumulative physical energy differs"))

    if iszero(count)
        isequal((endpoint.electric, endpoint.magnetic), (field.electric, field.magnetic)) ||
            throw(ArgumentError("adaptive Maxwell checkpoint fields differ from the latest regrid"))
    else
        latest = saved.latest
        if count == 1
            isequal((latest.electric, latest.magnetic), (field.electric, field.magnetic)) ||
                throw(ArgumentError("adaptive Maxwell checkpoint first macro opening differs from the regrid"))
        end
        e0, b0 = _amv_fields(field, latest.electric, latest.magnetic)
        replay = _amr_maxwell_candidate(field, candidate.levels, st.dt, e0, b0)
        isequal((endpoint.electric, endpoint.magnetic), (replay.electric, replay.magnetic)) &&
            isequal(latest.work, replay.work) && isequal(endpoint.last_roundoff_work, replay.work.rounding) ||
            throw(ArgumentError("adaptive Maxwell checkpoint active-mesh macro differs from replay"))
    end
    return candidate
end

function _amr_maxwell_restore_hierarchy!(st, saved)
    candidate = _amr_maxwell_prepare_hierarchy_checkpoint(saved, st)
    endpoint = saved.field
    history = _AdaptiveMaxwellHierarchyChanges(
        deepcopy(saved.origin), deepcopy(saved.retiming), copy(saved.opening_electric),
        copy(saved.opening_magnetic), deepcopy(saved.mesh_work),
    )
    initial, splitting, rounding = deepcopy((saved.initial_energy, saved.splitting_work, saved.rounding_work))
    latest = deepcopy(saved.latest)
    _amv_publish!(
        candidate.field, endpoint.electric, endpoint.magnetic, endpoint.time, endpoint.step,
        endpoint.last_dt, deepcopy(endpoint.last_roundoff_work),
    )
    st._field, st._levels, st._fast_dt, st._substeps =
        candidate.field, candidate.levels, candidate.fast_dt, candidate.substeps
    st.initial_energy, st.splitting_work, st.rounding_work = initial, splitting, rounding
    st._latest, st._hierarchy_changes = latest, history
    return st
end
