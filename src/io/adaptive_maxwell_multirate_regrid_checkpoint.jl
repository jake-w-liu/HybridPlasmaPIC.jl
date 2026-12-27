const _AMR_MAXWELL_REGRID_POLICY = :dyadic_leaf_magnetic_hodge_compatible_regrid_v1
const _AMR_MAXWELL_SOURCED_REGRID_POLICY = :dyadic_leaf_magnetic_hodge_sourced_regrid_v1
const _AMR_MAXWELL_REGRID_FIELDS = (
    _AMR_MAXWELL_CHECKPOINT_FIELDS...,
    :origin,
    :retiming,
    :opening_electric,
    :opening_magnetic,
    :mesh_work,
)
const _AMR_MAXWELL_SOURCED_REGRID_FIELDS = (_AMR_MAXWELL_REGRID_FIELDS..., :source, :source_opening)
const _AMR_MAXWELL_SOURCE_OPENING_FIELDS =
    (:first_transfer, :electric, :magnetic, :latest, :source, :splitting_work, :rounding_work)

function _amr_maxwell_hierarchy_snapshot(snapshot, history, source)
    snapshot = merge(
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
    source === nothing && return snapshot
    opening = history.source_opening
    witness = (
        first_transfer = opening.first_transfer,
        electric = copy(opening.electric),
        magnetic = copy(opening.magnetic),
        latest = deepcopy(opening.latest),
        source = _amr_maxwell_source_snapshot(opening.source),
        splitting_work = opening.splitting_work,
        rounding_work = opening.rounding_work,
    )
    return merge(
        snapshot,
        (
            schema_version = 4,
            policy = _AMR_MAXWELL_SOURCED_REGRID_POLICY,
            source = _amr_maxwell_source_snapshot(source),
            source_opening = witness,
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
            origin.nbase,
            origin.lengths,
            entry.refinements;
            periodic = origin.periodic_axes,
        )
        isequal(mesh.refinements, entry.refinements) && mesh.addresses != before.addresses || throw(
            ArgumentError("adaptive Maxwell checkpoint retiming needs a canonical changed mesh"),
        )
        fast, substeps =
            _amr_maxwell_checkpoint_cadence!(cache, origin, origin_mesh, mesh, dt, limit)
        isequal((fast, substeps), (entry.fast_dt, entry.substeps)) || throw(
            ArgumentError("adaptive Maxwell checkpoint retiming cadence differs from its levels"),
        )
        _amr_maxwell_segment_clock(entry.clock, fast, substeps, 1)
        clock = entry.clock
        work += entry.work.stored - entry.work.before
        previous = entry
    end
    return (; before, mesh, clock, work)
end

function _amr_maxwell_checkpoint_source_arrays!(arrays, source)
    _validate_checkpoint_container(source, (:charge, :impulse, :last_work, :total_work))
    source.charge isa Vector{_CompositeQ} &&
        (source.impulse === nothing || source.impulse isa Vector{_CompositeQ}) ||
        throw(ArgumentError("adaptive Maxwell checkpoint needs exact source arrays"))
    push!(arrays, source.charge)
    source.impulse === nothing || push!(arrays, source.impulse)
    return nothing
end

function _amr_maxwell_validate_source_opening!(arrays, opening, ::Type{T}) where {T}
    _validate_checkpoint_container(opening, _AMR_MAXWELL_SOURCE_OPENING_FIELDS)
    keys(opening) == _AMR_MAXWELL_SOURCE_OPENING_FIELDS &&
        opening.first_transfer isa Int &&
        opening.electric isa Vector{T} &&
        opening.magnetic isa Vector{T} &&
        all(x -> x isa _CompositeQ && isfinite(x), (opening.splitting_work, opening.rounding_work)) ||
        throw(ArgumentError("adaptive Maxwell checkpoint source regrid opening differs"))
    append!(arrays, (opening.electric, opening.magnetic))
    latest = opening.latest
    if latest !== nothing
        latest isa _AdaptiveMaxwellMultirateStep{T} ||
            throw(ArgumentError("adaptive Maxwell checkpoint source macro opening differs"))
        append!(arrays, (latest.electric, latest.magnetic))
    end
    _amr_maxwell_checkpoint_source_arrays!(arrays, opening.source)
    return nothing
end

function _amr_maxwell_replay_sourced_regrids(
    saved,
    st::AdaptiveMaxwellMultirate{T},
    origin,
    origin_mesh,
) where {T}
    opening, entries = saved.source_opening, saved.retiming
    start = opening.first_transfer
    1 <= start <= length(entries) ||
        throw(ArgumentError("adaptive Maxwell checkpoint source regrid index differs"))
    clock = entries[start].clock
    isequal(clock, last(entries).clock) &&
        (start == 1 || entries[start-1].clock.step < clock.step) || throw(
        ArgumentError(
            "adaptive Maxwell checkpoint source regrid opening is not the first transfer at its clock",
        ),
    )
    mesh = if start == 1
        origin_mesh
    else
        CartesianAMRHierarchy(
            origin.nbase,
            origin.lengths,
            entries[start-1].refinements;
            periodic = origin.periodic_axes,
        )
    end
    field = _amr_maxwell_mesh_field(origin, origin_mesh, mesh)
    transition = _amr_maxwell_checkpoint_transition(field, opening.source, clock.step)
    charge = transition.charge
    e, b = _amv_fields(field, opening.electric, opening.magnetic)
    prior_mesh_work = sum(
        (entries[i].work.stored - entries[i].work.before for i = 1:(start-1));
        init = zero(_CompositeQ),
    )
    _amr_maxwell_energy(field, e, b) ==
    saved.initial_energy + opening.splitting_work + opening.rounding_work + prior_mesh_work -
    opening.source.total_work ||
        throw(ArgumentError("adaptive Maxwell checkpoint source regrid opening energy differs"))
    latest = opening.latest
    if iszero(clock.step)
        latest === nothing && iszero(opening.splitting_work) && iszero(opening.rounding_work) ||
            throw(
                ArgumentError("unadvanced adaptive Maxwell checkpoint has a source macro witness"),
            )
    else
        latest !== nothing || throw(
            ArgumentError(
                "adaptive Maxwell checkpoint source regrid lacks its latest macro witness",
            ),
        )
        levels, _, _, _ = _amr_maxwell_schedule(field, st.dt, st._max_substeps)
        e0, b0 = _amv_fields(field, latest.electric, latest.magnetic)
        replay = _amr_maxwell_candidate(field, levels, st.dt, e0, b0, transition)
        isequal((opening.electric, opening.magnetic), (replay.electric, replay.magnetic)) &&
            isequal(latest.work, replay.work) &&
            isequal(opening.source.last_work, replay.source_work) || throw(
            ArgumentError(
                "adaptive Maxwell checkpoint pre-regrid source macro differs from replay",
            ),
        )
        if clock.step == 1
            isequal(
                (opening.splitting_work, opening.rounding_work, opening.source.total_work),
                (replay.work.splitting, replay.work.rounding, replay.source_work),
            ) || throw(ArgumentError("adaptive Maxwell checkpoint first source macro work differs"))
        end
    end
    _amv_publish!(field, opening.electric, opening.magnetic, zero(T), 0, zero(T), zero(_CompositeQ))
    candidate = nothing
    for i = start:length(entries)
        entry = entries[i]
        if i == length(entries)
            isequal(
                (field.electric, field.magnetic),
                (saved.opening_electric, saved.opening_magnetic),
            ) || throw(
                ArgumentError(
                    "adaptive Maxwell checkpoint last regrid opening differs from the source trail",
                ),
            )
        end
        next = CartesianAMRHierarchy(
            origin.nbase,
            origin.lengths,
            entry.refinements;
            periodic = origin.periodic_axes,
        )
        candidate = _amr_maxwell_regrid_candidate(
            field,
            origin,
            origin_mesh,
            mesh,
            next,
            st.dt,
            st._max_substeps,
            charge,
        )
        isequal(candidate.work, entry.work) &&
            isequal(candidate.fast_dt, entry.fast_dt) &&
            candidate.substeps == entry.substeps || throw(
            ArgumentError(
                "adaptive Maxwell checkpoint sourced transfer or retiming differs from replay",
            ),
        )
        field, mesh, charge = candidate.field, next, candidate.charge
    end
    candidate === nothing &&
        throw(ArgumentError("adaptive Maxwell sourced replay requires a transfer"))
    return candidate
end

function _amr_maxwell_prepare_hierarchy_checkpoint(
    saved,
    st::AdaptiveMaxwellMultirate{T};
    partition = nothing,
) where {T}
    sourced = st._source !== nothing
    fields = sourced ? _AMR_MAXWELL_SOURCED_REGRID_FIELDS : _AMR_MAXWELL_REGRID_FIELDS
    policy = sourced ? _AMR_MAXWELL_SOURCED_REGRID_POLICY : _AMR_MAXWELL_REGRID_POLICY
    version = sourced ? 4 : 3
    _validate_checkpoint_container(saved, fields)
    keys(saved) == fields &&
        saved.integrator === :adaptive_maxwell_multirate &&
        saved.schema_version === version &&
        saved.policy === policy &&
        saved.dt isa T &&
        isequal(saved.dt, st.dt) &&
        saved.retiming isa Vector{_AdaptiveMaxwellRetiming{T}} &&
        !isempty(saved.retiming) &&
        all(i -> isassigned(saved.retiming, i), eachindex(saved.retiming)) &&
        saved.opening_electric isa Vector{T} &&
        saved.opening_magnetic isa Vector{T} &&
        all(
            x -> x isa _CompositeQ && isfinite(x),
            (saved.initial_energy, saved.splitting_work, saved.rounding_work, saved.mesh_work),
        ) &&
        saved.initial_energy >= 0 ||
        throw(ArgumentError("adaptive Maxwell hierarchy checkpoint policy, layout or work differs"))
    history = st._hierarchy_changes
    origin = history === nothing ? _amr_maxwell_origin(st._field) : history.origin
    _ayt_check_numbering(saved.origin, st._field.topology)
    typeof(saved.origin) === typeof(origin) && isequal(saved.origin, origin) ||
        throw(ArgumentError("adaptive Maxwell hierarchy checkpoint origin mesh or medium differs"))
    origin_mesh = CartesianAMRHierarchy(
        origin.nbase,
        origin.lengths,
        origin.refinements;
        periodic = origin.periodic_axes,
    )
    timeline = _amr_maxwell_checkpoint_timeline(
        origin,
        origin_mesh,
        saved.retiming,
        st.dt,
        st._max_substeps,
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
    arrays =
        Any[endpoint.electric, endpoint.magnetic, saved.opening_electric, saved.opening_magnetic]
    if saved.latest !== nothing
        saved.latest isa _AdaptiveMaxwellMultirateStep{T} || throw(
            ArgumentError("adaptive Maxwell checkpoint needs an active-mesh macro opening phase"),
        )
        append!(arrays, (saved.latest.electric, saved.latest.magnetic))
    end
    if sourced
        _amr_maxwell_checkpoint_source_arrays!(arrays, saved.source)
        _amr_maxwell_validate_source_opening!(arrays, saved.source_opening, T)
    end
    _yee_check_independent_arrays(arrays)

    candidate = if sourced
        _amr_maxwell_replay_sourced_regrids(saved, st, origin, origin_mesh)
    else
        previous = _amr_maxwell_mesh_field(origin, origin_mesh, timeline.before)
        _amv_fields(previous, saved.opening_electric, saved.opening_magnetic)
        _amv_publish!(
            previous,
            saved.opening_electric,
            saved.opening_magnetic,
            zero(T),
            0,
            zero(T),
            zero(_CompositeQ),
        )
        _amr_maxwell_regrid_candidate(
            previous,
            origin,
            origin_mesh,
            timeline.before,
            timeline.mesh,
            st.dt,
            st._max_substeps,
        )
    end
    entry = last(saved.retiming)
    isequal(candidate.work, entry.work) &&
        isequal(candidate.fast_dt, entry.fast_dt) &&
        candidate.substeps == entry.substeps &&
        isequal(_amr_maxwell_level_layout(candidate.levels), saved.levels) ||
        throw(ArgumentError("adaptive Maxwell checkpoint target schedule or transfer work differs"))

    field = candidate.field
    plan = _amrp_checkpoint_partition(partition, field)
    _validate_checkpoint_state(endpoint, field)
    count, remainder = divrem(endpoint.step, candidate.substeps)
    iszero(remainder) && (
        iszero(count) ? saved.latest === nothing :
        saved.latest !== nothing && isequal(endpoint.last_dt, candidate.fast_dt)
    ) || throw(
        ArgumentError("adaptive Maxwell checkpoint endpoint is outside the new macro schedule"),
    )
    clock = _amr_maxwell_segment_clock(timeline.clock, candidate.fast_dt, candidate.substeps, count)
    if iszero(clock.step)
        iszero(saved.splitting_work) && iszero(saved.rounding_work) ||
            throw(ArgumentError("unadvanced adaptive Maxwell checkpoint has evolution work"))
    end
    transition =
        sourced ?
        _amr_maxwell_checkpoint_transition(field, saved.source, endpoint.step; retimed = true) :
        nothing
    source_work = sourced ? saved.source.total_work : zero(_CompositeQ)
    e, b = _amv_fields(field, endpoint.electric, endpoint.magnetic)
    energy =
        plan === nothing ? _amr_maxwell_energy(field, e, b) : _amrp_admit_field(field, plan, e, b)
    energy ==
    saved.initial_energy + saved.splitting_work + saved.rounding_work + saved.mesh_work -
    source_work ||
        throw(ArgumentError("adaptive Maxwell checkpoint cumulative physical energy differs"))

    if iszero(count)
        isequal((endpoint.electric, endpoint.magnetic), (field.electric, field.magnetic)) ||
            throw(ArgumentError("adaptive Maxwell checkpoint fields differ from the latest regrid"))
        if sourced
            opening = saved.source_opening
            isequal(transition.charge, candidate.charge) && isequal(
                (saved.splitting_work, saved.rounding_work, source_work),
                (opening.splitting_work, opening.rounding_work, opening.source.total_work),
            ) || throw(ArgumentError("adaptive Maxwell checkpoint retimed charge or work differs"))
        end
    else
        latest = saved.latest
        if count == 1
            isequal((latest.electric, latest.magnetic), (field.electric, field.magnetic)) || throw(
                ArgumentError(
                    "adaptive Maxwell checkpoint first macro opening differs from the regrid",
                ),
            )
            if sourced
                isequal(transition.opening, candidate.charge) || throw(
                    ArgumentError(
                        "adaptive Maxwell checkpoint first macro charge differs from the regrid",
                    ),
                )
            end
        end
        e0, b0 = _amv_fields(field, latest.electric, latest.magnetic)
        replay = _amr_maxwell_candidate(
            field,
            candidate.levels,
            st.dt,
            e0,
            b0,
            transition;
            partition = plan,
        )
        isequal((endpoint.electric, endpoint.magnetic), (replay.electric, replay.magnetic)) &&
            isequal(latest.work, replay.work) &&
            isequal(endpoint.last_roundoff_work, replay.work.rounding) &&
            (!sourced || isequal(saved.source.last_work, replay.source_work)) || throw(
            ArgumentError("adaptive Maxwell checkpoint active-mesh macro differs from replay"),
        )
        if count == 1 && sourced
            opening = saved.source_opening
            isequal(
                (saved.splitting_work, saved.rounding_work, source_work),
                (
                    opening.splitting_work + replay.work.splitting,
                    opening.rounding_work + replay.work.rounding,
                    opening.source.total_work + replay.source_work,
                ),
            ) ||
                throw(ArgumentError("adaptive Maxwell checkpoint first retimed macro work differs"))
        elseif clock.step == 1
            # All transfers preceded the first vacuum macro. They contribute mesh work only.
            isequal(saved.splitting_work, replay.work.splitting) &&
                isequal(saved.rounding_work, replay.work.rounding) ||
                throw(ArgumentError("adaptive Maxwell checkpoint first retimed macro work differs"))
        end
    end
    return merge(candidate, (partition = plan,))
end

_amr_maxwell_source_from_checkpoint(saved) = _AdaptiveMaxwellMultirateSource(
    copy(saved.charge),
    saved.impulse === nothing ? nothing : copy(saved.impulse),
    saved.last_work,
    saved.total_work,
)

function _amr_maxwell_restore_hierarchy!(st, saved; partition = nothing)
    candidate = _amr_maxwell_prepare_hierarchy_checkpoint(saved, st; partition)
    levels = candidate.levels::Vector{_AdaptiveMaxwellLevel}
    endpoint = saved.field
    reservoir = st._source
    source, source_opening = if reservoir === nothing
        nothing, nothing
    else
        opening = saved.source_opening
        witness = _AdaptiveMaxwellSourceRegrid(
            opening.first_transfer,
            copy(opening.electric),
            copy(opening.magnetic),
            deepcopy(opening.latest),
            _amr_maxwell_source_from_checkpoint(opening.source),
            opening.splitting_work,
            opening.rounding_work,
        )
        _amr_maxwell_source_from_checkpoint(saved.source), witness
    end
    history = _AdaptiveMaxwellHierarchyChanges(
        deepcopy(saved.origin),
        deepcopy(saved.retiming),
        copy(saved.opening_electric),
        copy(saved.opening_magnetic),
        deepcopy(saved.mesh_work),
        source_opening,
    )
    initial, splitting, rounding =
        deepcopy((saved.initial_energy, saved.splitting_work, saved.rounding_work))
    latest = deepcopy(saved.latest)
    _amv_publish!(
        candidate.field,
        endpoint.electric,
        endpoint.magnetic,
        endpoint.time,
        endpoint.step,
        endpoint.last_dt,
        deepcopy(endpoint.last_roundoff_work),
    )
    st._field, st._levels, st._fast_dt, st._substeps =
        candidate.field, levels, candidate.fast_dt, candidate.substeps
    st.initial_energy, st.splitting_work, st.rounding_work = initial, splitting, rounding
    st._latest, st._hierarchy_changes = latest, history
    st._partition = candidate.partition
    if reservoir !== nothing && source !== nothing
        reservoir.charge, reservoir.impulse = source.charge, source.impulse
        reservoir.last_work, reservoir.total_work = source.last_work, source.total_work
    end
    return st
end
