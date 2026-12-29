const _TSE_CHECKPOINT_KEYS = (
    :integrator,
    :schema,
    :phase,
    :configuration,
    :motion,
    :opening,
    :ell,
    :provenance,
    :time,
    :step,
    :last_dt,
    :opening_time,
    :initial_energy,
    :work,
    :report,
)
const _TSE_SPECULAR_CHECKPOINT_KEYS = (_TSE_CHECKPOINT_KEYS..., :wall_rounding, :wall_contacts)
const _TSE_RESTITUTION_CHECKPOINT_KEYS = (_TSE_SPECULAR_CHECKPOINT_KEYS..., :restitution)
const _TSE_TANGENTIAL_CHECKPOINT_KEYS = (_TSE_RESTITUTION_CHECKPOINT_KEYS..., :angular_history)
const _TSE_ABSORPTION_CHECKPOINT_KEYS = (_TSE_SPECULAR_CHECKPOINT_KEYS..., :absorption)
const _TSE_THERMO_COLLECTOR_CHECKPOINT_KEYS = (_TSE_RESTITUTION_CHECKPOINT_KEYS..., :absorption)

function _tse_wall_checkpoint_policy(st)
    _tse_reflects(st) || return (1, _TSE_CHECKPOINT_KEYS)
    _tse_mixed_thermal(st) && return (7, _TSE_THERMO_COLLECTOR_CHECKPOINT_KEYS)
    st._absorbing_facets === nothing || return (6, _TSE_ABSORPTION_CHECKPOINT_KEYS)
    st._thermal_wall === nothing || return (5, _TSE_TANGENTIAL_CHECKPOINT_KEYS)
    _tse_has_tangential(st) && return (4, _TSE_TANGENTIAL_CHECKPOINT_KEYS)
    return _tse_has_restitution(st) ? (3, _TSE_RESTITUTION_CHECKPOINT_KEYS) :
           (2, _TSE_SPECULAR_CHECKPOINT_KEYS)
end

function _tse_checkpoint_policy(st)
    schema, keys = _tse_wall_checkpoint_policy(st)
    # Imported ordering and point ownership are part of the accepted phase.
    offset = st.mesh._imported === nothing ? 0 : 7
    return schema + offset, keys
end

_tse_saved_wall_totals(saved) =
    (get(saved, :wall_rounding, zero(_CompositeQ)), get(saved, :wall_contacts, 0))

function _tse_checkpoint_phase_storage(
    st::ToroidalSolidElectrostaticPIC{T},
    phase,
    slots = nothing,
) where {T}
    phase isa _TSEPhase{T} && length(phase.motion) == length(st.owners) ||
        throw(ArgumentError("solid toroidal checkpoint canonical phase differs"))
    n = length(st.potential)
    length(phase.potential) == length(phase.charge) == n &&
        all(isfinite, phase.potential) &&
        all(_sce_q_finite, phase.charge) &&
        haskey(phase.field, :wall_reaction) &&
        phase.field.wall_reaction isa Vector{_CompositeQ} &&
        length(phase.field.wall_reaction) == n - st.mesh.free ||
        throw(ArgumentError("solid toroidal checkpoint field storage differs"))
    for (k, row) in enumerate(phase.motion)
        count = length(slots === nothing ? st._weights[k] : slots[k])
        all(v -> length(v) == count && all(isfinite, v), (row.x..., row.radial, row.axial)) &&
            all(turn -> 0 <= turn < 1, row.x[3]) ||
            throw(ArgumentError("solid toroidal checkpoint particle layout, range or turn differs"))
    end
    return nothing
end

function _tse_checkpoint_arrays!(arrays, phase)
    push!(arrays, phase.motion, phase.potential, phase.charge, phase.field.wall_reaction)
    for row in phase.motion
        push!(arrays, row.x..., row.radial, row.axial)
    end
    return nothing
end

function _tse_checkpoint_graph(st, saved)
    arrays = Any[saved.ell, saved.provenance]
    append!(arrays, saved.ell)
    for record in saved.provenance
        push!(arrays, record.id, record.tag)
    end
    _tse_checkpoint_arrays!(arrays, saved.motion)
    saved.opening === nothing || _tse_checkpoint_arrays!(arrays, saved.opening)
    if _tse_has_restitution(st)
        push!(arrays, saved.restitution)
        saved.report === nothing || push!(arrays, saved.report.restitution)
    end
    if saved.report isa _TSEThermalStepReport
        push!(arrays, saved.report.contacts)
    end
    if _tse_has_angular_wall(st)
        opening = saved.angular_history.opening_ell
        if opening !== nothing
            push!(arrays, opening)
            append!(arrays, opening)
        end
    end
    if st._absorbing_facets !== nothing
        state = saved.absorption::_TSEAbsorptionState
        push!(arrays, state.slots, state.seed_provenance, state.facets, state.surface_charge)
        append!(arrays, state.slots)
        for record in state.seed_provenance
            push!(arrays, record.id, record.tag)
        end
        if state.opening_slots !== nothing
            state.opening_ell === nothing &&
                throw(ArgumentError("solid toroidal opening slots lack angular momentum"))
            push!(arrays, state.opening_slots, state.opening_ell)
            append!(arrays, state.opening_slots)
            append!(arrays, state.opening_ell)
        end
        if saved.report !== nothing
            report = saved.report
            push!(
                arrays,
                report.absorbed,
                report.facets,
                report.surface_charge,
                report.weak_charge_transport,
            )
            if report isa _TSEThermoCollectorStepReport
                push!(arrays, report.thermal_contacts)
            end
        end
    end
    _tah_independent(arrays)

    objects = IdDict{Any,Nothing}()
    live = AbstractArray[]
    function record(value)
        if (ismutable(value) || value isa AbstractArray) && !haskey(objects, value)
            objects[value] = nothing
            value isa AbstractArray && push!(live, value)
        end
        return nothing
    end
    _visit_checkpoint_objects(record, st; backing = record, record = (v, _, _) -> record(v))
    function reject_overlap(value)
        (ismutable(value) || value isa AbstractArray) || return nothing
        haskey(objects, value) &&
            throw(ArgumentError("solid toroidal checkpoint retains live storage"))
        value isa AbstractArray &&
            any(a -> _particle_arrays_mightalias(value, a), live) &&
            throw(ArgumentError("solid toroidal checkpoint overlaps live arrays"))
        return nothing
    end
    _visit_checkpoint_objects(
        reject_overlap,
        saved;
        backing = reject_overlap,
        record = (v, _, _) -> reject_overlap(v),
    )
    return nothing
end

function _tse_checkpoint_admission(saved, st::ToroidalSolidElectrostaticPIC{T}) where {T}
    schema, expected_keys = _tse_checkpoint_policy(st)
    saved isa NamedTuple &&
        keys(saved) == expected_keys &&
        saved.integrator === :toroidal_solid_electrostatic &&
        saved.schema === schema &&
        saved.phase === :synchronous_axial_momentum_v2 &&
        typeof(saved.configuration) === typeof(st._configuration) &&
        isequal(saved.configuration, st._configuration) ||
        throw(ArgumentError("unsupported solid toroidal checkpoint family or fixed configuration"))
    saved.time isa T &&
        saved.last_dt isa T &&
        saved.opening_time isa T &&
        saved.step isa Int &&
        all(isfinite, (saved.time, saved.last_dt, saved.opening_time)) &&
        saved.step >= 0 &&
        _sce_q_finite(saved.initial_energy) &&
        saved.initial_energy >= 0 &&
        saved.work isa NTuple{4,_CompositeQ} &&
        all(_sce_q_finite, saved.work) ||
        throw(ArgumentError("solid toroidal checkpoint clock or energy ledger differs"))
    wall_rounding, wall_contacts = _tse_saved_wall_totals(saved)
    _tse_check_wall_history(
        st,
        saved.step,
        saved.report,
        wall_rounding,
        wall_contacts,
        get(saved, :restitution, nothing),
    )
    if saved.report isa _TSEThermalStepReport
        saved.report.duration == _exact_rational(saved.last_dt) || throw(
            ArgumentError("solid toroidal thermal checkpoint differs from its completed timestep"),
        )
    end
    if iszero(saved.step)
        isequal(saved.time, zero(T)) &&
            isequal(saved.last_dt, zero(T)) &&
            isequal(saved.opening_time, zero(T)) &&
            saved.opening === nothing &&
            all(iszero, saved.work) ||
            throw(ArgumentError("unadvanced solid toroidal checkpoint has completed-step state"))
    else
        0 < saved.last_dt <= saved.time &&
            0 <= saved.opening_time < saved.time &&
            isequal(saved.opening_time + saved.last_dt, saved.time) &&
            saved.step - 1 <= _fixed_clock_bits(saved.opening_time) &&
            (saved.step == 1 ? isequal(saved.opening_time, zero(T)) : saved.opening_time > 0) &&
            saved.opening isa _TSEPhase{T} ||
            throw(ArgumentError("advanced solid toroidal checkpoint lacks its opening phase"))
    end
    count = length(st.owners)
    absorption = get(saved, :absorption, nothing)
    opening_slots = nothing
    if st._absorbing_facets !== nothing
        absorption isa _TSEAbsorptionState ||
            throw(ArgumentError("solid toroidal checkpoint lacks its absorbing wall state"))
        _tse_validate_absorption_slots(st, absorption.slots)
        if saved.opening !== nothing
            opening_slots = absorption.opening_slots
            _tse_validate_absorption_slots(st, opening_slots)
        end
    end
    slots = _tse_absorption_slots(absorption)
    saved.ell isa Vector{Vector{_CompositeQ}} &&
        length(saved.ell) == count &&
        saved.provenance isa Vector &&
        length(saved.provenance) == count || throw(
        ArgumentError("solid toroidal checkpoint angular momentum or population layout differs"),
    )
    for (k, record) in enumerate(saved.provenance)
        n = length(slots === nothing ? st._weights[k] : slots[k])
        record isa NamedTuple &&
            keys(record) == (:id, :tag) &&
            record.id isa Vector{UInt64} &&
            record.tag isa Vector{UInt32} &&
            length(record.id) == length(record.tag) == length(saved.ell[k]) == n &&
            all(_sce_q_finite, saved.ell[k]) || throw(
            ArgumentError(
                "solid toroidal checkpoint angular momentum or marker provenance differs",
            ),
        )
    end
    _tse_check_angular_history(
        st,
        saved.step,
        saved.ell,
        get(saved, :angular_history, nothing),
        saved.report,
        get(saved, :restitution, nothing),
    )
    _tse_checkpoint_phase_storage(st, saved.motion, slots)
    saved.opening === nothing || _tse_checkpoint_phase_storage(st, saved.opening, opening_slots)
    if absorption !== nothing
        _tse_check_absorption(
            st,
            saved.motion,
            saved.opening,
            saved.ell,
            absorption,
            saved.report,
            saved.step,
            saved.last_dt,
            wall_contacts,
            get(saved, :restitution, nothing),
        )
        _tse_check_absorption_provenance(absorption, saved.provenance)
    end
    _tse_checkpoint_graph(st, saved)
    return nothing
end

function _tse_checkpoint_fields(st, phase, slots = nothing)
    Q = _exact_rational
    charge = _tse_charge(st, phase.motion, slots)
    charge == phase.charge ||
        throw(ArgumentError("solid toroidal checkpoint charge differs from barycentric deposition"))
    tolerance = Q(st.atol) + Q(st.rtol) * maximum(abs, view(charge, 1:st.mesh.free))
    receipt = _tsm_poisson_receipt(
        st.mesh,
        phase.potential,
        charge,
        Q(st.epsilon),
        zero(eltype(st.potential)),
        tolerance,
    )
    isequal(receipt, phase.field) ||
        throw(ArgumentError("solid toroidal checkpoint Poisson receipt differs"))
    return nothing
end

function _tse_same_phase(a, b)
    isequal(a.potential, b.potential) &&
        isequal(a.charge, b.charge) &&
        isequal(a.field, b.field) &&
        length(a.motion) == length(b.motion) || return false
    return all(zip(a.motion, b.motion)) do (u, v)
        isequal(u.x, v.x) && isequal(u.radial, v.radial) && isequal(u.axial, v.axial)
    end
end

function _tse_checkpoint_data(saved, st)
    phase, angular = saved.motion, saved.ell
    wall_totals = _tse_saved_wall_totals(saved)
    restitution = get(saved, :restitution, nothing)
    angular_history = get(saved, :angular_history, nothing)
    absorption = get(saved, :absorption, nothing)
    slots = _tse_absorption_slots(absorption)
    _tse_checkpoint_fields(st, phase, slots)
    if saved.opening !== nothing
        if absorption === nothing
            _tse_checkpoint_fields(st, saved.opening)
            opening_ell =
                angular_history === nothing ? angular :
                angular_history.opening_ell::Vector{Vector{_CompositeQ}}
            expected, expected_ell, report = _tse_advance(
                st,
                saved.opening,
                opening_ell,
                saved.last_dt;
                thermal_step = saved.step,
            )
        else
            _tse_checkpoint_fields(st, saved.opening, absorption.opening_slots)
            expected, expected_ell, expected_slots, report = _tse_advance_absorbing(
                st,
                saved.opening,
                absorption.opening_ell,
                absorption.opening_slots,
                absorption.seed_provenance,
                saved.last_dt;
                thermal_step = saved.step,
            )
            expected_slots == slots ||
                throw(ArgumentError("solid toroidal checkpoint live slots differ from replay"))
        end
        _tse_same_phase(expected, phase) &&
            isequal(expected_ell, angular) &&
            isequal(report, saved.report) || throw(
            ArgumentError("solid toroidal checkpoint latest flight or work differs from replay"),
        )
        (
            saved.step != 1 || (
                saved.work == _tse_work(report) &&
                saved.initial_energy == sum(_tse_base_report(report).before) &&
                wall_totals == _tse_wall_totals(report) &&
                (restitution === nothing || restitution == report.restitution)
            )
        ) || throw(ArgumentError("solid toroidal checkpoint first-step work differs"))
    end
    _tse_kinetic(st, phase.motion, angular, slots) + phase.field.energy - saved.initial_energy ==
    sum(saved.work) + _tse_total_wall_energy(first(wall_totals), restitution, absorption) ||
        throw(ArgumentError("solid toroidal checkpoint cumulative work differs"))
    _tse_field_history(phase, saved.initial_energy, saved.work)
    return _tse_prepared_velocities(st, phase, angular)
end

function _validate_checkpoint_state(saved, st::ToroidalSolidElectrostaticPIC)
    _tse_checkpoint_admission(saved, st)
    _tse_checkpoint_data(saved, st)
    return nothing
end

function _tse_checkpoint_snapshot(st, species)
    current = _tse_ready(st, species)
    schema, _ = _tse_checkpoint_policy(st)
    result = (
        integrator = :toroidal_solid_electrostatic,
        schema = schema,
        phase = :synchronous_axial_momentum_v2,
        configuration = st._configuration,
        motion = current,
        opening = st._opening,
        ell = st._ell,
        provenance = [(id = p.id, tag = p.tag) for p in species],
        time = st.time,
        step = st.step,
        last_dt = st.last_dt,
        opening_time = st.opening_time,
        initial_energy = st.initial_energy,
        work = st.cumulative_work,
        report = st.last_report,
    )
    if _tse_reflects(st)
        result = merge(
            result,
            (wall_rounding = st.cumulative_wall_rounding, wall_contacts = st.wall_contacts),
        )
    end
    if _tse_has_restitution(st)
        result = merge(result, (restitution = st._restitution,))
    end
    if _tse_has_angular_wall(st)
        result = merge(result, (angular_history = st._tangential_history,))
    end
    if st._absorbing_facets !== nothing
        result = merge(result, (absorption = st._absorption,))
    end
    return deepcopy(result)
end

function _tse_restore_checkpoint!(st, species, incoming)
    _tse_storage(st, species)
    _tse_checkpoint_admission(incoming, st)
    saved = deepcopy(incoming)
    velocity = _tse_checkpoint_data(saved, st)
    absorption = get(saved, :absorption, nothing)
    if absorption === nothing
        for (population, record) in zip(st.owners, saved.provenance)
            copyto!(population.id, record.id)
            copyto!(population.tag, record.tag)
        end
    end
    return _tse_publish!(
        st,
        saved.motion,
        saved.ell,
        velocity,
        saved.opening,
        saved.time,
        saved.step,
        saved.last_dt,
        saved.opening_time,
        saved.initial_energy,
        saved.work,
        _tse_saved_wall_totals(saved),
        saved.report,
        get(saved, :restitution, nothing),
        get(saved, :angular_history, nothing),
        absorption,
    )
end

function _checkpoint_state(st::ToroidalSolidElectrostaticPIC, species::AbstractVector = st.owners)
    _tse_acquire(st)
    try
        state = _tse_checkpoint_snapshot(st, species)
        _validate_checkpoint_state(state, st)
        return state
    finally
        st._busy[] = false
    end
end

function _restore_checkpoint_state!(
    st::ToroidalSolidElectrostaticPIC,
    species::AbstractVector,
    incoming,
)
    _tse_acquire(st)
    try
        return _tse_restore_checkpoint!(st, species, incoming)
    finally
        st._busy[] = false
    end
end
_restore_checkpoint_state!(st::ToroidalSolidElectrostaticPIC, incoming) =
    _restore_checkpoint_state!(st, st.owners, incoming)

function save_checkpoint(
    path::AbstractString,
    st::ToroidalSolidElectrostaticPIC,
    species::AbstractVector = st.owners,
)
    _tse_acquire(st)
    try
        return _save_checkpoint(path, st, _tse_checkpoint_snapshot(st, species))
    finally
        st._busy[] = false
    end
end

function load_checkpoint!(
    st::ToroidalSolidElectrostaticPIC,
    species::AbstractVector,
    path::AbstractString,
)
    return _restore_checkpoint_state!(st, species, deserialize(path))
end
load_checkpoint!(st::ToroidalSolidElectrostaticPIC, path::AbstractString) =
    load_checkpoint!(st, st.owners, path)

function _tse_archive_boundary(st)
    _tse_mixed_thermal(st) &&
        return "grounded toroidal polygon with collecting and diffuse thermal facets"
    st._absorbing_facets === nothing ||
        return "grounded toroidal polygon with stationary collecting and specular facets"
    st._thermal_wall === nothing ||
        return "grounded toroidal polygon; stationary diffuse thermal emission"
    _tse_has_tangential(st) && return "grounded toroidal polygon; stationary tangential restitution"
    _tse_has_restitution(st) && return "grounded toroidal polygon; stationary passive restitution"
    return st.particle_boundary === :specular ?
           "grounded toroidal polygon; stationary specular facets" :
           "grounded toroidal polygon; reject outward particle flights"
end

function archive_run(
    path::AbstractString,
    st::ToroidalSolidElectrostaticPIC,
    species::AbstractVector = st.owners;
    rng_seed::Integer = 0,
    normalization::AbstractString = "coherent electrostatic; regular toroidal chart, Cartesian velocity",
    boundary_desc::AbstractString = _tse_archive_boundary(st),
    kwargs...,
)
    _tse_acquire(st)
    try
        return _archive_run(
            path,
            st,
            _tse_checkpoint_snapshot(st, species);
            rng_seed,
            normalization,
            boundary_desc,
            kwargs...,
        )
    finally
        st._busy[] = false
    end
end

function load_archive!(
    st::ToroidalSolidElectrostaticPIC,
    species::AbstractVector,
    path::AbstractString,
)
    return _restore_checkpoint_state!(st, species, load_run(path).state)
end
load_archive!(st::ToroidalSolidElectrostaticPIC, path::AbstractString) =
    load_archive!(st, st.owners, path)
