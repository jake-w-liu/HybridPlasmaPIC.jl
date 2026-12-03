const _ACE_PHASE_FIELDS = (
    :time,
    :step,
    :last_dt,
    :epoch_start_time,
    :epoch_start_step,
    :regrid_count,
    :initial_energy,
    :field_defect,
    :kick_defect,
    :trajectory_defect,
    :physical_defect,
    :mesh_work,
    :last_regrid_report,
)
const _ACE_CHECKPOINT_HEADER_FIELDS =
    (:integrator, :schema_version, :configuration, :phase, :initialized, :current)
const _ACE_PHYSICAL_FIELDS = (:refinements, :species, :phi, :last_solve_report, :last_step_report)
function _ace_checkpoint_kind(st, transitioned = st._neumann_transition !== nothing)
    transitioned && return :neumann_transition_adaptive_composite_es
    _acq_full_tensor_material(st._material) && return :tensor_dielectric_adaptive_composite_es
    _acq_orthotropic_material(st._material) && return :orthotropic_dielectric_adaptive_composite_es
    _ace_profiled_neumann(st) && return :profiled_flux_neumann_adaptive_composite_es
    st.neumann_flux === nothing || return :flux_neumann_adaptive_composite_es
    st._material === nothing || return :dielectric_adaptive_composite_es
    st.electrode_corners === nothing || return :corner_biased_adaptive_composite_es
    any(st.mesh.neumann_axes) && return :neumann_adaptive_composite_es
    _ace_electrode_active(st) && return :biased_adaptive_composite_es
    st.mesh.periodic && return :periodic_adaptive_composite_es
    any(st.mesh.periodic_axes) && return :mixed_adaptive_composite_es
    return :adaptive_composite_es
end
function _ace_checkpoint_version(st, transitioned = st._neumann_transition !== nothing)
    transitioned && return 10
    _acq_full_tensor_material(st._material) && return 9
    _acq_orthotropic_material(st._material) && return 8
    _ace_profiled_neumann(st) && return 7
    st.neumann_flux === nothing || return 6
    st._material === nothing || return 5
    st.electrode_corners === nothing || return 4
    any(st.mesh.neumann_axes) && return 3
    return _ace_electrode_active(st) ? 2 : 1
end
function _ace_checkpoint_phase_fields(st, transitioned = st._neumann_transition !== nothing)
    fields = _ACE_PHASE_FIELDS
    if _ace_electrode_active(st)
        fields = (fields..., :initial_electrode_voltage_energy)
        _ace_dielectric_electrode(st) && (fields = (fields..., :electrode_regrid_offset))
    end
    return transitioned ? (fields..., :neumann_transition) : fields
end
const _ACE_HISTORY_FIELDS =
    (:epoch_start_time, :epoch_start_step, :global_time, :global_step, :last_dt, :state)
function _ace_keys(record, names)
    _validate_checkpoint_container(record, names)
    keys(record) == names ||
        throw(ArgumentError("adaptive composite checkpoint has noncanonical or unsupported fields"))
    return nothing
end
function _ace_particle_record(ps)
    return (
        x = map(copy, ps.x),
        v = map(copy, ps.v),
        weight = copy(ps.weight),
        id = copy(ps.id),
        tag = copy(ps.tag),
        q = ps.q,
        m = ps.m,
    )
end
_ace_work_field_key(flux) = _ace_profiled_neumann(flux) ? :prior_work_phi : :prior_electrode_phi
function _ace_physical_payload(state, st)
    core = (
        refinements = state.mesh.refinements,
        species = [_ace_particle_record(ps) for ps in state.species],
        phi = copy(state.phi),
        last_solve_report = deepcopy(state.solve_report),
        last_step_report = deepcopy(state.step_report),
    )
    if _camr_has_gauge(state.mesh)
        core = merge(core, (background_density = deepcopy(state.background_density),))
    end
    if _ace_carries_transport(st)
        core = merge(core, (transport = deepcopy(state.transport),))
    end
    if _ace_electrode_active(st)
        core = merge(core, (last_electrode_work = deepcopy(state.last_electrode_work),))
    end
    if _ace_retains_work_field(st)
        key, previous = _ace_work_field_key(st.neumann_flux), state.prior_work_phi
        entry = NamedTuple{(key,)}((previous === nothing ? nothing : copy(previous),))
        core = merge(core, entry)
    end
    return core
end
# Structural role inventory deliberately ignores numerical values: old destination
# particles/fields/phase may be stale when a valid incoming record replaces them.
function _ace_payload_arrays(
    record,
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    flux = st.neumann_flux,
) where {D,T}
    fields = _ACE_PHYSICAL_FIELDS
    _camr_has_gauge(st.mesh) && (fields = (fields..., :background_density))
    _ace_carries_transport(st, flux) && (fields = (fields..., :transport))
    electrode = _ace_electrode_active(st)
    electrode && (fields = (fields..., :last_electrode_work))
    work_field = _ace_retains_work_field(st, flux) ? _ace_work_field_key(flux) : nothing
    work_field === nothing || (fields = (fields..., work_field))
    _ace_keys(record, fields)
    electrode &&
        !_sce_q_finite(record.last_electrode_work) &&
        throw(ArgumentError("adaptive composite saved electrode work must be finite"))
    record.refinements isa Tuple &&
        record.species isa Vector &&
        length(record.species) == length(st._factors) &&
        record.phi isa Vector{T} ||
        throw(ArgumentError("adaptive composite physical payload layout differs"))
    arrays = Any[record.phi]
    previous = work_field === nothing ? nothing : getproperty(record, work_field)
    if previous !== nothing
        previous isa Vector{T} ||
            throw(ArgumentError("adaptive composite saved prior work field type differs"))
        push!(arrays, previous)
    end
    for ps in record.species
        _ace_keys(ps, _CHECKPOINT_PARTICLE_FIELDS)
        ps.x isa NTuple{D,Vector{T}} &&
            ps.v isa NTuple{3,Vector{T}} &&
            ps.weight isa Vector{T} &&
            ps.id isa Vector{UInt64} &&
            ps.tag isa Vector{UInt32} &&
            ps.q isa T &&
            ps.m isa T || throw(
            ArgumentError(
                "adaptive composite particle record needs ordinary exact-type vectors/scalars",
            ),
        )
        n = length(ps.weight)
        for array in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            length(array) == n && axes(array, 1) == Base.OneTo(n) ||
                throw(DimensionMismatch("adaptive composite saved particle component sizes differ"))
            push!(arrays, array)
        end
    end
    record.last_solve_report isa AdaptiveCompositeESSolveReport{T} ||
        throw(ArgumentError("adaptive composite saved solve receipt type differs"))
    if record.last_step_report !== nothing
        record.last_step_report isa AdaptiveCompositeESStepReport{D,T} ||
            throw(ArgumentError("adaptive composite saved step receipt type differs"))
        push!(arrays, record.last_step_report.crossings)
    end
    if _camr_has_gauge(st.mesh)
        record.background_density isa _CompositeQ ||
            throw(ArgumentError("gauged physical background density requires original Q"))
    end
    if _ace_carries_transport(st, flux) && record.transport !== nothing
        record.transport isa _PeriodicCompositeTransport{D,T} ||
            throw(ArgumentError("adaptive composite saved transport type differs"))
        append!(arrays, _pacc_transport_arrays(record.transport))
    end
    return arrays
end
function _ace_history_arrays(history, st)
    _ace_keys(history, _ACE_HISTORY_FIELDS)
    return _ace_payload_arrays(history.state, st)
end
function _ace_prepare_payload(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    record,
    flux = st.neumann_flux,
) where {D,T}
    _ace_independent(_ace_payload_arrays(record, st, flux))
    all(a -> a isa Tuple{Int,NTuple{D,Int}}, record.refinements) ||
        throw(ArgumentError("adaptive composite saved cell addresses require canonical Int tuples"))
    mesh = _camr_rebuild(st.mesh, record.refinements)
    isequal(record.refinements, mesh.refinements) ||
        throw(ArgumentError("adaptive composite saved refinement order is not canonical"))
    populations = _ElectrostaticHostParticle{D,T}[]
    for particle in record.species
        push!(populations, _checkpoint_species(particle, Val(D), T))
    end
    _ace_values(mesh, populations, st._factors)
    private = _ace_copy(populations, Val(D), T)
    phi = copy(record.phi)
    length(phi) == length(mesh.free) && all(isfinite, phi) ||
        throw(ArgumentError("adaptive composite saved potential is invalid"))
    operator = _ace_operator(st, mesh, flux)
    source = _ace_source(st, mesh, private, flux)
    previous =
        _ace_retains_work_field(st, flux) ?
        deepcopy(getproperty(record, _ace_work_field_key(flux))) : nothing
    state = _AdaptiveCompositePhysical{D,T}(
        mesh,
        operator,
        private,
        phi,
        _acc_bins(private, mesh),
        deepcopy(record.last_solve_report),
        deepcopy(record.last_step_report),
        _ace_carries_transport(st, flux) ? deepcopy(record.transport) : nothing,
        _camr_has_gauge(st.mesh) ? deepcopy(record.background_density) : nothing,
        _acq_electrode_energy(operator, phi, source.total),
        _ace_electrode_active(st) ? deepcopy(record.last_electrode_work) : zero(_CompositeQ),
        previous,
    )
    _ace_independent(_ace_physical_arrays(state))
    _ace_physical_values(st, state, source; flux)
    return state
end
function _ace_validate_history(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    history,
    current,
    phase,
) where {D,T}
    history isa NamedTuple ||
        throw(ArgumentError("adaptive composite empty epoch lost its preceding physical payload"))
    _ace_history_arrays(history, st)
    et, en, t, n, h = history.epoch_start_time,
    history.epoch_start_step,
    history.global_time,
    history.global_step,
    history.last_dt
    et isa T &&
        t isa T &&
        h isa T &&
        en isa Int &&
        n isa Int &&
        isfinite(et) &&
        isfinite(t) &&
        isfinite(h) &&
        _stored_nonnegative(et) &&
        _stored_positive(t) &&
        _stored_positive(h) &&
        0 <= en < n &&
        et < t &&
        h <= t &&
        isequal(t, phase.time) &&
        n == phase.step &&
        isequal(h, phase.last_dt) &&
        (iszero(en) ? _particle_stored_zero(et) : _stored_positive(et) && h <= et) ||
        throw(ArgumentError("adaptive composite retained history epoch/global clock differs"))
    previous = _ace_prepare_payload(st, history.state)
    _ace_step_report(st, previous, t, n, h, et, en)
    _ace_species_equal(previous.species, current.species) || throw(
        ArgumentError(
            "adaptive composite retained ending particles differ from unchanged current particles",
        ),
    )
    return nothing
end

const _ACE_TRANSITION_FIELDS = (:before_flux, :before, :after_phi, :after_solve_report, :report)
const _ACE_TRANSITION_WORK_FIELDS = (
    :field_before,
    :field_after,
    :neumann_work,
    :electrode_work,
    :residual_work,
    :electrode_reference_jump,
)

function _ace_transition_arrays(transition, st::AdaptiveCompositeElectrostaticPIC{D,T}) where {D,T}
    _ace_keys(transition, _ACE_TRANSITION_FIELDS)
    flux = transition.before_flux
    flux isa Union{Nothing,NTuple{D,NTuple{2,_AcqNeumannFaceFlux}}} ||
        throw(ArgumentError("adaptive composite saved preceding Neumann profile type differs"))
    before = transition.before
    _ace_keys(before, _ACE_HISTORY_FIELDS)
    arrays = _ace_payload_arrays(before.state, st, flux)
    transition.after_phi isa Vector{T} &&
        transition.after_solve_report isa AdaptiveCompositeESSolveReport{T} ||
        throw(ArgumentError("adaptive composite Neumann ending field layout differs"))
    _ace_keys(transition.report, _ACE_TRANSITION_WORK_FIELDS)
    all(_sce_q_finite, transition.report) ||
        throw(ArgumentError("adaptive composite Neumann transition work must be finite"))
    push!(arrays, transition.after_phi)
    return arrays
end

function _ace_replay_neumann_transition(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    current,
    phase,
) where {D,T}
    transition = phase.neumann_transition
    old_flux = transition.before_flux
    canonical = _ace_neumann_configuration(st.mesh, old_flux)
    typeof(canonical) === typeof(old_flux) && isequal(canonical, old_flux) ||
        throw(ArgumentError("adaptive composite saved preceding Neumann profile is noncanonical"))
    before = transition.before
    t, n, h = before.global_time, before.global_step, before.last_dt
    isequal(before.epoch_start_time, zero(T)) &&
        before.epoch_start_step === 0 &&
        t isa T &&
        h isa T &&
        n isa Int &&
        isfinite(t) &&
        isfinite(h) &&
        n >= 0 ||
        throw(ArgumentError("adaptive composite saved Neumann transition clock layout differs"))

    if iszero(n)
        isequal(t, zero(T)) && isequal(h, zero(T)) && before.state.last_step_report === nothing ||
            throw(ArgumentError("adaptive composite initial transition has physical history"))
    else
        _stored_positive(h) &&
            isequal(h, phase.last_dt) &&
            isequal(t, _fixed_step_replayed_time(h, n)) ||
            throw(ArgumentError("adaptive composite saved Neumann clock differs from fixed replay"))
    end
    before_state = _ace_prepare_payload(st, before.state, old_flux)
    if iszero(n)
        before_state.transport === nothing ||
            throw(ArgumentError("adaptive composite initial Neumann transition contains transport"))
    else
        _ace_step_report(st, before_state, t, n, h, zero(T), 0; flux = old_flux)
        isequal(before_state.step_report.time_before, _fixed_step_replayed_time(h, n - 1)) ||
            throw(ArgumentError("adaptive composite saved pre-transition step starts off clock"))
    end
    mesh = before_state.mesh
    operator = _ace_neumann_change(st, mesh, old_flux, st.neumann_flux)
    source = _ace_source(st, mesh, before_state.species)
    after_phi = transition.after_phi
    length(after_phi) == length(mesh.free) && all(isfinite, after_phi) ||
        throw(ArgumentError("adaptive composite saved Neumann ending potential is invalid"))
    _acq_report(
        operator,
        after_phi,
        source.total,
        transition.after_solve_report,
        st.rtol,
        st.atol,
        st.maxiter,
    )
    report = _ace_neumann_work(before_state, operator, after_phi, source)
    isequal(report, transition.report) ||
        throw(ArgumentError("adaptive composite saved Neumann work differs from exact replay"))
    if iszero(phase.regrid_count)
        isequal(current.mesh.refinements, mesh.refinements) ||
            throw(ArgumentError("adaptive composite Neumann topology changed without a regrid"))
        if phase.step == n
            isequal(current.phi, after_phi) ||
                throw(ArgumentError("current Neumann potential differs from replay"))
        end
    end
    if phase.step == n
        _ace_species_equal(before_state.species, current.species) ||
            throw(ArgumentError("adaptive composite Neumann transition changed the particle state"))
    end
    return nothing
end

function _ace_checkpoint_chronology(phase, current, history)
    iszero(phase.step) && return nothing
    dt = phase.last_dt
    previous = _fixed_step_replayed_time(dt, phase.step - 1)
    next = previous + dt
    isfinite(next) &&
        next > previous &&
        isequal(next, phase.time) &&
        isequal(_fixed_step_replayed_time(dt, phase.epoch_start_step), phase.epoch_start_time) ||
        throw(ArgumentError("adaptive composite checkpoint times differ from the fixed step count"))
    retained = _ace_retained_history(phase, history)
    receipt = retained === nothing ? current.step_report : retained.state.last_step_report
    receipt !== nothing && isequal(receipt.time_before, previous) || throw(
        ArgumentError("adaptive composite checkpoint step start differs from the fixed clock"),
    )
    if history !== nothing
        isequal(
            _fixed_step_replayed_time(dt, history.epoch_start_step),
            history.epoch_start_time,
        ) || throw(
            ArgumentError("adaptive composite retained epoch start differs from the fixed clock"),
        )
    end
    return nothing
end

function _ace_checkpoint_data(saved, st::AdaptiveCompositeElectrostaticPIC)
    transitioned = saved isa NamedTuple && haskey(saved, :neumann_transition)
    phase_fields = _ace_checkpoint_phase_fields(st, transitioned)
    fields = (_ACE_CHECKPOINT_HEADER_FIELDS..., phase_fields..., :history)
    _ace_keys(saved, fields)
    saved.integrator === _ace_checkpoint_kind(st, transitioned) &&
        saved.schema_version === _ace_checkpoint_version(st, transitioned) &&
        saved.phase === :synchronous_integer &&
        saved.initialized === true &&
        typeof(saved.configuration) === typeof(st._configuration) &&
        isequal(saved.configuration, st._configuration) || throw(
        ArgumentError(
            "unsupported adaptive composite checkpoint family/schema/phase/configuration",
        ),
    )
    incoming = _ace_payload_arrays(saved.current, st)
    saved.history === nothing || append!(incoming, _ace_history_arrays(saved.history, st))
    transitioned && append!(incoming, _ace_transition_arrays(saved.neumann_transition, st))
    st._material === nothing || push!(incoming, saved.configuration.dielectric_regions)
    _ace_independent(incoming)
    live_arrays = _ace_live_arrays(st, st._owners)
    for array in incoming, live in live_arrays
        _particle_arrays_mightalias(array, live) && throw(
            ArgumentError(
                "adaptive composite incoming checkpoint aliases live/private/geometry/history storage",
            ),
        )
    end
    current = _ace_prepare_payload(st, saved.current)
    phase = NamedTuple{phase_fields}(Tuple(getproperty(saved, name) for name in phase_fields))
    transitioned && _ace_replay_neumann_transition(st, current, phase)
    _ace_phase_check(st, current, saved.history, phase)
    _ace_checkpoint_chronology(phase, current, saved.history)
    return current, phase
end
function _validate_checkpoint_state(saved, st::AdaptiveCompositeElectrostaticPIC)
    _ace_storage(st, st._owners; counts = false)
    _ace_checkpoint_data(saved, st)
    return nothing
end
function _ace_snapshot_locked(st, species)
    _ace_ready(st, species)
    saved = deepcopy(
        merge(
            (
                integrator = _ace_checkpoint_kind(st),
                schema_version = _ace_checkpoint_version(st),
                configuration = st._configuration,
                phase = :synchronous_integer,
                initialized = true,
                current = _ace_physical_payload(st._state, st),
            ),
            _ace_phase(st),
            (history = st._history,),
        ),
    )
    _ace_checkpoint_data(saved, st)
    return saved
end
function _checkpoint_state(st::AdaptiveCompositeElectrostaticPIC, species::AbstractVector)
    _ace_acquire(st)
    try
        return _ace_snapshot_locked(st, species)
    finally
        _ace_release(st)
    end
end
function _ace_restore_locked!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species,
    saved,
) where {D,T}
    _ace_storage(st, species; counts = false)
    # Inspect incoming aliases before constructing the detached current state.
    current, phase = _ace_checkpoint_data(saved, st)
    history, phase = deepcopy(saved.history), deepcopy(phase)
    prepared = _ace_copy(current.species, Val(D), T)
    public_phi = copy(current.phi)
    owners = _ElectrostaticHostParticle{D,T}[ps for ps in species]
    components = Tuple[_sce_particle_arrays(ps) for ps in prepared]
    counts = Int[length(ps.weight) for ps in prepared]
    for (destination, replacement) in zip(species, prepared)
        typeof(destination) === typeof(replacement) ||
            throw(ArgumentError("adaptive composite restore particle replacement type differs"))
    end
    transition = get(phase, :neumann_transition, nothing)
    _ace_prepared(st, current, prepared, public_phi, history; transition)
    for (destination, replacement) in zip(species, prepared)
        _publish_particle_replacement!(destination, replacement)
        destination.q, destination.m = replacement.q, replacement.m
    end
    return _ace_publish!(st, current, public_phi, owners, components, counts, history, phase)
end
function _restore_checkpoint_state!(
    st::AdaptiveCompositeElectrostaticPIC,
    species::AbstractVector,
    saved,
)
    _ace_acquire(st)
    try
        return _ace_restore_locked!(st, species, saved)
    finally
        _ace_release(st)
    end
end
"Atomically save the complete adaptive field/particles/global phase, old-mesh history and work ledger."
function save_checkpoint(
    path::AbstractString,
    st::AdaptiveCompositeElectrostaticPIC,
    species::AbstractVector,
)
    _ace_acquire(st)
    try
        return _save_checkpoint(path, st, _ace_snapshot_locked(st, species))
    finally
        _ace_release(st)
    end
end
function load_checkpoint!(
    st::AdaptiveCompositeElectrostaticPIC,
    species::AbstractVector,
    path::AbstractString,
)
    _ace_acquire(st)
    try
        return _ace_restore_locked!(st, species, deserialize(path))
    finally
        _ace_release(st)
    end
end
function _ace_boundary_description(st::AdaptiveCompositeElectrostaticPIC)
    mesh = st.mesh
    if st._neumann_transition !== nothing
        return "outward Neumann displacement $(st.neumann_flux) after one completed-state change"
    end
    if st.neumann_flux !== nothing
        return "fixed outward Neumann displacement $(st.neumann_flux), periodic axes $(mesh.periodic_axes), fixed voltage $(_ace_electrode_active(st))"
    end
    if st.electrode_corners !== nothing
        return "fixed Cartesian corner electrode voltages, Neumann axes $(mesh.neumann_axes), periodic axes $(mesh.periodic_axes)"
    end
    if any(mesh.neumann_axes)
        return "Cartesian composite box with Neumann axes $(mesh.neumann_axes) and periodic axes $(mesh.periodic_axes)"
    end
    _ace_electrode_active(st) &&
        return "affine Cartesian electrode voltage; periodic axes $(mesh.periodic_axes)"
    mesh.periodic && return "periodic Cartesian composite torus"
    any(mesh.periodic_axes) &&
        return "mixed Cartesian composite box with periodic axes $(mesh.periodic_axes)"
    return "grounded Cartesian composite box; particle-bound cloud tails"
end
function archive_run(
    path::AbstractString,
    st::AdaptiveCompositeElectrostaticPIC,
    species::AbstractVector;
    boundary_desc::AbstractString = _ace_boundary_description(st),
    normalization::AbstractString = st._material === nothing ? "epsilon0=1" :
                                    "epsilon0=1, fixed leaf relative permittivity",
    kwargs...,
)
    _ace_acquire(st)
    try
        return _archive_run(
            path,
            st,
            _ace_snapshot_locked(st, species);
            boundary_desc,
            normalization,
            kwargs...,
        )
    finally
        _ace_release(st)
    end
end
function load_archive!(
    st::AdaptiveCompositeElectrostaticPIC,
    species::AbstractVector,
    path::AbstractString,
)
    _ace_acquire(st)
    try
        record = load_run(path)
        return _ace_restore_locked!(st, species, record.state)
    finally
        _ace_release(st)
    end
end
