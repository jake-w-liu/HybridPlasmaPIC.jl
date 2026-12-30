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
function _ace_checkpoint_boundary(st)
    st._material_transition === nothing || return :material
    st._electrode_transition === nothing || return :voltage
    series = st._boundary_series
    _ace_corner_series(series) && return :corner_profile_series
    _ace_vacuum_series(series) && return :vacuum_profile_series
    _ace_profile_series(series) && return :profile_series
    _ace_material_series(series) && return :material_series
    series === nothing || return _ace_composed_series(series) ? :boundary_series : :series
    return st._regrid_witness === nothing ? :static : :static_regrid
end
function _ace_checkpoint_kind(
    st::AdaptiveCompositeElectrostaticPIC,
    mode = _ace_checkpoint_boundary(st),
)
    st.electrode_program === nothing || return :programmed_electrode_adaptive_composite_es
    mode === :static_regrid && return :witnessed_regrid_adaptive_composite_es
    mode === :corner_profile_series && return :corner_profile_series_adaptive_composite_es
    mode === :vacuum_profile_series &&
        return :vacuum_dielectric_profile_series_adaptive_composite_es
    mode === :profile_series && return :coupled_profile_series_adaptive_composite_es
    mode === :material_series && return :dielectric_series_adaptive_composite_es
    mode === :material && return :dielectric_transition_adaptive_composite_es
    mode === :voltage && return :electrode_transition_adaptive_composite_es
    mode === :boundary_series && return :boundary_series_adaptive_composite_es
    mode === :series && return :neumann_series_adaptive_composite_es
    st.harmonic_field isa _ACEHarmonicProfile && return :profiled_harmonic_adaptive_composite_es
    _ace_harmonic_active(st) && return :harmonic_adaptive_composite_es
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
function _ace_checkpoint_version(
    st::AdaptiveCompositeElectrostaticPIC,
    mode = _ace_checkpoint_boundary(st),
)
    st.electrode_program === nothing || return 22
    mode === :static_regrid && return 19
    mode === :corner_profile_series && return 18
    mode === :vacuum_profile_series && return 17
    mode === :profile_series && return 16
    mode === :material_series && return 15
    mode === :material && return 14
    mode === :boundary_series && return 13
    mode === :voltage && return 12
    mode === :series && return 11
    st.harmonic_field isa _ACEHarmonicProfile && return 21
    _ace_harmonic_active(st) && return 20
    _acq_full_tensor_material(st._material) && return 9
    _acq_orthotropic_material(st._material) && return 8
    _ace_profiled_neumann(st) && return 7
    st.neumann_flux === nothing || return 6
    st._material === nothing || return 5
    st.electrode_corners === nothing || return 4
    any(st.mesh.neumann_axes) && return 3
    return _ace_electrode_active(st) ? 2 : 1
end
function _ace_checkpoint_phase_fields(st, mode = _ace_checkpoint_boundary(st))
    fields = _ACE_PHASE_FIELDS
    if _ace_electrode_active(st) || mode === :corner_profile_series
        fields = (fields..., :initial_electrode_voltage_energy)
        if _ace_dielectric_electrode(st) || mode in (:vacuum_profile_series, :corner_profile_series)
            fields = (fields..., :electrode_regrid_offset)
        end
    end
    _ace_harmonic_active(st) && (fields = (fields..., :harmonic_work))
    mode in (:profile_series, :vacuum_profile_series, :corner_profile_series) &&
        return (fields..., :profile_series)
    mode === :material_series && return (fields..., :material_series)
    mode === :material && return (fields..., :material_transition)
    mode === :voltage && return (fields..., :electrode_transition)
    mode in (:series, :boundary_series) && return (fields..., :neumann_series)
    return mode === :static_regrid ? (fields..., :regrid_witness) : fields
end
const _ACE_HISTORY_FIELDS =
    (:epoch_start_time, :epoch_start_step, :global_time, :global_step, :last_dt, :state)
const _ACE_PROFILED_HISTORY_FIELDS = (_ACE_HISTORY_FIELDS..., :neumann_flux, :transition_count)
const _ACE_BOUNDARY_HISTORY_FIELDS = (_ACE_PROFILED_HISTORY_FIELDS..., :electrode_corners)
const _ACE_MATERIAL_HISTORY_FIELDS = (_ACE_PROFILED_HISTORY_FIELDS..., :material)
const _ACE_PROFILE_HISTORY_FIELDS = (_ACE_MATERIAL_HISTORY_FIELDS..., :electrode_corners)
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
function _ace_physical_payload(state, st; step_receipt::Bool = true)
    core = (
        refinements = state.mesh.refinements,
        species = [_ace_particle_record(ps) for ps in state.species],
        phi = copy(state.phi),
        last_solve_report = deepcopy(state.solve_report),
        last_step_report = step_receipt ? deepcopy(state.step_report) : nothing,
    )
    if _camr_has_gauge(state.mesh)
        core = merge(core, (background_density = deepcopy(state.background_density),))
    end
    if _ace_carries_transport(st)
        core = merge(core, (transport = step_receipt ? deepcopy(state.transport) : nothing,))
    end
    if _ace_electrode_active(st)
        work = step_receipt ? deepcopy(state.last_electrode_work) : zero(_CompositeQ)
        core = merge(core, (; last_electrode_work = work))
    end
    if _ace_retains_work_field(st, st.neumann_flux, state.operator.permittivity)
        key = _ace_work_field_key(st.neumann_flux)
        previous = step_receipt ? state.prior_work_phi : nothing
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
    flux = st.neumann_flux;
    material = st._material,
    corners = st.electrode_corners,
) where {D,T}
    fields = _ACE_PHYSICAL_FIELDS
    _camr_has_gauge(st.mesh) && (fields = (fields..., :background_density))
    _ace_carries_transport(st, flux, corners) && (fields = (fields..., :transport))
    electrode = _ace_electrode_active(st, corners)
    electrode && (fields = (fields..., :last_electrode_work))
    work_field =
        _ace_retains_work_field(st, flux, material, corners) ? _ace_work_field_key(flux) : nothing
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
    if _ace_carries_transport(st, flux, corners) && record.transport !== nothing
        record.transport isa _PeriodicCompositeTransport{D,T} ||
            throw(ArgumentError("adaptive composite saved transport type differs"))
        append!(arrays, _pacc_transport_arrays(record.transport))
    end
    return arrays
end
function _ace_history_arrays(
    history,
    st;
    vacuum = _ace_profile_allows_vacuum(st._boundary_series),
    fallback = _ace_corner_series(st._boundary_series),
)
    profiled = history isa NamedTuple && haskey(history, :neumann_flux)
    composed = profiled && haskey(history, :electrode_corners)
    historical_material = profiled && haskey(history, :material)
    fields =
        historical_material && composed ? _ACE_PROFILE_HISTORY_FIELDS :
        historical_material ? _ACE_MATERIAL_HISTORY_FIELDS :
        composed ? _ACE_BOUNDARY_HISTORY_FIELDS :
        profiled ? _ACE_PROFILED_HISTORY_FIELDS : _ACE_HISTORY_FIELDS
    _ace_keys(history, fields)
    corners = if !composed
        st.electrode_corners
    elseif historical_material
        _ace_saved_profile_corners(st, history.electrode_corners; fallback)
    else
        _ace_saved_corner_type(st, history.electrode_corners)
    end
    flux = profiled ? _ace_saved_neumann_type(st, history.neumann_flux) : st.neumann_flux
    material =
        historical_material ? _ace_saved_material_type(st, history.material; vacuum) : st._material
    arrays = _ace_payload_arrays(history.state, st, flux; material, corners)
    historical_material && material !== nothing && push!(arrays, material)
    return arrays
end
function _ace_prepare_payload(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    record,
    flux = st.neumann_flux;
    corners = st.electrode_corners,
    material = st._material,
    with_source = false,
) where {D,T}
    _ace_independent(_ace_payload_arrays(record, st, flux; material, corners))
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
    operator = _ace_operator(st, mesh, flux; corners, material)
    source = _ace_source(st, mesh, private, flux)
    previous =
        _ace_retains_work_field(st, flux, material, corners) ?
        deepcopy(getproperty(record, _ace_work_field_key(flux))) : nothing
    state = _AdaptiveCompositePhysical{D,T}(
        mesh,
        operator,
        private,
        phi,
        _acc_bins(private, mesh),
        deepcopy(record.last_solve_report),
        deepcopy(record.last_step_report),
        _ace_carries_transport(st, flux, corners) ? deepcopy(record.transport) : nothing,
        _camr_has_gauge(st.mesh) ? deepcopy(record.background_density) : nothing,
        _acq_electrode_energy(operator, phi, source.total),
        _ace_electrode_active(st, corners) ? deepcopy(record.last_electrode_work) :
        zero(_CompositeQ),
        previous,
    )
    _ace_independent(_ace_physical_arrays(state))
    _ace_physical_values(st, state, source; flux, corners)
    return with_source ? (state, source) : state
end
# A represented drift fixes the spatial velocity just before the final
# kick. Its endpoint field and the prescribed interval determine the rest.
function _ace_replay_final_kick(st, state::_AdaptiveCompositePhysical{D}) where {D}
    report, path = state.step_report, state.transport
    (report === nothing || path === nothing) && return nothing
    raw = _acq_raw_potential(state.operator, state.phi)
    positions = ntuple(d -> [ps.x[d] for ps in state.species], Val(D))
    gather = _CompositeGather(state.mesh, raw, st.clouds, positions)
    interval = _ace_harmonic_window(st.harmonic_field, report.step_before, report.dt)
    uniform = map(_PreparedRational, _ace_harmonic_pad(interval.second))
    half = _PreparedRational(_exact_rational(report.dt) / 2)
    nearest = _boris_accuracy_mode()
    for (s, ps) in enumerate(state.species)
        factor = _PreparedRational(_boris_exact_factor(_validated_boris_factor(ps)))
        for p in eachindex(ps.weight)
            _acc_gather!(gather, ntuple(d -> ps.x[d][p], Val(D)))
            # In 2D the out-of-plane component has no electric force.
            before = ntuple(d -> d <= D ? path.half_velocity[s][d][p] : ps.v[d][p], Val(3))
            after = _ace_half_kick(gather, before, factor, half, uniform, nearest)
            all(d -> isequal(after[d], ps.v[d][p]), 1:D) || throw(
                ArgumentError("adaptive composite final kick differs from the saved velocity"),
            )
        end
    end
    return nothing
end

function _ace_validate_history(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    history,
    current,
    phase,
    flux = st.neumann_flux,
) where {D,T}
    history isa NamedTuple ||
        throw(ArgumentError("adaptive composite empty epoch lost its preceding physical payload"))
    series = _ace_series(phase)
    vacuum = _ace_profile_allows_vacuum(series)
    fallback = _ace_corner_series(series)
    _ace_history_arrays(history, st; vacuum, fallback)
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
    history_flux = get(history, :neumann_flux, flux)
    corners = get(history, :electrode_corners, st.electrode_corners)
    if haskey(history, :material) && haskey(history, :electrode_corners)
        _ace_saved_neumann(st, history_flux)
        _ace_saved_profile_corners(st, corners; fallback)
    end
    material = if haskey(history, :material)
        mesh = _camr_rebuild(st.mesh, history.state.refinements)
        _ace_material_from_record(mesh, history.material; vacuum)
    else
        st._material
    end
    previous = _ace_prepare_payload(st, history.state, history_flux; corners, material)
    _ace_step_report(st, previous, t, n, h, et, en; flux = history_flux, corners)
    _ace_replay_final_kick(st, previous)
    _ace_species_equal(previous.species, current.species) || throw(
        ArgumentError(
            "adaptive composite retained ending particles differ from unchanged current particles",
        ),
    )
    return nothing
end

const _ACE_ELECTRODE_TRANSITION_FIELDS =
    (:before_corners, :before, :after_phi, :after_solve_report, :report)
const _ACE_TRANSITION_WORK_FIELDS = (
    :field_before,
    :field_after,
    :neumann_work,
    :electrode_work,
    :residual_work,
    :electrode_reference_jump,
)
const _ACE_ELECTRODE_TRANSITION_WORK_FIELDS =
    (_ACE_TRANSITION_WORK_FIELDS..., :source_potential_pairing, :voltage_pairing, :residual_pairing)

function _ace_electrode_transition_arrays(
    transition,
    st::AdaptiveCompositeElectrostaticPIC{D,T},
) where {D,T}
    _ace_keys(transition, _ACE_ELECTRODE_TRANSITION_FIELDS)
    corners = transition.before_corners
    count = 1 << D
    st.electrode_corners !== nothing && corners isa NTuple{count,T} ||
        throw(ArgumentError("adaptive composite voltage transition lacks corner profiles"))
    before = transition.before
    _ace_keys(before, _ACE_HISTORY_FIELDS)
    arrays = _ace_payload_arrays(before.state, st)
    transition.after_phi isa Vector{T} &&
        transition.after_solve_report isa AdaptiveCompositeESSolveReport{T} ||
        throw(ArgumentError("adaptive composite voltage ending field layout differs"))
    _ace_keys(transition.report, _ACE_ELECTRODE_TRANSITION_WORK_FIELDS)
    all(_sce_q_finite, transition.report) ||
        throw(ArgumentError("adaptive composite voltage transition work must be finite"))
    push!(arrays, transition.after_phi)
    return arrays
end

function _ace_replay_electrode_transition(st, current, phase)
    transition = phase.electrode_transition
    corners = _ace_corner_configuration(st.mesh, transition.before_corners)
    corners !== nothing &&
        isequal(corners, transition.before_corners) &&
        !isequal(corners, st.electrode_corners) ||
        throw(ArgumentError("adaptive composite saved preceding voltage profile is invalid"))
    return _ace_replay_boundary_transition(st, current, phase, transition, corners)
end

function _ace_prepare_transition_before(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    phase,
    before,
    old_flux;
    corners = st.electrode_corners,
    material = st._material,
) where {D,T}
    t, n, h = before.global_time, before.global_step, before.last_dt
    isequal(before.epoch_start_time, zero(T)) &&
        before.epoch_start_step === 0 &&
        t isa T &&
        h isa T &&
        n isa Int &&
        isfinite(t) &&
        isfinite(h) &&
        n >= 0 || throw(ArgumentError("adaptive composite saved transition clock layout differs"))

    if iszero(n)
        isequal(t, zero(T)) && isequal(h, zero(T)) && before.state.last_step_report === nothing ||
            throw(ArgumentError("adaptive composite initial transition has physical history"))
    else
        _stored_positive(h) &&
            isequal(h, phase.last_dt) &&
            isequal(t, _fixed_step_replayed_time(h, n)) || throw(
            ArgumentError("adaptive composite saved transition clock differs from fixed replay"),
        )
    end
    before_state = _ace_prepare_payload(st, before.state, old_flux; corners, material)
    if iszero(n)
        before_state.transport === nothing ||
            throw(ArgumentError("adaptive composite initial transition contains transport"))
    else
        _ace_step_report(st, before_state, t, n, h, zero(T), 0; flux = old_flux, corners)
        _ace_replay_final_kick(st, before_state)
        isequal(before_state.step_report.time_before, _fixed_step_replayed_time(h, n - 1)) ||
            throw(ArgumentError("adaptive composite saved pre-transition step starts off clock"))
    end
    return before_state
end

function _ace_replay_boundary_transition(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    current,
    phase,
    transition,
    corners,
) where {D,T}
    before = transition.before
    before_state = _ace_prepare_transition_before(st, phase, before, st.neumann_flux; corners)
    n = before.global_step
    mesh = before_state.mesh
    operator = _ace_operator(st, mesh)
    source = _ace_source(st, mesh, before_state.species)
    after_phi = transition.after_phi
    length(after_phi) == length(mesh.free) && all(isfinite, after_phi) ||
        throw(ArgumentError("adaptive composite saved transition ending potential is invalid"))
    _acq_report(
        operator,
        after_phi,
        source.total,
        transition.after_solve_report,
        st.rtol,
        st.atol,
        st.maxiter,
    )
    report = _ace_boundary_work(before_state, operator, after_phi, source; voltage = true)
    isequal(report, transition.report) ||
        throw(ArgumentError("adaptive composite saved transition work differs from exact replay"))
    if iszero(phase.regrid_count)
        isequal(current.mesh.refinements, mesh.refinements) ||
            throw(ArgumentError("adaptive composite transition topology changed without a regrid"))
        if phase.step == n
            isequal(current.phi, after_phi) &&
                _ace_material_same_solve(current.solve_report, transition.after_solve_report) ||
                throw(ArgumentError("current boundary potential differs from replay"))
        end
    end
    if phase.step == n
        _ace_species_equal(before_state.species, current.species) || throw(
            ArgumentError("adaptive composite boundary transition changed the particle state"),
        )
    end
    return nothing
end

const _ACE_SERIES_FIELDS = (:count, :prefix, :latest, :regrid)
const _ACE_SERIES_LATEST_FIELDS = (
    :time,
    :step,
    :last_dt,
    :regrid_count,
    :before_flux,
    :after_flux,
    :before,
    :after_phi,
    :after_solve_report,
    :report,
)
const _ACE_SERIES_REGRID_FIELDS =
    (:transition_count, :flux, :before, :after_phi, :after_solve_report)
const _ACE_BOUNDARY_SERIES_LATEST_FIELDS =
    (_ACE_SERIES_LATEST_FIELDS..., :before_corners, :after_corners)
const _ACE_BOUNDARY_SERIES_REGRID_FIELDS = (_ACE_SERIES_REGRID_FIELDS..., :corners)

function _ace_saved_corner_type(::AdaptiveCompositeElectrostaticPIC{D,T}, corners) where {D,T}
    corners isa NTuple{1 << D,T} ||
        throw(ArgumentError("adaptive composite boundary history requires active corner voltages"))
    return corners
end

function _ace_saved_corners(st, corners)
    _ace_saved_corner_type(st, corners)
    explicit_zero = st.electrode_program !== nothing
    isequal(_ace_corner_configuration(st.mesh, corners; explicit_zero), corners) ||
        throw(ArgumentError("adaptive composite boundary history has noncanonical corners"))
    return corners
end

function _ace_saved_neumann_type(::AdaptiveCompositeElectrostaticPIC{D}, flux) where {D}
    flux isa Union{Nothing,NTuple{D,NTuple{2,_AcqNeumannFaceFlux}}} ||
        throw(ArgumentError("adaptive composite saved Neumann profile type differs"))
    return flux
end

function _ace_saved_neumann(st, flux)
    _ace_saved_neumann_type(st, flux)
    canonical = _ace_neumann_configuration(st.mesh, flux)
    typeof(canonical) === typeof(flux) && isequal(canonical, flux) ||
        throw(ArgumentError("adaptive composite saved Neumann profile is noncanonical"))
    return flux
end

function _ace_series_field_arrays(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    witness,
    flux;
    material = st._material,
    corners = st.electrode_corners,
) where {D,T}
    arrays = _ace_payload_arrays(witness.before, st, flux; material, corners)
    witness.before.last_step_report === nothing &&
        get(witness.before, :transport, nothing) === nothing &&
        witness.after_phi isa Vector{T} &&
        witness.after_solve_report isa AdaptiveCompositeESSolveReport{T} ||
        throw(ArgumentError("adaptive composite Neumann field witness has an invalid layout"))
    push!(arrays, witness.after_phi)
    return arrays
end

function _ace_regrid_witness_arrays(witness, st)
    _ace_keys(witness, _ACE_PROFILE_SERIES_REGRID_FIELDS)
    flux = _ace_saved_neumann(st, witness.flux)
    corners = _ace_saved_profile_corners(st, witness.corners)
    material = _ace_saved_material_type(st, witness.material; vacuum = true)
    _ace_corner_fallback_supported(st) &&
        witness.transition_count === 0 &&
        isequal(flux, st.neumann_flux) &&
        isequal(corners, _ace_program_corners(st, 0)) &&
        isequal(material, get(st._configuration, :dielectric_regions, nothing)) || throw(
        ArgumentError("adaptive composite original remesh profiles differ from their static phase"),
    )
    arrays = _ace_series_field_arrays(st, witness, flux; corners, material = st._material)
    material === nothing || push!(arrays, material)
    return arrays
end

function _ace_regrid_witness_phase(witness, state, phase)
    report = phase.last_regrid_report
    report isa AdaptiveCompositeESRegridReport &&
        witness.transition_count === 0 &&
        isequal(witness.before.refinements, report.before_refinements) &&
        length(witness.after_phi) == report.after_dofs &&
        all(isfinite, witness.after_phi) &&
        witness.after_solve_report.max_residual == report.max_residual ||
        throw(ArgumentError("adaptive composite original remesh witness differs from its receipt"))
    if report.step == phase.step
        isequal(witness.after_phi, state.phi) &&
            _ace_material_same_solve(witness.after_solve_report, state.solve_report) &&
            _ace_species_equal(witness.before.species, state.species) || throw(
            ArgumentError(
                "adaptive composite original remesh endpoint differs from the current state",
            ),
        )
    end
    return nothing
end

function _ace_series_arrays(series, st; composed = nothing)
    _validate_checkpoint_container(series, _ACE_SERIES_FIELDS)
    latest = series.latest
    latest isa NamedTuple ||
        throw(ArgumentError("adaptive composite boundary series latest witness differs"))
    if _ace_material_series(series)
        composed === nothing ||
            throw(ArgumentError("adaptive composite legacy boundary schema has material history"))
        return _ace_material_series_arrays(series, st)
    end
    _ace_keys(series, _ACE_SERIES_FIELDS)
    actual_composed = _ace_composed_series(series)
    composed === nothing ||
        composed == actual_composed ||
        throw(ArgumentError("adaptive composite boundary series evidence differs from its schema"))
    _ace_keys(series.prefix, _ACE_NEUMANN_FOLD)
    all(_sce_q_finite, series.prefix) ||
        throw(ArgumentError("adaptive composite Neumann series work prefix must be finite"))
    no_electrode_work =
        iszero(series.prefix.electrode_work) && iszero(series.prefix.electrode_reference_jump)
    series.count isa Int &&
        series.count > 0 &&
        (series.count != 1 || all(iszero, series.prefix)) &&
        (_ace_electrode_active(st) || no_electrode_work) ||
        throw(ArgumentError("adaptive composite Neumann series count or work prefix differs"))
    if actual_composed
        _ace_keys(latest, _ACE_BOUNDARY_SERIES_LATEST_FIELDS)
        _ace_saved_corner_type(st, latest.before_corners)
        _ace_saved_corner_type(st, latest.after_corners)
        _ace_keys(latest.report, _ACE_ELECTRODE_TRANSITION_WORK_FIELDS)
    else
        _ace_keys(latest, _ACE_SERIES_LATEST_FIELDS)
        _ace_keys(latest.report, _ACE_TRANSITION_WORK_FIELDS)
    end
    latest.regrid_count isa Int && all(_sce_q_finite, latest.report) ||
        throw(ArgumentError("adaptive composite Neumann series work receipt differs"))
    _ace_saved_neumann_type(st, latest.after_flux)
    old_flux = _ace_saved_neumann_type(st, latest.before_flux)
    arrays = _ace_series_field_arrays(st, latest, old_flux)
    regrid = series.regrid
    if regrid !== nothing
        _ace_keys(
            regrid,
            actual_composed ? _ACE_BOUNDARY_SERIES_REGRID_FIELDS : _ACE_SERIES_REGRID_FIELDS,
        )
        actual_composed && _ace_saved_corner_type(st, regrid.corners)
        regrid.transition_count isa Int && 0 <= regrid.transition_count <= series.count ||
            throw(ArgumentError("adaptive composite regrid profile count differs"))
        regrid_flux = _ace_saved_neumann_type(st, regrid.flux)
        if regrid.before === nothing
            regrid.transition_count <= 1 &&
                regrid.transition_count < series.count &&
                regrid.after_phi === nothing &&
                regrid.after_solve_report === nothing ||
                throw(ArgumentError("adaptive composite legacy regrid evidence differs"))
        else
            append!(arrays, _ace_series_field_arrays(st, regrid, regrid_flux))
        end
    end
    return arrays
end

function _ace_replay_series_field(st, witness, mesh, operator, source)
    phi = witness.after_phi
    length(phi) == length(mesh.free) && all(isfinite, phi) ||
        throw(ArgumentError("adaptive composite historical ending potential is invalid"))
    _acq_report(
        operator,
        phi,
        source.total,
        witness.after_solve_report,
        st.rtol,
        st.atol,
        st.maxiter,
    )
    return phi
end

function _ace_replay_regrid_fields(st, phase, regrid, r, flux, corners, material; check_solve)
    before = _ace_prepare_payload(st, regrid.before, flux; corners, material)
    isequal(before.mesh.refinements, r.before_refinements) ||
        throw(ArgumentError("adaptive composite historical regrid source topology differs"))
    mesh = _camr_rebuild(st.mesh, r.after_refinements)
    operator = _ace_operator(st, mesh, flux; corners, material)
    source_before = _ace_source(st, before.mesh, before.species, flux)
    source_after = _ace_source(st, mesh, before.species, flux)
    phi = _ace_replay_series_field(st, regrid, mesh, operator, source_after)
    if check_solve
        _ace_material_check_original_solve(
            st,
            before.operator,
            before.phi,
            before.solve_report,
            source_before,
        )
        _ace_material_check_original_solve(
            st,
            operator,
            phi,
            regrid.after_solve_report,
            source_after,
        )
    end
    ending = (; mesh, operator, phi)
    kinetic = _kinetic_energy_rational(before.species)
    r.field_before == _acq_energy(before.operator, before.phi) &&
        r.field_after == _acq_energy(operator, phi) &&
        r.kinetic_before == r.kinetic_after == kinetic &&
        r.max_residual == regrid.after_solve_report.max_residual &&
        isequal(r.before_inventory, _ace_inventory(before, source_before)) &&
        isequal(r.after_inventory, _ace_inventory(ending, source_after)) ||
        throw(ArgumentError("adaptive composite historical regrid work differs from replay"))
    # For the first remesh before any profile exchange, no older mesh work or
    # electrode remesh reference can have been folded into the phase.
    if regrid.transition_count == 0 && r.regrid == 1
        ending_voltage = _acq_electrode_energy(operator, phi, source_after.total)
        offset = get(phase, :electrode_regrid_offset, zero(_CompositeQ))
        phase.mesh_work == r.mesh_work &&
            offset == before.electrode_voltage_energy - ending_voltage || throw(
            ArgumentError("adaptive composite first remesh differs from its signed mesh ledger"),
        )
        if iszero(r.step)
            initial_voltage = get(phase, :initial_electrode_voltage_energy, zero(_CompositeQ))
            phase.initial_energy == _ace_energy(before) &&
                initial_voltage == before.electrode_voltage_energy ||
                throw(ArgumentError("adaptive composite first remesh differs from its seed energy"))
        end
    end
    return before, phi
end

function _ace_replay_static_regrid(st, phase, witness)
    report = phase.last_regrid_report
    report isa AdaptiveCompositeESRegridReport &&
        isequal(report.time, _fixed_step_replayed_time(phase.last_dt, report.step)) ||
        throw(ArgumentError("adaptive composite original remesh differs from the fixed clock"))
    mesh = _camr_rebuild(st.mesh, report.before_refinements)
    material = _ace_material_from_record(mesh, witness.material; vacuum = true)
    _ace_replay_regrid_fields(
        st,
        phase,
        witness,
        report,
        witness.flux,
        witness.corners,
        material;
        check_solve = true,
    )
    return nothing
end

function _ace_replay_series_regrid(st, current, phase, series, latest_before)
    regrid = series.regrid
    regrid === nothing && return nothing
    flux = _ace_saved_neumann(st, regrid.flux)
    corners = if _ace_profile_series(series)
        _ace_saved_profile_corners(st, regrid.corners; fallback = _ace_corner_series(series))
    else
        _ace_composed_series(series) ? _ace_saved_corners(st, regrid.corners) : st.electrode_corners
    end
    r = phase.last_regrid_report
    r isa AdaptiveCompositeESRegridReport &&
        0 <= r.step <= phase.step &&
        isequal(r.time, _fixed_step_replayed_time(phase.last_dt, r.step)) ||
        throw(ArgumentError("adaptive composite Neumann regrid differs from the fixed clock"))
    direct_predecessor = regrid.transition_count == series.count - 1 && r.step == series.latest.step
    if regrid.before === nothing
        if direct_predecessor
            source = _ace_source(st, latest_before.mesh, latest_before.species, flux)
            isequal(r.after_inventory, _ace_inventory(latest_before, source)) &&
                r.field_after == _acq_energy(latest_before.operator, latest_before.phi) &&
                r.kinetic_after == _kinetic_energy_rational(latest_before.species) &&
                r.max_residual == latest_before.solve_report.max_residual ||
                throw(ArgumentError("adaptive composite old regrid endpoint differs from replay"))
        end
        return nothing
    end

    material = if _ace_material_series(series)
        old_mesh = _camr_rebuild(st.mesh, r.before_refinements)
        _ace_material_from_record(
            old_mesh,
            regrid.material;
            vacuum = _ace_profile_allows_vacuum(series),
        )
    else
        st._material
    end
    before, phi = _ace_replay_regrid_fields(
        st,
        phase,
        regrid,
        r,
        flux,
        corners,
        material;
        check_solve = st.electrode_program !== nothing ||
                      _ace_material_series(series) ||
                      iszero(regrid.transition_count),
    )
    latest = series.latest
    if direct_predecessor
        isequal(phi, latest_before.phi) &&
            _ace_material_same_solve(regrid.after_solve_report, latest_before.solve_report) &&
            _ace_species_equal(before.species, latest_before.species) ||
            throw(ArgumentError("adaptive composite regrid and next boundary transition differ"))
    elseif regrid.transition_count == series.count &&
           r.step == latest.step &&
           r.regrid - latest.regrid_count == 1
        isequal(before.mesh.refinements, latest_before.mesh.refinements) &&
            isequal(before.phi, latest.after_phi) &&
            _ace_material_same_solve(before.solve_report, latest.after_solve_report) &&
            _ace_species_equal(before.species, latest_before.species) ||
            throw(ArgumentError("adaptive composite boundary transition and next regrid differ"))
    end
    if r.step == phase.step
        _ace_species_equal(before.species, current.species) ||
            throw(ArgumentError("adaptive composite regrid replay changed particle state"))
        if regrid.transition_count == series.count
            isequal(phi, current.phi) &&
                _ace_material_same_solve(regrid.after_solve_report, current.solve_report) ||
                throw(ArgumentError("adaptive composite regrid replay changed its ending field"))
        end
    end
    return nothing
end

function _ace_replay_neumann_series(st, current, phase, history)
    series = phase.neumann_series
    latest = series.latest
    flux = _ace_saved_neumann(st, latest.after_flux)
    composed = _ace_composed_series(series)
    corners = composed ? _ace_saved_corners(st, latest.after_corners) : st.electrode_corners
    before_corners = composed ? _ace_saved_corners(st, latest.before_corners) : corners
    if !iszero(latest.step)
        # Boundary history replays the fixed-duration public step contract.
        isequal(latest.last_dt, phase.last_dt) &&
            isequal(latest.time, _fixed_step_replayed_time(phase.last_dt, latest.step)) ||
            throw(ArgumentError("adaptive composite Neumann series differs from the fixed clock"))
    end
    if history !== nothing
        _ace_saved_neumann(st, history.neumann_flux)
        composed && _ace_saved_corners(st, history.electrode_corners)
    end
    before_flux = _ace_saved_neumann(st, latest.before_flux)
    before = _ace_prepare_payload(st, latest.before, before_flux; corners = before_corners)
    mesh = before.mesh
    operator = if isequal(before_flux, flux)
        composed && !isequal(before_corners, corners) ||
            throw(ArgumentError("adaptive composite boundary witness has no profile change"))
        _ace_operator(st, mesh, flux; corners)
    else
        _ace_neumann_change(st, mesh, before_flux, flux; corners)
    end
    source = _ace_source(st, mesh, before.species, flux)
    phi = _ace_replay_series_field(st, latest, mesh, operator, source)
    if st.electrode_program !== nothing
        _ace_material_check_original_solve(
            st,
            before.operator,
            before.phi,
            before.solve_report,
            source,
        )
        _ace_material_check_original_solve(st, operator, phi, latest.after_solve_report, source)
    end
    isequal(latest.report, _ace_boundary_work(before, operator, phi, source; composed)) ||
        throw(ArgumentError("adaptive composite Neumann series work differs from replay"))
    if latest.regrid_count == phase.regrid_count
        isequal(mesh.refinements, current.mesh.refinements) ||
            throw(ArgumentError("adaptive composite Neumann series changed mesh without regrid"))
        if phase.step == latest.step
            isequal(phi, current.phi) &&
                _ace_material_same_solve(current.solve_report, latest.after_solve_report) ||
                throw(ArgumentError("adaptive composite Neumann series changed its ending field"))
        end
    end
    if phase.step == latest.step
        _ace_species_equal(before.species, current.species) ||
            throw(ArgumentError("adaptive composite Neumann series replay changed particle state"))
    end
    last_regrid = phase.last_regrid_report
    if history !== nothing &&
       history.global_step == latest.step &&
       history.transition_count == series.count - 1 &&
       (latest.regrid_count == 0 || last_regrid.step < latest.step)
        isequal(history.state.refinements, mesh.refinements) &&
            isequal(history.state.phi, before.phi) &&
            _ace_material_same_solve(history.state.last_solve_report, before.solve_report) ||
            throw(ArgumentError("adaptive composite physical and Neumann field receipts differ"))
    end
    _ace_replay_series_regrid(st, current, phase, series, before)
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
    if phase.step == 1
        # Only completed physical steps add to these ledgers. Mesh and
        # material changes retain the preceding physical receipt.
        phase.field_defect == receipt.field_defect &&
            phase.kick_defect == receipt.kick_defect &&
            phase.trajectory_defect == receipt.trajectory_defect &&
            phase.physical_defect == receipt.total_defect || throw(
            ArgumentError("adaptive composite first step differs from its cumulative defects"),
        )
    end
    if history !== nothing
        isequal(
            _fixed_step_replayed_time(dt, history.epoch_start_step),
            history.epoch_start_time,
        ) || throw(
            ArgumentError("adaptive composite retained epoch start differs from the fixed clock"),
        )
        # The first regrid in the run is certainly adjacent to
        # the last step, and only when no profile changed in between.
        r = phase.last_regrid_report
        if r !== nothing && r.regrid == 1 && r.step == phase.step
            series = _ace_series(phase)
            witness = series === nothing ? get(phase, :regrid_witness, nothing) : series.regrid
            if witness !== nothing &&
               witness.before !== nothing &&
               witness.transition_count == get(history, :transition_count, 0)
                old, prior = history.state, witness.before
                isequal(old.phi, prior.phi) &&
                    _ace_material_same_solve(old.last_solve_report, prior.last_solve_report) ||
                    throw(
                        ArgumentError("adaptive composite physical step and regrid source differ"),
                    )
            end
        end
    end
    return nothing
end

function _ace_checkpoint_data(saved, st::AdaptiveCompositeElectrostaticPIC)
    mode = if saved isa NamedTuple && haskey(saved, :profile_series)
        schema = get(saved, :schema_version, nothing)
        if schema === 18
            :corner_profile_series
        elseif schema === 17
            :vacuum_profile_series
        else
            :profile_series
        end
    elseif saved isa NamedTuple && haskey(saved, :material_series)
        :material_series
    elseif saved isa NamedTuple && haskey(saved, :material_transition)
        :material
    elseif saved isa NamedTuple && haskey(saved, :electrode_transition)
        :voltage
    elseif saved isa NamedTuple && haskey(saved, :neumann_series)
        schema = get(saved, :schema_version, nothing)
        schema === 13 || schema === 22 ? :boundary_series : :series
    elseif saved isa NamedTuple && haskey(saved, :regrid_witness)
        :static_regrid
    else
        :static
    end
    phase_fields = _ace_checkpoint_phase_fields(st, mode)
    fields = (_ACE_CHECKPOINT_HEADER_FIELDS..., phase_fields..., :history)
    _ace_keys(saved, fields)
    saved.integrator === _ace_checkpoint_kind(st, mode) &&
        saved.schema_version === _ace_checkpoint_version(st, mode) &&
        saved.phase === :synchronous_integer &&
        saved.initialized === true &&
        typeof(saved.configuration) === typeof(st._configuration) &&
        isequal(saved.configuration, st._configuration) || throw(
        ArgumentError(
            "unsupported adaptive composite checkpoint family/schema/phase/configuration",
        ),
    )
    if st.electrode_program !== nothing
        mode in (:static, :static_regrid, :boundary_series) &&
            saved.step isa Int &&
            saved.step >= 0 ||
            throw(ArgumentError("adaptive composite electrode program checkpoint phase differs"))
    end
    corners = _ace_program_corners(st, saved.step)
    incoming = _ace_payload_arrays(saved.current, st; corners)
    series_mode = mode in (:series, :boundary_series)
    fallback = mode === :corner_profile_series
    vacuum = mode === :vacuum_profile_series
    profile_series = mode in (:profile_series, :vacuum_profile_series, :corner_profile_series)
    material_series = mode === :material_series || profile_series
    composed = mode === :boundary_series || profile_series
    if saved.history !== nothing
        append!(
            incoming,
            _ace_history_arrays(saved.history, st; vacuum = vacuum || fallback, fallback),
        )
        (series_mode || material_series) == haskey(saved.history, :neumann_flux) &&
            composed == haskey(saved.history, :electrode_corners) &&
            material_series == haskey(saved.history, :material) ||
            throw(ArgumentError("adaptive composite historical profile layout differs"))
    end
    if series_mode
        append!(incoming, _ace_series_arrays(saved.neumann_series, st; composed))
    elseif material_series
        append!(
            incoming,
            _ace_material_series_arrays(
                _ace_series(saved),
                st;
                composed,
                vacuum = fallback ? nothing : vacuum,
                fallback,
            ),
        )
    elseif mode === :voltage
        append!(incoming, _ace_electrode_transition_arrays(saved.electrode_transition, st))
    elseif mode === :material
        append!(incoming, _ace_material_transition_arrays(saved.material_transition, st))
    elseif mode === :static_regrid
        append!(incoming, _ace_regrid_witness_arrays(saved.regrid_witness, st))
    end
    st._material === nothing || push!(incoming, saved.configuration.dielectric_regions)
    if st.harmonic_field isa _ACEHarmonicProfile
        push!(incoming, saved.configuration.harmonic_times, saved.configuration.harmonic_samples)
    end
    _ace_independent(incoming)
    # _ace_storage has found that the live arrays share nothing with each other.
    _particle_arrays_overlap(append!(incoming, _ace_live_arrays(st, st._owners))) && throw(
        ArgumentError(
            "adaptive composite incoming checkpoint aliases live/private/geometry/history storage",
        ),
    )
    current, source = _ace_prepare_payload(st, saved.current; corners, with_source = true)
    phase = NamedTuple{phase_fields}(Tuple(getproperty(saved, name) for name in phase_fields))
    mode === :voltage && _ace_replay_electrode_transition(st, current, phase)
    mode === :material && _ace_replay_material_transition(st, current, phase)
    # Incoming receipts must establish the previous topology independently
    # of any metadata retained by the destination's live stepper.
    _ace_phase_check(st, current, saved.history, phase; corners, previous_shape = nothing)
    _ace_replay_final_kick(st, current)
    mode === :static_regrid && _ace_replay_static_regrid(st, phase, saved.regrid_witness)
    series_mode && _ace_replay_neumann_series(st, current, phase, saved.history)
    material_series && _ace_replay_material_series(st, current, phase, saved.history)
    _ace_checkpoint_chronology(phase, current, saved.history)
    # A remesh, material change or scheduled voltage at this very clock
    # already replayed the endpoint solve and matched both stored reports.
    # Once a step has run on that mesh, its field needs its own replay.
    matched =
        current.step_report === nothing && (
            mode in (:static_regrid, :material) ||
            material_series ||
            (series_mode && st.electrode_program !== nothing)
        )
    # A zero right hand side already forced zero iterations and potential.
    # Reuse the checked source and operator only at the checkpoint boundary.
    if !matched && !iszero(current.solve_report.source_norm)
        _ace_material_check_original_solve(
            st,
            current.operator,
            current.phi,
            current.solve_report,
            source;
            label = "active",
        )
    end
    return current, phase
end
function _validate_checkpoint_state(saved, st::AdaptiveCompositeElectrostaticPIC)
    _ace_storage(st, st._owners; counts = false)
    _ace_checkpoint_data(saved, st)
    return nothing
end
function _ace_snapshot_locked(st, species)
    _ace_ready(st, species)
    return deepcopy(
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
end
function _checkpoint_state(st::AdaptiveCompositeElectrostaticPIC, species::AbstractVector)
    _ace_acquire(st)
    try
        saved = _ace_snapshot_locked(st, species)
        _ace_checkpoint_data(saved, st)
        return saved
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
    series = _ace_series(phase)
    voltage = get(phase, :electrode_transition, nothing)
    material_transition = get(phase, :material_transition, nothing)
    regrid_witness = get(phase, :regrid_witness, nothing)
    _ace_prepared(
        st,
        current,
        prepared,
        public_phi,
        history;
        series,
        regrid_witness,
        voltage,
        material_transition,
    )
    shape = _ace_previous_shape(current.mesh, phase.last_regrid_report)
    for (destination, replacement) in zip(species, prepared)
        _publish_particle_replacement!(destination, replacement)
        destination.q, destination.m = replacement.q, replacement.m
    end
    st.electrode_corners = _ace_program_corners(st, phase.step)
    return _ace_publish!(st, current, public_phi, owners, components, counts, history, phase, shape)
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
    st.electrode_program === nothing ||
        return "Cartesian electrode voltage program at completed global steps"
    if st.harmonic_field isa _ACEHarmonicProfile
        return "time-profiled uniform harmonic electric field with path work; periodic axes $(mesh.periodic_axes), Neumann axes $(mesh.neumann_axes)"
    end
    if _ace_harmonic_active(st)
        return "prescribed uniform harmonic electric field $(st.harmonic_field) with path work; periodic axes $(mesh.periodic_axes), Neumann axes $(mesh.neumann_axes)"
    end
    if st._electrode_transition !== nothing
        return "Cartesian corner electrode voltages after a completed-state change"
    end
    if _ace_profile_series(st._boundary_series)
        return "Cartesian dielectric, electrode and Neumann profiles after completed-state changes"
    end
    if _ace_composed_series(st._boundary_series)
        return "Cartesian electrode and Neumann profiles after completed-state changes"
    end
    if _ace_material_series(st._boundary_series)
        return "Fixed Cartesian boundary profiles and completed-state dielectric changes"
    end
    if st._boundary_series !== nothing
        return "outward Neumann displacement $(st.neumann_flux) after completed-state changes"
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
    normalization::AbstractString = _ace_has_material_history(st) ?
                                    "epsilon0=1, completed-state dielectric transition" :
                                    st._material === nothing ? "epsilon0=1" :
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

include("adaptive_composite_material_transition_checkpoint.jl")
