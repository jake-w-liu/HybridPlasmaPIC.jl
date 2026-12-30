const _ACE_MATERIAL_TRANSITION_FIELDS =
    (:before_permittivity, :before, :after_phi, :after_solve_report, :report)
const _ACE_MATERIAL_TRANSITION_WORK_FIELDS = (
    :field_before,
    :field_after,
    :material_work,
    :electrode_work,
    :residual_work,
    :electrode_reference_jump,
    :cross,
    :source_pairing,
    :reciprocal_residual,
)

function _ace_material_transition_arrays(
    transition,
    st::AdaptiveCompositeElectrostaticPIC{D,T},
) where {D,T}
    _ace_keys(transition, _ACE_MATERIAL_TRANSITION_FIELDS)
    profile = transition.before_permittivity
    profile isa
    Union{Vector{_CompositeQ},Vector{NTuple{D,_CompositeQ}},Vector{_AcqPermittivityTensor{D}}} &&
        transition.after_phi isa Vector{T} &&
        transition.after_solve_report isa AdaptiveCompositeESSolveReport{T} || throw(
        ArgumentError("adaptive composite dielectric transition field or material layout differs"),
    )
    before = transition.before
    _ace_keys(before, _ACE_HISTORY_FIELDS)
    _ace_keys(transition.report, _ACE_MATERIAL_TRANSITION_WORK_FIELDS)
    all(_sce_q_finite, transition.report) ||
        throw(ArgumentError("adaptive composite dielectric transition work must be finite"))
    arrays = _ace_payload_arrays(before.state, st)
    push!(arrays, profile, transition.after_phi)
    return arrays
end

function _ace_material_same_solve(left, right)
    typeof(left) === typeof(right) || return false
    return all(
        name -> isequal(getfield(left, name), getfield(right, name)),
        fieldnames(typeof(left)),
    )
end

# A replay by the package CG must reproduce the whole report. Older
# writers used Krylov 0.10 with the same cold start and Jacobi scaling.
# Recover its precise exit message while keeping comparisons between two
# saved receipts exact, including the spelling of their messages.
function _ace_replayed_solve(
    st,
    operator,
    source,
    saved,
    expected::AdaptiveCompositeESSolveReport{T},
) where {T}
    typeof(saved) === typeof(expected) || return false
    saved.status == expected.status && return _ace_material_same_solve(saved, expected)
    limit = iszero(st.maxiter) ? Base.checked_mul(2, length(operator.diagonal)) : st.maxiter
    rhs = _acq_charge_rhs(operator, source.total)
    status = _acq_krylov_status(operator, rhs, expected, limit)
    status === nothing && return false
    prior = AdaptiveCompositeESSolveReport{T}(
        expected.iterations,
        status,
        expected.solved,
        expected.max_residual,
        expected.source_norm,
        expected.tolerance,
        expected.scale,
    )
    return _ace_material_same_solve(saved, prior)
end

function _ace_replay_material_transition(st, current, phase)
    transition = phase.material_transition
    before = transition.before
    st._material !== nothing &&
        iszero(phase.regrid_count) &&
        isequal(before.state.refinements, current.mesh.refinements) || throw(
        ArgumentError("adaptive composite dielectric transition requires one fixed hierarchy"),
    )
    profile = transition.before_permittivity
    material = _acq_material_regions(current.mesh, profile)
    material !== nothing &&
        !isequal(material, st._material) &&
        isequal(_acq_material_coefficients(current.mesh, material), profile) ||
        throw(ArgumentError("adaptive composite preceding dielectric material is noncanonical"))
    old = _ace_prepare_transition_before(st, phase, before, st.neumann_flux; material)
    if iszero(before.global_step)
        reference = get(phase, :initial_electrode_voltage_energy, zero(_CompositeQ))
        phase.initial_energy == _ace_energy(old) && reference == old.electrode_voltage_energy ||
            throw(ArgumentError("adaptive composite dielectric transition seed energy differs"))
    end
    source = _ace_source(st, old.mesh, old.species)
    _ace_material_check_original_solve(st, old.operator, old.phi, old.solve_report, source)
    after, after_source = _ace_physical(st, old.mesh, old.species)
    after_source.total == source.total &&
        isequal(after.phi, transition.after_phi) &&
        _ace_replayed_solve(
            st,
            after.operator,
            after_source,
            transition.after_solve_report,
            after.solve_report,
        ) || throw(
        ArgumentError("adaptive composite ending dielectric field differs from the original solve"),
    )
    isequal(_ace_material_work(old, after, source), transition.report) || throw(
        ArgumentError("adaptive composite dielectric transition work differs from exact replay"),
    )
    if phase.step == before.global_step
        isequal(current.phi, after.phi) &&
            _ace_material_same_solve(current.solve_report, transition.after_solve_report) &&
            _ace_species_equal(old.species, current.species) || throw(
            ArgumentError(
                "adaptive composite current dielectric state differs from its transition",
            ),
        )
    end
    return nothing
end

const _ACE_MATERIAL_SERIES_LATEST_FIELDS =
    (_ACE_SERIES_LATEST_FIELDS..., :before_material, :after_material)
const _ACE_MATERIAL_SERIES_REGRID_FIELDS = (_ACE_SERIES_REGRID_FIELDS..., :material)
const _ACE_PROFILE_SERIES_LATEST_FIELDS =
    (_ACE_MATERIAL_SERIES_LATEST_FIELDS..., :before_corners, :after_corners)
const _ACE_PROFILE_SERIES_REGRID_FIELDS = (_ACE_MATERIAL_SERIES_REGRID_FIELDS..., :corners)
const _ACE_PROFILE_SERIES_WORK_FIELDS =
    (_ACE_MATERIAL_TRANSITION_WORK_FIELDS..., :neumann_work, :reciprocal_voltage)

function _ace_saved_profile_corners(st, corners; fallback = false)
    if !fallback && _ace_crosses_corner_fallback(st.electrode_corners, corners)
        throw(
            ArgumentError(
                "adaptive composite profile history has inconsistent electrode ownership",
            ),
        )
    end
    return corners === nothing ? nothing : _ace_saved_corners(st, corners)
end

function _ace_saved_material_type(
    ::AdaptiveCompositeElectrostaticPIC{D},
    material;
    vacuum = false,
) where {D}
    material === nothing && vacuum && return nothing
    material isa _AceMaterialRecord{D} ||
        throw(ArgumentError("adaptive composite saved material region layout differs"))
    return material
end

function _ace_material_series_arrays(
    series,
    st;
    composed = nothing,
    vacuum = nothing,
    fallback = nothing,
)
    _validate_checkpoint_container(series, _ACE_SERIES_FIELDS)
    vacuum_history = _ace_vacuum_series(series)
    fallback_history = _ace_corner_series(series)
    fallback === nothing ||
        fallback === fallback_history ||
        throw(ArgumentError("adaptive composite corner history differs from its schema"))
    vacuum === nothing ||
        vacuum === vacuum_history ||
        throw(ArgumentError("adaptive composite vacuum history differs from its schema"))
    fields = vacuum_history ? (_ACE_SERIES_FIELDS..., :first_vacuum_transition) : _ACE_SERIES_FIELDS
    fallback_history && (fields = (fields..., :first_corner_transition))
    _ace_keys(series, fields)
    series.latest isa NamedTuple ||
        throw(ArgumentError("adaptive composite material series latest witness differs"))
    joint = _ace_profile_series(series)
    if vacuum_history
        joint || throw(
            ArgumentError("adaptive composite vacuum history requires reciprocal profile work"),
        )
        _ace_vacuum_transition_marker(series)
    end
    if fallback_history
        joint && _ace_corner_fallback_supported(st) ||
            throw(ArgumentError("adaptive composite corner history requires a grounded fallback"))
        _ace_corner_transition_marker(series)
    end
    composed === nothing ||
        joint === composed ||
        throw(ArgumentError("adaptive composite material profile format differs from its schema"))
    _ace_keys(series.prefix, joint ? _ACE_PROFILE_FOLD : _ACE_MATERIAL_FOLD)
    series.count isa Int &&
        series.count > 0 &&
        (
            series.count > 1 ||
            (all(iszero, series.prefix) && (joint || series.regrid !== nothing))
        ) &&
        all(_sce_q_finite, series.prefix) ||
        throw(ArgumentError("adaptive composite material history count or work prefix differs"))
    (
        _ace_electrode_active(st) ||
        fallback_history ||
        (iszero(series.prefix.electrode_work) && iszero(series.prefix.electrode_reference_jump))
    ) && (joint || series.prefix.electrode_work == series.prefix.electrode_reference_jump) ||
        throw(ArgumentError("adaptive composite material history electrode prefix differs"))
    latest = series.latest
    _ace_keys(
        latest,
        joint ? _ACE_PROFILE_SERIES_LATEST_FIELDS : _ACE_MATERIAL_SERIES_LATEST_FIELDS,
    )
    _ace_keys(
        latest.report,
        joint ? _ACE_PROFILE_SERIES_WORK_FIELDS : _ACE_MATERIAL_TRANSITION_WORK_FIELDS,
    )
    before_corners = if joint
        _ace_saved_profile_corners(st, latest.after_corners; fallback = fallback_history)
        _ace_saved_profile_corners(st, latest.before_corners; fallback = fallback_history)
    else
        st.electrode_corners
    end
    latest.regrid_count isa Int && all(_sce_q_finite, latest.report) ||
        throw(ArgumentError("adaptive composite material history work receipt differs"))
    flux = _ace_saved_neumann_type(st, latest.before_flux)
    _ace_saved_neumann_type(st, latest.after_flux)
    allow_vacuum = vacuum_history || fallback_history
    material = _ace_saved_material_type(st, latest.before_material; vacuum = allow_vacuum)
    after = _ace_saved_material_type(st, latest.after_material; vacuum = allow_vacuum)
    arrays = _ace_series_field_arrays(st, latest, flux; material, corners = before_corners)
    material === nothing || push!(arrays, material)
    after === nothing || push!(arrays, after)

    regrid = series.regrid
    if regrid !== nothing
        _ace_keys(
            regrid,
            joint ? _ACE_PROFILE_SERIES_REGRID_FIELDS : _ACE_MATERIAL_SERIES_REGRID_FIELDS,
        )
        corners = if joint
            _ace_saved_profile_corners(st, regrid.corners; fallback = fallback_history)
        else
            st.electrode_corners
        end
        minimum_count = joint ? 0 : 1
        regrid.transition_count isa Int &&
            minimum_count <= regrid.transition_count <= series.count ||
            throw(ArgumentError("adaptive composite regrid material epoch differs"))
        flux = _ace_saved_neumann_type(st, regrid.flux)
        material = _ace_saved_material_type(st, regrid.material; vacuum = allow_vacuum)
        material === nothing || push!(arrays, material)
        append!(arrays, _ace_series_field_arrays(st, regrid, flux; material, corners))
    end
    return arrays
end

function _ace_material_check_original_solve(st, operator, phi, report, source)
    expected, expected_report = _acq_solve(operator, source.total, st.rtol, st.atol, st.maxiter)
    isequal(phi, expected) && _ace_replayed_solve(st, operator, source, report, expected_report) ||
        throw(
            ArgumentError(
                "adaptive composite historical material field differs from its original solve",
            ),
        )
    return nothing
end

function _ace_replay_material_series(st, current, phase, history)
    series = _ace_series(phase)
    latest = series.latest
    composed = _ace_profile_series(series)
    isequal(latest.time, _fixed_step_replayed_time(phase.last_dt, latest.step)) &&
        (iszero(latest.step) || isequal(latest.last_dt, phase.last_dt)) ||
        throw(ArgumentError("adaptive composite material transition differs from the fixed clock"))
    mesh = _camr_rebuild(st.mesh, latest.before.refinements)
    vacuum = _ace_profile_allows_vacuum(series)
    fallback = _ace_corner_series(series)
    material = _ace_material_from_record(mesh, latest.before_material; vacuum)
    flux = _ace_saved_neumann(st, latest.before_flux)
    corners =
        composed ? _ace_saved_profile_corners(st, latest.before_corners; fallback) :
        st.electrode_corners
    old = _ace_prepare_payload(st, latest.before, flux; material, corners)
    # The work receipt compares two operators on one mesh object.
    mesh = old.mesh
    if series.count == 1 && iszero(latest.step) && iszero(latest.regrid_count)
        reference = get(phase, :initial_electrode_voltage_energy, zero(_CompositeQ))
        phase.initial_energy == _ace_energy(old) && reference == old.electrode_voltage_energy ||
            throw(ArgumentError("adaptive composite material history seed energy differs"))
    end
    source = _ace_source(st, old.mesh, old.species, flux)
    _ace_material_check_original_solve(st, old.operator, old.phi, old.solve_report, source)
    after_material = _ace_material_from_record(mesh, latest.after_material; vacuum)
    after_flux = _ace_saved_neumann(st, latest.after_flux)
    after_corners =
        composed ? _ace_saved_profile_corners(st, latest.after_corners; fallback) :
        st.electrode_corners
    operator =
        _ace_operator(st, mesh, after_flux; corners = after_corners, material = after_material)
    after, after_source = _ace_physical(st, mesh, old.species; flux = after_flux, operator)
    after_source.total == source.total &&
        isequal(after.phi, latest.after_phi) &&
        _ace_replayed_solve(
            st,
            operator,
            after_source,
            latest.after_solve_report,
            after.solve_report,
        ) &&
        isequal(_ace_material_work(old, after, source; composed), latest.report) ||
        throw(ArgumentError("adaptive composite latest material exchange differs from its replay"))

    if latest.regrid_count == phase.regrid_count
        isequal(current.mesh.refinements, old.mesh.refinements) ||
            throw(ArgumentError("adaptive composite material exchange changed its mesh"))
        if phase.step == latest.step
            isequal(current.phi, after.phi) &&
                _ace_material_same_solve(current.solve_report, latest.after_solve_report) || throw(
                ArgumentError(
                    "adaptive composite latest material field differs from the boundary field",
                ),
            )
        end
    end
    if phase.step == latest.step
        _ace_species_equal(current.species, old.species) ||
            throw(ArgumentError("adaptive composite material exchange changed particle values"))
    end
    if history !== nothing &&
       history.global_step == latest.step &&
       history.transition_count == series.count - 1 &&
       (latest.regrid_count == 0 || phase.last_regrid_report.step < latest.step)
        isequal(history.state.refinements, old.mesh.refinements) &&
            isequal(history.state.phi, old.phi) &&
            _ace_material_same_solve(history.state.last_solve_report, old.solve_report) ||
            throw(ArgumentError("adaptive composite material and physical-step fields disagree"))
    end
    return _ace_replay_series_regrid(st, current, phase, series, old)
end
