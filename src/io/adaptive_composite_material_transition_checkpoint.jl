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
    phi_old, report_old = _acq_solve(old.operator, source.total, st.rtol, st.atol, st.maxiter)
    isequal(phi_old, old.phi) && _ace_material_same_solve(report_old, old.solve_report) || throw(
        ArgumentError(
            "adaptive composite preceding dielectric field differs from the original solve",
        ),
    )
    after, after_source = _ace_physical(st, old.mesh, old.species)
    after_source.total == source.total &&
        isequal(after.phi, transition.after_phi) &&
        _ace_material_same_solve(after.solve_report, transition.after_solve_report) || throw(
        ArgumentError("adaptive composite ending dielectric field differs from the original solve"),
    )
    isequal(_ace_material_work(old, after, source), transition.report) || throw(
        ArgumentError("adaptive composite dielectric transition work differs from exact replay"),
    )
    if phase.step == before.global_step
        isequal(current.phi, after.phi) &&
            _ace_material_same_solve(current.solve_report, after.solve_report) &&
            _ace_species_equal(old.species, current.species) || throw(
            ArgumentError(
                "adaptive composite current dielectric state differs from its transition",
            ),
        )
    end
    return nothing
end
