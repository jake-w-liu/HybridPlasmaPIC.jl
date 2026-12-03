_ace_material_pair(left, right) =
    sum(i -> left[i] * right[i], eachindex(left, right); init = zero(_CompositeQ))

function _ace_material_work(before, after, source)
    mesh = before.mesh
    K0, K1 = before.operator, after.operator
    after.mesh === mesh &&
        K0.permittivity !== nothing &&
        K1.permittivity !== nothing &&
        !isequal(K0.permittivity, K1.permittivity) &&
        isequal(K0.neumann_load, K1.neumann_load) || throw(
        ArgumentError(
            "adaptive composite material exchange requires a changed dielectric on one mesh",
        ),
    )
    e0, e1 = K0.electrode, K1.electrode
    (
        (e0 === nothing && e1 === nothing) ||
        (e0 !== nothing && e1 !== nothing && e0.master == e1.master)
    ) || throw(ArgumentError("adaptive composite dielectric exchange changed the imposed voltage"))
    u0 = _acq_master_potential(mesh, before.phi)
    u1 = _acq_master_potential(mesh, after.phi)
    e0 === nothing || map!(+, u0, u0, e0.master)
    e1 === nothing || map!(+, u1, u1, e1.master)
    delta = u1 - u0
    all(i -> iszero(delta[i]), mesh.boundary) ||
        throw(ArgumentError("adaptive composite dielectric exchange changed a conductor potential"))

    a00, a01 = _acq_apply(K0, u0), _acq_apply(K0, u1)
    a10, a11 = _acq_apply(K1, u0), _acq_apply(K1, u1)
    c0, c1 = _ace_material_pair(u0, a01), _ace_material_pair(u0, a11)
    c0 == _ace_material_pair(u1, a00) && c1 == _ace_material_pair(u1, a10) ||
        throw(ArgumentError("adaptive composite material exchange lost reciprocal Q1 pairing"))
    cross = (c1 - c0) / 2
    field_before, field_after = _acq_energy(K0, before.phi), _acq_energy(K1, after.phi)
    field_before == _ace_material_pair(u0, a00) / 2 &&
        field_after == _ace_material_pair(u1, a11) / 2 || throw(
        ArgumentError("adaptive composite material energy differs from the full Q1 potential"),
    )

    load = K0.neumann_load
    forcing = load === nothing ? source.total : source.total - load
    r0, r1 = a00 - forcing, a11 - forcing
    mean_u, mean_r = (u0 + u1) / 2, (r0 + r1) / 2
    delta_r = r1 - r0
    z = zero(_CompositeQ)
    electrode_work = sum(i -> mean_u[i] * delta_r[i], mesh.boundary; init = z)
    residual_work = sum(i -> mean_u[i] * delta_r[i], mesh.free; init = z)
    material_work = -cross
    source_pairing = _ace_material_pair(delta, forcing)
    reciprocal_residual = sum(i -> delta[i] * mean_r[i], mesh.free; init = z)
    field_change = field_after - field_before
    field_change ==
    material_work + electrode_work + residual_work ==
    source_pairing + reciprocal_residual + cross || throw(
        ArgumentError("adaptive composite dielectric work does not close in both Q1 pairings"),
    )

    electrode_reference_jump = before.electrode_voltage_energy - after.electrode_voltage_energy
    electrode_reference_jump == electrode_work || throw(
        ArgumentError("adaptive composite dielectric exchange has a different electrode reference"),
    )
    return (;
        field_before,
        field_after,
        material_work,
        electrode_work,
        residual_work,
        electrode_reference_jump,
        cross,
        source_pairing,
        reciprocal_residual,
    )
end

"""
    set_dielectric_permittivity!(st::AdaptiveCompositeElectrostaticPIC, species, permittivity)

Change the active scalar, diagonal or symmetric positive definite dielectric
profile at a completed state on the original hierarchy. Supply a uniform
coefficient or one coefficient per leaf, using the constructor's format.
An identical active profile is a no-op. The transition holds the particles,
physical clock and imposed boundary profiles fixed and records signed material,
conductor and residual work from the two original Q1 fields. The model
admits one material change on a fixed hierarchy with fixed boundary profiles.
Ordinary physical steps can follow.
"""
function set_dielectric_permittivity!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species::AbstractVector,
    permittivity,
) where {D,T}
    _ace_acquire(st)
    try
        oldsource = _ace_ready(st, species)
        material = _acq_material_regions(st.mesh, permittivity)
        st._material !== nothing && material !== nothing || throw(
            ArgumentError(
                "adaptive composite material change needs two active dielectric profiles",
            ),
        )
        isequal(material, st._material) && return st
        st._material_transition === nothing &&
            iszero(st.regrid_count) &&
            iszero(_ace_boundary_count(st)) || throw(
            ArgumentError(
                "adaptive composite admits one material change on a fixed mesh and boundary profiles",
            ),
        )
        old = st._state::_AdaptiveCompositePhysical{D,T}
        operator = _ace_operator(st, st.mesh; material)
        private = _ace_copy(old.species, Val(D), T)
        state, source = _ace_physical(st, st.mesh, private; operator)
        source.total == oldsource.total ||
            throw(ArgumentError("adaptive composite material change altered the volume source"))
        transition = (
            before_permittivity = deepcopy(old.operator.permittivity),
            before = _ace_physical_history(st, old),
            after_phi = copy(state.phi),
            after_solve_report = deepcopy(state.solve_report),
            report = _ace_material_work(old, state, source),
        )
        phase = merge(
            _ace_phase(st),
            (
                epoch_start_time = st.time,
                epoch_start_step = st.step,
                material_transition = transition,
            ),
        )
        phi = copy(state.phi)
        configuration = _ace_configuration(st; permittivity_regions = material)
        _ace_physical_values(st, state, source)
        _ace_phase_check(st, state, nothing, phase; source)
        _ace_prepared(st, state, species, phi, nothing; material_transition = transition)
        st._material, st._configuration = material, configuration
        return _ace_publish!(st, state, phi, st._owners, st._components, st._counts, nothing, phase)
    finally
        _ace_release(st)
    end
end
