function _amr_maxwell_segment_clock(base, fast_dt, substeps, count)
    intervals = Base.checked_mul(count, substeps)
    time = _fixed_step_replayed_time(fast_dt, intervals, base.time)
    step = Base.checked_add(base.step, count)
    finest_step = Base.checked_add(base.finest_step, intervals)
    return (; time, step, finest_step)
end

function _amr_maxwell_energy_ledger(st)
    history = st._hierarchy_changes
    mesh_work = history === nothing ? zero(_CompositeQ) : history.mesh_work
    return st.initial_energy + st.splitting_work + st.rounding_work + mesh_work
end

function _amr_maxwell_origin(field, mesh = _ayt_topology_mesh(field.topology))
    return (
        nbase = mesh.nbase,
        lengths = mesh.L,
        periodic_axes = mesh.periodic_axes,
        refinements = mesh.refinements,
        c = field.c,
        constitutive = deepcopy(_amv_constitutive(field)),
    )
end

function _amr_maxwell_mesh_field(origin, origin_mesh, mesh, topology = AdaptiveYeeTopology(mesh))
    coefficients = origin.constitutive
    coefficients === nothing && return AdaptiveMaxwellVacuum(topology; c = origin.c)
    matches = [_camr_query(origin_mesh, mesh.lower[i], mesh.upper[i]) for i in eachindex(mesh.addresses)]
    any(isempty, matches) &&
        throw(ArgumentError("adaptive Maxwell multirate regrid leaf has no original material region"))
    permittivity = _ams_transfer_profile(coefficients.permittivity, matches)
    permeability = _ams_transfer_profile(coefficients.permeability, matches)
    return AdaptiveMaxwellVacuum(topology; c = origin.c, permittivity, permeability)
end

function _amr_maxwell_canonical_transfer(canonical, active)
    _ams_same_topology(canonical, active) &&
        canonical.cell_faces == active.cell_faces &&
        length(canonical.faces) == length(active.faces) || throw(
            ArgumentError("adaptive Maxwell multirate topology differs from canonical field transfer"),
        )
    same_faces = all(zip(canonical.faces, active.faces)) do pair
        a, b = pair
        (a.axis, a.lower, a.upper, a.cells, a.edges) == (b.axis, b.lower, b.upper, b.cells, b.edges)
    end
    same_faces ||
        throw(ArgumentError("adaptive Maxwell multirate face order differs from canonical transfer"))
    return nothing
end

function _amr_maxwell_regrid_candidate(
    field::AdaptiveMaxwellVacuum{T}, origin, origin_mesh, old_mesh, mesh, dt, limit,
) where {T}
    topology = field.topology
    before, after = AdaptiveYeeCoupling(old_mesh), AdaptiveYeeCoupling(mesh)
    _amr_maxwell_canonical_transfer(before.topology, topology)
    destination = _amr_maxwell_mesh_field(origin, origin_mesh, mesh, after.topology)
    levels, _, fast_dt, substeps = _amr_maxwell_schedule(destination, dt, limit)
    old_e, old_b = _amv_fields(field, field.electric, field.magnetic)
    old_curl = adaptive_yee_curl(topology, old_e)
    e, b, curl = _ayc_transfer_fields(before, after, old_e, old_b, old_curl)
    adaptive_yee_curl(after.topology, e) == curl ||
        throw(ArgumentError("adaptive Maxwell multirate transfer does not commute with curl"))
    _ayc_verify_divergence_transfer(before, after, old_b, b)
    _amv_magnetic_periods(after.topology, b) == _amv_magnetic_periods(topology, old_b) ||
        throw(ArgumentError("adaptive Maxwell multirate transfer changed its magnetic seam flux"))
    _amv_pec(destination._hodge, e, b)

    # Transfer the represented old Gauss cochain, including any rounding defect,
    # with the same nodal and wall-stratum map as fixed-charge Maxwell.
    q0 = _amv_electric_charge(field, _ayh_apply(field._hodge.electric, old_e))
    q1 = fill(zero(_CompositeQ), length(after.topology.vertices))
    _ams_regrid_charge!(
        (_field = destination, _material = nothing, _charge = q1), after,
        (_field = field, _material = nothing, _charge = q0),
    )
    measured = _amv_electric_charge(destination, _ayh_apply(destination._hodge.electric, e))
    free = destination._hodge.free_vertices
    corrected = if all(i -> !free[i] || measured[i] == q1[i], eachindex(free))
        e
    else
        result = e + _ams_gauss_electric(destination, q1 - measured)
        adaptive_yee_curl(after.topology, result) == curl ||
            throw(ArgumentError("adaptive Maxwell multirate Gauss correction changed the transferred curl"))
        corrected_charge = _amv_electric_charge(
            destination, _ayh_apply(destination._hodge.electric, result),
        )
        all(i -> !free[i] || corrected_charge[i] == q1[i], eachindex(free)) ||
            throw(ArgumentError("adaptive Maxwell multirate corrected bulk Gauss differs from the transfer"))
        result
    end
    _amv_pec(destination._hodge, corrected, b)

    electric, magnetic = _amv_materialize(T, corrected), _amv_materialize(T, b)
    stored_e, stored_b = _amv_fields(destination, electric, magnetic)
    work = (
        before = _amr_maxwell_energy(field, old_e, old_b),
        transferred = _amr_maxwell_energy(destination, e, b),
        corrected = _amr_maxwell_energy(destination, corrected, b),
        stored = _amr_maxwell_energy(destination, stored_e, stored_b),
    )
    _amv_publish!(destination, electric, magnetic, zero(T), 0, zero(T), zero(_CompositeQ))
    return (; field = destination, levels, fast_dt, substeps, work)
end

"""
    regrid!(model::AdaptiveMaxwellMultirate, mesh)

Transfer source-free fields to a canonical dyadic hierarchy on the same domain
at a completed macro boundary. Preserve the accepted clock and rebuild the
level-dependent schedule at the configured macro duration. Record the change
in represented physical field energy as mesh work.
"""
function regrid!(st::AdaptiveMaxwellMultirate{T}, mesh::CartesianAMRHierarchy{3,T}) where {T}
    _amr_maxwell_acquire(st)
    try
        st._source === nothing ||
            throw(ArgumentError("adaptive Maxwell multirate regrid requires source-free fields"))
        field = st._field
        topology = field.topology
        mesh.nbase == topology.nbase &&
            isequal(mesh.L, topology.L) &&
            mesh.periodic_axes == topology.periodic_axes &&
            !any(mesh.neumann_axes) || throw(
                ArgumentError("adaptive Maxwell multirate regrid must preserve domain and boundaries"),
            )
        clock = _amr_maxwell_clock(st)
        _camr_validate(mesh)
        isequal(mesh.addresses, topology.addresses) && return st
        old_mesh = _ayt_topology_mesh(topology)
        history = st._hierarchy_changes
        origin = history === nothing ? _amr_maxwell_origin(field, old_mesh) : history.origin
        origin_mesh = history === nothing ? old_mesh : CartesianAMRHierarchy(
            origin.nbase, origin.lengths, origin.refinements; periodic = origin.periodic_axes,
        )
        candidate = _amr_maxwell_regrid_candidate(
            field, origin, origin_mesh, old_mesh, mesh, st.dt, st._max_substeps,
        )
        candidate.work.before == _amr_maxwell_energy_ledger(st) ||
            throw(ArgumentError("adaptive Maxwell multirate opening field energy differs from its ledger"))
        _amr_maxwell_segment_clock(clock, candidate.fast_dt, candidate.substeps, 1)
        entry = _AdaptiveMaxwellRetiming(
            mesh.refinements, clock, candidate.fast_dt, candidate.substeps, candidate.work,
        )
        entries = history === nothing ? [entry] : [history.entries; entry]
        previous_work = history === nothing ? zero(_CompositeQ) : history.mesh_work
        changes = _AdaptiveMaxwellHierarchyChanges(
            origin, entries, copy(field.electric), copy(field.magnetic),
            previous_work + candidate.work.stored - candidate.work.before,
        )
        st._field, st._levels, st._fast_dt, st._substeps =
            candidate.field, candidate.levels, candidate.fast_dt, candidate.substeps
        st._latest = nothing
        st._hierarchy_changes = changes
        return st
    finally
        _amr_maxwell_release(st)
    end
end
