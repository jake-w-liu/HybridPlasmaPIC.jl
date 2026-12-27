function _amr_maxwell_segment_clock(
    base::_AdaptiveMaxwellMacroClock,
    fast_dt::Union{Float32,Float64},
    substeps::Int,
    count::Int,
)
    intervals = Base.checked_mul(count, substeps)
    start = base.time
    time = if fast_dt isa Float32 && start isa Float32
        _fixed_step_replayed_time(fast_dt, intervals, start)
    elseif fast_dt isa Float64 && start isa Float64
        _fixed_step_replayed_time(fast_dt, intervals, start)
    else
        throw(ArgumentError("multirate Maxwell clock precision differs from the timestep"))
    end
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
    record = (
        nbase = mesh.nbase,
        lengths = mesh.L,
        periodic_axes = mesh.periodic_axes,
        refinements = mesh.refinements,
        c = field.c,
        constitutive = deepcopy(_amv_constitutive(field)),
    )
    return _ayt_geometry_record(record, field.topology)
end

function _amr_maxwell_mesh_medium(origin, origin_mesh, mesh)
    coefficients = origin.constitutive
    coefficients === nothing && return (permittivity = nothing, permeability = nothing)
    matches =
        [_camr_query(origin_mesh, mesh.lower[i], mesh.upper[i]) for i in eachindex(mesh.addresses)]
    any(isempty, matches) && throw(
        ArgumentError("adaptive Maxwell multirate regrid leaf has no original material region"),
    )
    permittivity = _ams_transfer_profile(coefficients.permittivity, matches)
    permeability = _ams_transfer_profile(coefficients.permeability, matches)
    return (; permittivity, permeability)
end

function _amr_maxwell_mesh_field(
    origin,
    origin_mesh,
    mesh,
    topology = AdaptiveYeeTopology(mesh; legacy_numbering = _ayt_legacy_record(origin)),
)
    _ayt_check_numbering(origin, topology)
    medium = _amr_maxwell_mesh_medium(origin, origin_mesh, mesh)
    return AdaptiveMaxwellVacuum(topology; c = origin.c, medium...)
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
    same_faces || throw(
        ArgumentError("adaptive Maxwell multirate face order differs from canonical transfer"),
    )
    return nothing
end

function _amr_maxwell_regrid_candidate(
    field::AdaptiveMaxwellVacuum{T},
    origin,
    origin_mesh,
    old_mesh,
    mesh,
    dt,
    limit,
    prescribed_charge = nothing,
) where {T}
    topology = field.topology
    legacy_numbering = topology.legacy_numbering
    before = AdaptiveYeeCoupling(old_mesh; legacy_numbering)
    after = AdaptiveYeeCoupling(mesh; legacy_numbering)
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

    # The prescribed source owns its nodal charge. A source-free field
    # instead transfers the represented divergence of its displacement.
    q0 =
        prescribed_charge === nothing ?
        _amv_electric_charge(field, _ayh_apply(field._hodge.electric, old_e)) :
        _ams_charge(topology, prescribed_charge)
    q1 = fill(zero(_CompositeQ), length(after.topology.vertices))
    _ams_regrid_charge!(
        (_field = destination, _material = nothing, _charge = q1),
        after,
        (_field = field, _material = nothing, _charge = q0),
    )
    measured = _amv_electric_charge(destination, _ayh_apply(destination._hodge.electric, e))
    free = destination._hodge.free_vertices
    corrected = if all(i -> !free[i] || measured[i] == q1[i], eachindex(free))
        e
    else
        result = e + _ams_gauss_electric(destination, q1 - measured)
        adaptive_yee_curl(after.topology, result) == curl || throw(
            ArgumentError(
                "adaptive Maxwell multirate Gauss correction changed the transferred curl",
            ),
        )
        corrected_charge =
            _amv_electric_charge(destination, _ayh_apply(destination._hodge.electric, result))
        all(i -> !free[i] || corrected_charge[i] == q1[i], eachindex(free)) || throw(
            ArgumentError(
                "adaptive Maxwell multirate corrected bulk Gauss differs from the transfer",
            ),
        )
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
    charge = prescribed_charge === nothing ? nothing : q1
    return (; field = destination, levels, fast_dt, substeps, work, charge)
end

function _amr_maxwell_regrid_source_opening(st, field, source, history, before_e, before_b)
    source === nothing && return nothing
    if iszero(field.step) && history !== nothing
        return history.source_opening
    end
    first_transfer = history === nothing ? 1 : Base.checked_add(length(history.entries), 1)
    return _AdaptiveMaxwellSourceRegrid(
        first_transfer,
        before_e,
        before_b,
        st._latest,
        deepcopy(source),
        st.splitting_work,
        st.rounding_work,
    )
end

function _amr_maxwell_require_regrid_policy(st)
    first(st._levels).moments === nothing && st._field.metric === :standard ||
        throw(ArgumentError("adaptive Maxwell moment policies require fixed topology"))
    return nothing
end

"""
    regrid!(model::AdaptiveMaxwellMultirate, mesh)

Transfer fields and any prescribed nodal charge to a canonical dyadic
hierarchy on the same domain at a completed macro boundary. Preserve the
accepted clock and rebuild the level-dependent schedule at the configured
macro duration. Record the change in represented physical field energy as
mesh work. Requires the original leaf split and standard metric.
"""
function regrid!(st::AdaptiveMaxwellMultirate{T}, mesh::CartesianAMRHierarchy{3,T}) where {T}
    _amr_maxwell_acquire(st)
    try
        _amr_require_synchronized(st)
        _amr_maxwell_require_regrid_policy(st)
        field, source = st._field, st._source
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
        origin_mesh =
            history === nothing ? old_mesh :
            CartesianAMRHierarchy(
                origin.nbase,
                origin.lengths,
                origin.refinements;
                periodic = origin.periodic_axes,
            )
        charge = source === nothing ? nothing : source.charge
        source_work = source === nothing ? zero(_CompositeQ) : source.total_work
        candidate = _amr_maxwell_regrid_candidate(
            field,
            origin,
            origin_mesh,
            old_mesh,
            mesh,
            st.dt,
            st._max_substeps,
            charge,
        )
        candidate.work.before == _amr_maxwell_energy_ledger(st) - source_work || throw(
            ArgumentError(
                "adaptive Maxwell multirate opening field energy differs from its ledger",
            ),
        )
        _amr_maxwell_segment_clock(clock, candidate.fast_dt, candidate.substeps, 1)
        entry = _AdaptiveMaxwellRetiming(
            mesh.refinements,
            clock,
            candidate.fast_dt,
            candidate.substeps,
            candidate.work,
        )
        entries = history === nothing ? [entry] : [history.entries; entry]
        previous_work = history === nothing ? zero(_CompositeQ) : history.mesh_work
        before_e, before_b = copy(field.electric), copy(field.magnetic)
        source_opening =
            _amr_maxwell_regrid_source_opening(st, field, source, history, before_e, before_b)
        changes = _AdaptiveMaxwellHierarchyChanges(
            origin,
            entries,
            before_e,
            before_b,
            previous_work + candidate.work.stored - candidate.work.before,
            source_opening,
        )
        partition = _amrp_regrid(st._partition, candidate.field, old_mesh, mesh)
        if partition !== nothing
            destination = candidate.field
            e, b = _amv_fields(destination, destination.electric, destination.magnetic)
            _amrp_admit_field(destination, partition, e, b) == candidate.work.stored || throw(
                ArgumentError(
                    "adaptive Maxwell partition differs from the transferred field energy",
                ),
            )
        end
        next_charge = candidate.charge
        if source !== nothing
            next_charge isa Vector{_CompositeQ} ||
                throw(ArgumentError("sourced Maxwell regrid lacks the transferred charge"))
        end
        st._field, st._levels, st._fast_dt, st._substeps =
            candidate.field, candidate.levels, candidate.fast_dt, candidate.substeps
        st._latest = nothing
        st._hierarchy_changes = changes
        st._partition = partition
        if source !== nothing
            source.charge, source.impulse, source.last_work =
                next_charge::Vector{_CompositeQ}, nothing, zero(_CompositeQ)
        end
        return st
    finally
        _amr_maxwell_release(st)
    end
end
