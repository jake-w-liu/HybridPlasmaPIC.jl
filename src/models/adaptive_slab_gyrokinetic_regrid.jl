function _agk_evaluate_potential(plan, u, x)
    mesh = plan.mesh
    point = map(mod, x, plan.lengths)
    leaf = _camr_locate(mesh, point)
    row = _camr_row(mesh.corners[leaf], mesh.rows, mesh.lower[leaf], mesh.upper[leaf], point)
    return sum((u[i] * w for (i, w) in row); init = zero(_AGKQ))
end

function _agk_transfer_energy(before, opening, after)
    mesh = after.mesh
    source = _acq_master_potential(before.mesh, opening.phi)
    potential = [_agk_evaluate_potential(before, source, mesh.vertices[v]) for v in mesh.masters]
    gauge = potential[mesh.gauge]
    potential .-= gauge
    return _agk_dot(potential, _acq_apply(after.operator, potential)) / 2
end

function _agk_remesh_work(before, opening, after, closing)
    projected = _agk_transfer_energy(before, opening, after)
    u0, u1 = opening.energy.field, closing.energy.field
    projected >= 0 ||
        throw(ArgumentError("interpolated adaptive gyrokinetic field energy is negative"))
    if issubset(before.mesh.refinements, Set(after.mesh.refinements))
        projected == u0 || throw(
            ArgumentError(
                "adaptive gyrokinetic refinement changed the nested Q1 interpolant energy",
            ),
        )
    end
    return (
        opening_field_energy = u0,
        interpolated_field_energy = projected,
        closing_field_energy = u1,
        interpolation_work = projected - u0,
        resolve_work = u1 - projected,
        mesh_work = u1 - u0,
    )
end

function _agk_regrid!(
    st::AdaptiveSlabGyrokineticPIC{T},
    mesh::CartesianAMRHierarchy{3,T},
    selection,
) where {T}
    cfg, old = st.configuration, st.plan
    _agk_mesh(mesh, cfg.nbase, cfg.L)
    isequal(mesh.addresses, old.mesh.addresses) && return st
    plan = _agk_plan(deepcopy(mesh), cfg)
    field, _ = _agk_field(st, plan, st.phase)
    work = _agk_remesh_work(old, st.field, plan, field)
    entry = _AGKRemeshEntry(mesh.refinements, st.time, st.step, work, selection)
    entries = st.remesh === nothing ? [entry] : [st.remesh.entries; entry]
    history = _AGKRemesh(entries, _agk_copy_phase(T, st.phase))
    mesh_work = st.mesh_work + work.mesh_work
    _agk_energy(field, st.kinetic) == st.initial_energy + st.evolution_work + mesh_work ||
        throw(ArgumentError("adaptive gyrokinetic transferred work does not close"))
    accepted = _agk_accept_field(field)
    st.plan, st.field, st._accepted_field, st.remesh = plan, field, accepted, history
    st.mesh_work, st.latest = mesh_work, nothing
    return st
end

"""
    regrid!(model::AdaptiveSlabGyrokineticPIC, mesh)

Transfer onto a balanced periodic hierarchy on the same base domain. The
marker phase and clock are retained. Interpolate the old Q1 field to observe
transfer work, then re-deposit the same ring measures and solve the new
instantaneous Gauss field before publishing.
"""
function regrid!(st::AdaptiveSlabGyrokineticPIC{T}, mesh::CartesianAMRHierarchy{3,T}) where {T}
    return _agk_operation(st) do
        _agk_ready(st, st.owners)
        return _agk_regrid!(st, mesh, nothing)
    end
end

function _agk_adapt_proposal(
    plan,
    field,
    inventory,
    volume,
    refine_threshold,
    coarsen_threshold,
    max_level,
    buffer,
    max_leaves,
)
    mesh = plan.mesh
    0 <= coarsen_threshold < refine_threshold ||
        throw(ArgumentError("adaptive gyrokinetic density thresholds need 0 ≤ coarsen < refine"))
    max_level >= maximum(first, mesh.addresses) && buffer >= 0 && max_leaves > 0 ||
        throw(ArgumentError("adaptive gyrokinetic maximum level, buffer or leaf budget is invalid"))
    basal = prod(BigInt, mesh.nbase)
    basal <= max_leaves ||
        throw(ArgumentError("adaptive gyrokinetic leaf budget is below its base mesh"))
    cap = Int((max_leaves - basal) ÷ 7)
    mean_density = inventory.absolute_charge / volume
    indicator = [q / (v * mean_density) for (q, v) in zip(field.leaf_absolute_charge, mesh.volumes)]
    refined = Set{_AGKAddress}(mesh.refinements)
    coarsened = 0
    # Coarsen only a complete set of current leaf siblings. Their parent's
    # exact volume average also lies below the threshold.
    for a in mesh.refinements
        children = _camr_children(a)
        ids = map(child -> get(mesh.leaf_index, child, 0), children)
        all(i -> i > 0 && indicator[i] <= coarsen_threshold, ids) || continue
        delete!(refined, a)
        coarsened = Base.checked_add(coarsened, 1)
    end
    tags = [
        a for (i, a) in enumerate(mesh.addresses) if
        a[1] < max_level && indicator[i] > refine_threshold
    ]
    denominators = _aca_denominators(mesh.nbase, max_level)
    _aca_buffer_tags!(refined, mesh, tags, denominators, buffer; cap)
    balance_refined = _aca_balance!(refined, mesh, denominators, max_level; cap)
    proposal = _camr_rebuild(mesh, Tuple(sort!(collect(refined))))
    selection = (;
        refine_threshold,
        coarsen_threshold,
        max_level,
        buffer,
        max_leaves,
        refine_tags = length(tags),
        coarsened,
        balance_refined,
    )
    return proposal, selection
end

"""
    adapt!(model::AdaptiveSlabGyrokineticPIC; refine_threshold, coarsen_threshold,
           max_level, buffer=1, max_leaves=typemax(Int))

Adapt to the accepted ring sample distribution. The indicator is each leaf's
absolute gyrocentre charge per volume divided by the domain average of that
quantity. Mark high-density leaves, coarsen low-density sibling groups, and
close the periodic 2:1 balance with the shared Cartesian planner.
"""
function adapt!(
    st::AdaptiveSlabGyrokineticPIC{T};
    refine_threshold::Real,
    coarsen_threshold::Real,
    max_level::Integer,
    buffer::Integer = 1,
    max_leaves::Integer = typemax(Int),
) where {T}
    return _agk_operation(st) do
        _agk_ready(st, st.owners)
        0 <= max_level <= typemax(Int) &&
            0 <= buffer <= typemax(Int) &&
            0 < max_leaves <= typemax(Int) ||
            throw(ArgumentError("adaptive gyrokinetic selection controls must fit Int"))
        hi = _require_finite_positive_real(
            "adaptive gyrokinetic refine threshold",
            refine_threshold,
            T,
        )
        lo = _require_finite_nonnegative_real(
            "adaptive gyrokinetic coarsen threshold",
            coarsen_threshold,
            T,
        )
        cfg = st.configuration
        mesh, selection = _agk_adapt_proposal(
            st.plan,
            st.field,
            cfg.inventory,
            cfg.volume,
            _exact_rational(hi),
            _exact_rational(lo),
            Int(max_level),
            Int(buffer),
            Int(max_leaves),
        )
        return _agk_regrid!(st, mesh, selection)
    end
end
