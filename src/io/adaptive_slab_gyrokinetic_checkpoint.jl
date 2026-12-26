const _AGK_PAYLOAD = (
    :integrator,
    :schema,
    :configuration,
    :origin,
    :refinements,
    :time,
    :step,
    :species,
    :field,
    :kinetic,
    :initial_energy,
    :evolution_work,
    :mesh_work,
    :latest,
    :previous,
    :remesh,
)
const _AGK_SPECIES_STATE = (:X, :vpar, :q, :m, :mu, :weight, :id, :tag)

function _agk_checkpoint(st)
    _agk_ready(st, st.owners)
    species = [
        (;
            X = map(copy, u.X),
            vpar = copy(u.vpar),
            q = p.charge,
            m = p.mass,
            mu = copy(p.mu),
            weight = copy(p.weight),
            id = copy(p.id),
            tag = copy(p.tag),
        ) for (p, u) in zip(st.fixed, st.phase)
    ]
    return (;
        integrator = :adaptive_slab_gyrokinetic_pic,
        schema = 1,
        configuration = deepcopy(st.configuration),
        origin = st.origin,
        refinements = st.plan.mesh.refinements,
        time = st.time,
        step = st.step,
        species,
        field = deepcopy(_agk_field_record(st.field)),
        kinetic = deepcopy(st.kinetic),
        initial_energy = st.initial_energy,
        evolution_work = st.evolution_work,
        mesh_work = st.mesh_work,
        latest = deepcopy(st.latest),
        previous = st.latest === nothing ? nothing :
                   _agk_copy_phase(eltype(st.field.phi), st.previous),
        remesh = deepcopy(st.remesh),
    )
end

function _agk_checkpoint_keys(value, names)
    value isa NamedTuple && keys(value) == names ||
        throw(ArgumentError("adaptive gyrokinetic checkpoint record layout differs"))
    return nothing
end

function _agk_checkpoint_motion!(arrays, phase, cfg, ::Type{T}; species = false) where {T}
    phase isa Vector && length(phase) == length(cfg.counts) ||
        throw(ArgumentError("adaptive gyrokinetic checkpoint population layout differs"))
    for (p, n) in zip(phase, cfg.counts)
        if species
            _agk_checkpoint_keys(p, _AGK_SPECIES_STATE)
        else
            p isa _SlabGyroStage{T} ||
                throw(ArgumentError("adaptive gyrokinetic checkpoint phase has invalid vectors"))
        end
        p.X isa NTuple{3,Vector{T}} &&
            p.vpar isa Vector{T} &&
            all(a -> length(a) == n && all(isfinite, a), (p.X..., p.vpar)) ||
            throw(ArgumentError("adaptive gyrokinetic checkpoint phase has invalid vectors"))
        for d = 1:3
            all(x -> 0 <= x < cfg.L[d], p.X[d]) || throw(
                ArgumentError("adaptive gyrokinetic checkpoint position is outside its chart"),
            )
        end
        append!(arrays, (p.X..., p.vpar))
    end
    return nothing
end

function _agk_validate_solved_state(saved, st::AdaptiveSlabGyrokineticPIC{T}) where {T}
    cfg = st.configuration
    _agk_checkpoint_keys(saved, _AGK_PAYLOAD)
    saved.integrator === :adaptive_slab_gyrokinetic_pic &&
        saved.schema === 1 &&
        typeof(saved.configuration) === typeof(cfg) &&
        isequal(saved.configuration, cfg) &&
        isequal(saved.origin, st.origin) &&
        saved.refinements isa Tuple || throw(
        ArgumentError("adaptive gyrokinetic checkpoint family, geometry or fixed policy differs"),
    )
    saved.step isa Int &&
        saved.step >= 0 &&
        saved.time isa T &&
        isequal(saved.time, _fixed_step_replayed_time(cfg.dt, saved.step)) ||
        throw(ArgumentError("adaptive gyrokinetic checkpoint clock differs"))
    _agk_checkpoint_keys(saved.field, (:phi, :source, :report, :energy))
    saved.field.phi isa Vector{T} &&
        all(isfinite, saved.field.phi) &&
        saved.field.source isa Vector{_AGKQ} &&
        all(_sce_q_finite, saved.field.source) &&
        saved.field.energy isa _AGKFieldEnergy &&
        saved.kinetic isa _AGKKinetic &&
        all(_sce_q_finite, (saved.field.energy..., saved.kinetic...)) &&
        all(
            x -> x isa _AGKQ && _sce_q_finite(x),
            (saved.initial_energy, saved.evolution_work, saved.mesh_work),
        ) &&
        saved.initial_energy >= 0 &&
        saved.field.energy.field + _agk_kinetic_total(saved.kinetic) ==
        saved.initial_energy + saved.evolution_work + saved.mesh_work ||
        throw(ArgumentError("adaptive gyrokinetic checkpoint field and kinetic ledger differs"))
    arrays = AbstractArray[saved.field.phi, saved.field.source]
    _agk_checkpoint_motion!(arrays, saved.species, cfg, T; species = true)
    for (incoming, p) in zip(saved.species, st.fixed)
        incoming.q isa T &&
            incoming.m isa T &&
            isequal((incoming.q, incoming.m), (p.charge, p.mass)) &&
            incoming.mu isa Vector{T} &&
            incoming.weight isa Vector{T} &&
            incoming.id isa Vector{UInt64} &&
            incoming.tag isa Vector{UInt32} &&
            isequal(
                (incoming.mu, incoming.weight, incoming.id, incoming.tag),
                (p.mu, p.weight, p.id, p.tag),
            ) || throw(ArgumentError("adaptive gyrokinetic checkpoint fixed marker data differs"))
        append!(arrays, (incoming.mu, incoming.weight, incoming.id, incoming.tag))
    end
    if saved.latest === nothing
        saved.previous === nothing ||
            throw(ArgumentError("adaptive gyrokinetic checkpoint has an unbound opening phase"))
    else
        saved.latest isa _AGKWork && saved.previous isa Vector{_SlabGyroStage{T}} || throw(
            ArgumentError("adaptive gyrokinetic checkpoint step witness has the wrong layout"),
        )
        _agk_checkpoint_motion!(arrays, saved.previous, cfg, T)
    end
    if saved.remesh !== nothing
        saved.remesh isa _AGKRemesh{T} && !isempty(saved.remesh.entries) ||
            throw(ArgumentError("adaptive gyrokinetic checkpoint remesh history is invalid"))
        _agk_checkpoint_motion!(arrays, saved.remesh.opening, cfg, T)
    end
    _agk_independent(arrays)
    return nothing
end

function _validate_checkpoint_state(saved, st::AdaptiveSlabGyrokineticPIC)
    _agk_rebuild!(st, saved)
    return nothing
end

function _agk_replay_mesh(cfg, refinements)
    mesh = CartesianAMRHierarchy(cfg.nbase, cfg.L, refinements; periodic = true)
    isequal(mesh.refinements, refinements) ||
        throw(ArgumentError("adaptive gyrokinetic checkpoint refinements are not canonical"))
    return mesh
end

function _agk_validate_transfer(entry)
    w = entry.work
    all(x -> _sce_q_finite(x), values(w)) &&
        min(w.opening_field_energy, w.interpolated_field_energy, w.closing_field_energy) >= 0 &&
        w.interpolation_work == w.interpolated_field_energy - w.opening_field_energy &&
        w.resolve_work == w.closing_field_energy - w.interpolated_field_energy &&
        w.mesh_work == w.interpolation_work + w.resolve_work ||
        throw(ArgumentError("adaptive gyrokinetic checkpoint remesh work does not close"))
    return nothing
end

function _agk_replay_selection(st, plan, field, saved, target)
    saved === nothing && return nothing
    cfg = st.configuration
    proposal, actual = _agk_adapt_proposal(
        plan,
        field,
        cfg.inventory,
        cfg.volume,
        saved.refine_threshold,
        saved.coarsen_threshold,
        saved.max_level,
        saved.buffer,
        saved.max_leaves,
    )
    isequal(actual, saved) && isequal(proposal.refinements, target.refinements) ||
        throw(ArgumentError("adaptive gyrokinetic checkpoint density selection did not replay"))
    return nothing
end

function _agk_replay_mesh_calendar(st, saved)
    cfg = st.configuration
    mesh = _agk_replay_mesh(cfg, saved.origin)
    remesh = saved.remesh
    if remesh === nothing
        isequal(mesh.refinements, saved.refinements) && iszero(saved.mesh_work) ||
            throw(ArgumentError("adaptive gyrokinetic checkpoint lacks its remesh history"))
        return _agk_plan(mesh, cfg), 0, nothing
    end
    total = zero(_AGKQ)
    previous = nothing
    old_mesh = mesh
    for entry in remesh.entries
        0 <= entry.step <= saved.step &&
            isequal(entry.time, _fixed_step_replayed_time(cfg.dt, entry.step)) || throw(
            ArgumentError("adaptive gyrokinetic remesh clock is outside the accepted history"),
        )
        if previous !== nothing
            entry.step >= previous.step && (
                entry.step != previous.step ||
                entry.work.opening_field_energy == previous.work.closing_field_energy
            ) || throw(ArgumentError("adaptive gyrokinetic adjacent remesh work or clocks differ"))
        end
        _agk_validate_transfer(entry)
        old_mesh, mesh = mesh, _agk_replay_mesh(cfg, entry.refinements)
        !isequal(old_mesh.refinements, mesh.refinements) ||
            throw(ArgumentError("adaptive gyrokinetic replay includes an unchanged hierarchy"))
        selection = entry.selection
        if selection !== nothing
            all(_sce_q_finite, (selection.refine_threshold, selection.coarsen_threshold)) &&
                0 <= selection.coarsen_threshold < selection.refine_threshold &&
                selection.max_level >=
                max(maximum(first, old_mesh.addresses), maximum(first, mesh.addresses)) &&
                selection.max_leaves >= length(mesh.addresses) &&
                min(
                    selection.buffer,
                    selection.refine_tags,
                    selection.coarsened,
                    selection.balance_refined,
                ) >= 0 || throw(
                ArgumentError(
                    "adaptive gyrokinetic remesh selection violates its recorded controls",
                ),
            )
        end
        previous = entry
        total += entry.work.mesh_work
    end
    isequal(mesh.refinements, saved.refinements) && total == saved.mesh_work ||
        throw(ArgumentError("adaptive gyrokinetic active mesh or cumulative work differs"))
    old, new = _agk_plan(old_mesh, cfg), _agk_plan(mesh, cfg)
    opening, _ = _agk_field(st, old, remesh.opening)
    closing, _ = _agk_field(st, new, remesh.opening)
    _agk_replay_selection(st, old, opening, previous.selection, mesh)
    work = _agk_remesh_work(old, opening, new, closing)
    isequal(work, previous.work) ||
        throw(ArgumentError("adaptive gyrokinetic latest remesh did not replay"))
    kinetic = _agk_kinetic(st, remesh.opening)
    return new, previous.step, _agk_energy(closing, kinetic)
end

# Writers and readers must verify the same latest regrid and trajectory.
# Only the private candidate and stage scratch may change during replay.
function _agk_rebuild!(st::AdaptiveSlabGyrokineticPIC{T}, saved) where {T}
    _agk_validate_solved_state(saved, st)
    plan, segment_step, remesh_energy = _agk_replay_mesh_calendar(st, saved)
    current = _agk_copy_phase(T, saved.species)
    segment_energy = remesh_energy === nothing ? saved.initial_energy : remesh_energy
    if saved.step == segment_step
        saved.latest === nothing || throw(
            ArgumentError(
                "adaptive gyrokinetic checkpoint has a step report at a segment boundary",
            ),
        )
        if saved.remesh !== nothing
            _agk_same_phase(current, saved.remesh.opening) || throw(
                ArgumentError(
                    "adaptive gyrokinetic remesh must retain marker coordinates and velocities",
                ),
            )
        end
        field, _ = _agk_field(st, plan, current)
        kinetic = _agk_kinetic(st, current)
        _agk_energy(field, kinetic) == segment_energy ||
            throw(ArgumentError("adaptive gyrokinetic segment opening energy differs"))
        previous = _agk_copy_phase(T, current)
    else
        saved.latest isa _AGKWork ||
            throw(ArgumentError("adaptive gyrokinetic checkpoint lacks its latest accepted step"))
        previous = _agk_copy_phase(T, saved.previous)
        field, kinetic, work = _agk_propose!(st, plan, previous, st.candidate)
        _agk_same_phase(st.candidate, current) && isequal(work, saved.latest) || throw(
            ArgumentError("adaptive gyrokinetic latest RK4 trajectory or work did not replay"),
        )
        if saved.step == segment_step + 1
            work.opening_energy == segment_energy &&
                (saved.remesh === nothing || _agk_same_phase(previous, saved.remesh.opening)) ||
                throw(
                    ArgumentError(
                        "adaptive gyrokinetic first macro does not start at the transferred phase",
                    ),
                )
        end
    end
    _agk_evolution_history(saved.step, saved.latest, saved.evolution_work)
    isequal(_agk_field_record(field), saved.field) && isequal(kinetic, saved.kinetic) || throw(
        ArgumentError("adaptive gyrokinetic endpoint potential, charge or energy did not replay"),
    )
    return (; plan, field, kinetic, current, previous)
end

function _agk_restore!(st::AdaptiveSlabGyrokineticPIC, saved)
    (; plan, field, kinetic, current, previous) = _agk_rebuild!(st, saved)
    remesh = deepcopy(saved.remesh)
    accepted = _agk_accept_field(field)
    _sg_copy!(st.owners, current)
    st.plan, st.field, st._accepted_field, st.kinetic = plan, field, accepted, kinetic
    st.phase, st.previous = current, previous
    st.time, st.step, st.latest, st.remesh = saved.time, saved.step, saved.latest, remesh
    st.initial_energy, st.evolution_work, st.mesh_work =
        saved.initial_energy, saved.evolution_work, saved.mesh_work
    return st
end

function save_checkpoint(path::AbstractString, st::AdaptiveSlabGyrokineticPIC)
    return _agk_operation(st) do
        return _save_checkpoint(path, st, _agk_checkpoint(st))
    end
end

function load_checkpoint!(st::AdaptiveSlabGyrokineticPIC, path::AbstractString)
    return _agk_operation(st) do
        _agk_bind(st, st.owners)
        return _agk_restore!(st, Serialization.deserialize(path))
    end
end

function archive_run(
    path::AbstractString,
    st::AdaptiveSlabGyrokineticPIC;
    normalization::AbstractString = "coherent SI-form",
    kwargs...,
)
    return _agk_operation(st) do
        return _archive_run(path, st, _agk_checkpoint(st); normalization, kwargs...)
    end
end

function load_archive!(st::AdaptiveSlabGyrokineticPIC, path::AbstractString)
    return _agk_operation(st) do
        _agk_bind(st, st.owners)
        return _agk_restore!(st, load_run(path).state)
    end
end
