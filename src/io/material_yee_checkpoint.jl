function _my_payload(model)
    return deepcopy((
        integrator = :material_yee_pic,
        schema = _my_schema(model.configuration),
        configuration = model.configuration,
        phase = :synchronized_physical_velocity,
        frame = model.frame,
        receipt = model.receipt,
    ))
end

function _my_inventory(cfg, frame)
    Q = _exact_rational
    issued = count(b -> b.step <= frame.step, cfg.births)
    issued == frame.issued && length(frame.species) == length(cfg.initial) ||
        throw(ArgumentError("material Yee schedule cursor or population count differs"))
    initial_charge = retired = zero(_CompositeQ)
    must_keep =
        iszero(frame.step) ||
        iszero(cfg.max_contacts) ||
        all(pair -> all(isnothing, pair), cfg.collectors)
    for (s, (ps, initial)) in enumerate(zip(frame.species, cfg.initial))
        isequal((ps.q, ps.m), (initial.q, initial.m)) ||
            throw(ArgumentError("material Yee species factors differ"))
        id, weight, tag = copy(initial.id), copy(initial.weight), copy(initial.tag)
        initial_charge += Q(ps.q) * sum(Q, weight; init = zero(_CompositeQ))
        for j = 1:issued
            b = cfg.births[j]
            b.population == s || continue
            push!(id, b.id)
            push!(weight, b.weight)
            push!(tag, b.tag)
        end
        # Stable compaction makes the live IDs a subsequence of all entries
        # issued to date, including extinct rows of earlier batches.
        i = 1
        for j in eachindex(id)
            if i > length(ps.id) || id[j] != ps.id[i]
                retired += abs(Q(ps.q)) * Q(weight[j])
                continue
            end
            tag[j] == ps.tag[i] && isequal(weight[j], ps.weight[i]) ||
                throw(ArgumentError("material Yee marker tag or weight differs"))
            i += 1
        end
        i > length(ps.id) ||
            throw(ArgumentError("material Yee has an unissued or reordered marker"))
        must_keep &&
            length(ps.id) != length(id) &&
            throw(ArgumentError("material Yee lost a marker before collection was possible"))
    end
    sum(frame.charge) + sum(frame.surface) == initial_charge + sum(cfg.fixed) ||
        throw(ArgumentError("material Yee total charge differs from the initial inventory"))
    return retired
end

# Undo the known emission debits in the scratch array used for the live
# deposit. What remains can come only from retired IDs on collecting walls.
# The shares at a tied contact and the nodal weights are nonnegative and
# each sum to one, so neither sum of magnitudes can exceed the inventory.
function _my_check_collection!(surface, cfg, f, retired)
    Q = _exact_rational
    copyto!(surface, f.surface)
    faces = [f.totals[d][k].charge for d in eachindex(cfg.dx), k = 1:2]
    energy = [f.totals[d][k].energy for d in eachindex(cfg.dx), k = 1:2]
    momentum = [f.totals[d][k].momentum for d in eachindex(cfg.dx), k = 1:2]
    for i = 1:f.issued
        b = cfg.births[i]
        ps, k = cfg.initial[b.population], _aep_face_index(b.side)
        charge = Q(ps.q) * Q(b.weight)
        p, e = _my_kinetics(cfg, ps, Q(b.weight), map(Q, b.velocity))
        faces[b.axis, k] += charge
        energy[b.axis, k] += e
        momentum[b.axis, k] = map(+, momentum[b.axis, k], p)
        _my_deposit!(surface, cfg, map(Q, b.position), charge)
    end
    for d in eachindex(cfg.dx), k = 1:2
        isnothing(cfg.collectors[d][k]) &&
            !iszero(faces[d, k]) &&
            throw(ArgumentError("material Yee recorded collection on a returning face"))
    end
    total = zero(_CompositeQ)
    visible = fill(zero(_CompositeQ), size(faces))
    for I in CartesianIndices(surface)
        q = surface[I]
        iszero(q) && continue
        allowed = false
        for d in eachindex(cfg.dx)
            k = I[d] == 1 ? 1 : I[d] == size(surface, d) ? 2 : 0
            (iszero(k) || isnothing(cfg.collectors[d][k])) && continue
            allowed = true
            # A tied capture deposits on the intersection, so every incident
            # collector may count the entire node toward its own upper bound.
            signbit(q) == signbit(faces[d, k]) && (visible[d, k] += abs(q))
        end
        allowed || throw(ArgumentError("material Yee collected charge outside the collectors"))
        total += abs(q)
    end
    max(total, sum(abs, faces)) <= retired ||
        throw(ArgumentError("material Yee collection exceeds the charge of retired markers"))
    # Each cancellation at a node hides the same amount of both signs.
    hidden = (retired - total) / 2
    all(i -> abs(faces[i]) <= visible[i] + hidden, eachindex(faces)) ||
        throw(ArgumentError("material Yee collector charge differs from its nodal support"))

    # A simultaneous return shares its entire energy exchange among faces.
    # Only test elastic returns when no other incident law can exchange heat.
    elastic(face) =
        face === :specular || (face isa _AdaptiveYeeRestitutionFace && isone(face.coefficient))
    lossless = all(d -> all(elastic, cfg.wall_laws[d]), eachindex(cfg.dx))
    passive(face) = face === :specular || face isa _AdaptiveYeeRestitutionFace
    check_passive =
        cfg.policy === :pec_whitney_boris_contacts_v4 &&
        all(d -> all(passive, cfg.wall_laws[d]), eachindex(cfg.dx))
    for d in eachindex(cfg.dx), k = 1:2
        # Every triggered normal has a nonzero incoming velocity. A marker
        # with positive weight therefore contributes a strictly outward impulse.
        normal = momentum[d, k][d]
        (k == 1 ? normal <= 0 : normal >= 0) ||
            throw(ArgumentError("material Yee normal wall impulse points inward"))
        if iszero(cfg.max_contacts) || iszero(normal)
            all(iszero, momentum[d, k]) && iszero(energy[d, k]) && iszero(faces[d, k]) ||
                throw(ArgumentError("material Yee recorded a transfer without a normal contact"))
        end
        check_passive &&
            !lossless &&
            energy[d, k] < 0 &&
            throw(ArgumentError("material Yee passive walls cannot supply particle energy"))
        lossless || continue
        captured = !isnothing(cfg.collectors[d][k])
        (captured ? energy[d, k] >= 0 : iszero(energy[d, k])) ||
            throw(ArgumentError("material Yee energy differs from elastic returns and capture"))
    end
    return nothing
end

function _my_check_frame(cfg, f::_MYFrame{D,T}) where {D,T}
    f.step >= 0 && isfinite(f.time) && isequal(f.time, _fixed_step_replayed_time(cfg.dt, f.step)) ||
        throw(ArgumentError("material Yee clock differs from the configured schedule"))
    storage = (f.fields.E..., f.fields.B..., f.charge, f.surface)
    _my_population(cfg.g, f.species, cfg.c, cfg.relativistic, storage)
    _yee_validate_fields(f.fields, cfg.g)
    _yee_validate_pec(f.fields, cfg.g)
    deposited = _my_charge(cfg, f.species)
    size(f.charge) == size(f.surface) == size(cfg.fixed) && isequal(f.charge, deposited) ||
        throw(ArgumentError("material Yee deposited nodal charge differs"))
    for I in CartesianIndices(f.surface)
        isfinite(f.surface[I]) && (_my_wall(cfg.g, I) || iszero(f.surface[I])) || throw(
            ArgumentError("material Yee surface charge must be finite and supported on PEC nodes"),
        )
    end
    total = zero(_CompositeQ)
    for pair in f.totals, balance in pair
        row = (balance.charge, balance.momentum..., balance.energy)
        all(isfinite, row) && (f.step > 0 || all(iszero, row)) ||
            throw(ArgumentError("material Yee wall transfer history differs"))
        total += balance.charge
    end
    total == sum(f.surface) && (f.step > 0 || all(iszero, f.surface)) ||
        throw(ArgumentError("material Yee wall and surface charge differ"))
    if f.step == 0
        gauss = _my_gauss(cfg, f.fields, f.charge, f.surface)
        tolerance = 32 * _exact_rational(eps(T))
        scale = sum(d -> _exact_rational(maximum(abs, f.fields.B[d])) / cfg.dx[d], 1:D)
        gauss.residual <= tolerance * gauss.scale &&
            _my_magnetic_error(cfg, f.fields) <= tolerance * scale ||
            throw(ArgumentError("material Yee checkpoint seed violates field constraints"))
    end
    retired = _my_inventory(cfg, f)
    f.step > 0 && _my_check_collection!(deposited, cfg, f, retired)
    return nothing
end

function _my_match_frame(a, b)
    isequal(
        (a.fields.E, a.fields.B, a.charge, a.surface, a.totals, a.issued, a.time, a.step),
        (b.fields.E, b.fields.B, b.charge, b.surface, b.totals, b.issued, b.time, b.step),
    ) || throw(ArgumentError("material Yee field or surface state differs from replay"))
    for (ps, expected) in zip(a.species, b.species)
        isequal(
            (ps.x, ps.v, ps.weight, ps.id, ps.tag),
            (expected.x, expected.v, expected.weight, expected.id, expected.tag),
        ) || throw(ArgumentError("material Yee marker motion or inventory differs from replay"))
    end
    return nothing
end

# The v2 policy recorded the stored endpoint for a contact exactly at dt.
# Check that convention only for those files, then retain the exact replay.
function _my_legacy_events(events, dt::T) where {T}
    stop = _exact_rational(dt)
    return map(events) do event
        event.elapsed == stop || return event
        point = map(x -> _exact_rational(_from_exact(T, x)), event.point)
        merge(event, (; point))
    end
end

# Earlier relativistic states used a different kinetic-energy approximation.
# Recompute all known birth debits before replaying the most recent interval.
# Earlier returns and collections have no individual records left to replay.
function _my_update_birth_energy(old, cfg, f::_MYFrame{D}) where {D}
    f.issued == 0 && return f
    change = fill(zero(_CompositeQ), D, 2)
    for i = 1:f.issued
        b = cfg.births[i]
        ps = cfg.initial[b.population]
        v = map(_exact_rational, b.velocity)
        before = last(_my_kinetics(old, ps, b.weight, v))
        after = last(_my_kinetics(cfg, ps, b.weight, v))
        change[b.axis, _aep_face_index(b.side)] += before - after
    end
    totals = ntuple(D) do d
        ntuple(2) do k
            f0 = f.totals[d][k]
            (; f0..., energy = f0.energy + change[d, k])
        end
    end
    return _MYFrame(f.fields, f.species, f.charge, f.surface, totals, f.issued, f.time, f.step)
end

function _validate_checkpoint_state(s, model::MaterialYeePIC{D,T}) where {D,T}
    keys_expected = (:integrator, :schema, :configuration, :phase, :frame, :receipt)
    _validate_checkpoint_container(s, keys_expected)
    cfg = model.configuration
    same_type = typeof(s.configuration) === typeof(cfg)
    old_points = same_type && s.configuration.policy === :pec_whitney_boris_contacts_v2
    old_energy =
        cfg.relativistic &&
        same_type &&
        (old_points || s.configuration.policy === :pec_whitney_boris_contacts_v3)
    expected_cfg = old_points || old_energy ? merge(cfg, (; s.configuration.policy)) : cfg
    keys(s) == keys_expected &&
        s.integrator === :material_yee_pic &&
        s.schema === _my_schema(cfg) &&
        s.phase === :synchronized_physical_velocity &&
        s.frame isa _MYFrame{D,T} &&
        typeof(s.configuration) === typeof(cfg) &&
        isequal(s.configuration, expected_cfg) ||
        throw(ArgumentError("material Yee checkpoint family, phase or configuration differs"))
    _my_check_frame(expected_cfg, s.frame)
    r = s.receipt
    if s.frame.step == 0
        r === nothing || throw(ArgumentError("unstepped material Yee frame has a receipt"))
        return s.frame, nothing
    end
    expected = haskey(cfg, :collisions) ? _MYCollisionReceipt{D,T} : _MYReceipt{D,T}
    r isa expected &&
        0 < r.steps <= s.frame.step &&
        isequal(r.dt, cfg.dt) &&
        r.opening.step == s.frame.step - r.steps ||
        throw(ArgumentError("material Yee opening interval differs"))
    _my_check_frame(expected_cfg, r.opening)
    frame, replay = _my_advance(expected_cfg, r.opening, r.steps)
    _my_match_frame(s.frame, frame)
    events = old_points ? _my_legacy_events(replay.events, cfg.dt) : replay.events
    isequal(r.events, events) &&
        isequal(r.current, replay.current) &&
        isequal(r.work, replay.work) &&
        isequal(_my_transfers(r), _my_transfers(replay)) || throw(
        ArgumentError("material Yee contacts, current, collisions or energy differ from replay"),
    )
    if old_energy
        opening = _my_update_birth_energy(expected_cfg, cfg, r.opening)
        _my_check_frame(cfg, opening)
        return _my_advance(cfg, opening, r.steps)
    end
    return s.frame, replay
end

function save_checkpoint(path::AbstractString, model::MaterialYeePIC)
    return _my_operation(model) do
        _save_checkpoint(path, model, _my_payload(model))
    end
end

function archive_run(
    path::AbstractString,
    model::MaterialYeePIC;
    rng_seed::Integer = 0,
    boundary_desc::AbstractString = "Cartesian PEC material walls",
    normalization::AbstractString = "epsilon0=1, mu0=1/c^2",
    kwargs...,
)
    return _my_operation(model) do
        _archive_run(
            path,
            model,
            _my_payload(model);
            rng_seed,
            boundary_desc,
            normalization,
            kwargs...,
        )
    end
end

function _my_restore!(model, saved)
    return _my_operation(model) do
        model.frame, model.receipt = _validate_checkpoint_state(saved, model)
        model
    end
end

load_checkpoint!(model::MaterialYeePIC, path::AbstractString) =
    _my_restore!(model, deserialize(path))
load_archive!(model::MaterialYeePIC, path::AbstractString) =
    _my_restore!(model, load_run(path).state)
