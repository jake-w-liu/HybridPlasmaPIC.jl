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
    initial_charge = zero(_CompositeQ)
    must_keep = frame.step == 0 || all(pair -> all(isnothing, pair), cfg.collectors)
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
            i > length(ps.id) && break
            id[j] == ps.id[i] || continue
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
    return nothing
end

function _my_check_frame(cfg, f::_MYFrame{D,T}) where {D,T}
    f.step >= 0 && isfinite(f.time) && isequal(f.time, _fixed_step_replayed_time(cfg.dt, f.step)) ||
        throw(ArgumentError("material Yee clock differs from the configured schedule"))
    storage = (f.fields.E..., f.fields.B..., f.charge, f.surface)
    _my_population(cfg.g, f.species, cfg.c, cfg.relativistic, storage)
    _yee_validate_fields(f.fields, cfg.g)
    _yee_validate_pec(f.fields, cfg.g)
    size(f.charge) == size(f.surface) == size(cfg.fixed) &&
        isequal(f.charge, _my_charge(cfg, f.species)) ||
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
    _my_inventory(cfg, f)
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

function _validate_checkpoint_state(s, model::MaterialYeePIC{D,T}) where {D,T}
    keys_expected = (:integrator, :schema, :configuration, :phase, :frame, :receipt)
    _validate_checkpoint_container(s, keys_expected)
    cfg = model.configuration
    legacy =
        typeof(s.configuration) === typeof(cfg) &&
        s.configuration.policy === :pec_whitney_boris_contacts_v2
    expected_cfg = legacy ? merge(cfg, (; policy = :pec_whitney_boris_contacts_v2)) : cfg
    keys(s) == keys_expected &&
        s.integrator === :material_yee_pic &&
        s.schema === _my_schema(cfg) &&
        s.phase === :synchronized_physical_velocity &&
        s.frame isa _MYFrame{D,T} &&
        typeof(s.configuration) === typeof(cfg) &&
        isequal(s.configuration, expected_cfg) ||
        throw(ArgumentError("material Yee checkpoint family, phase or configuration differs"))
    _my_check_frame(cfg, s.frame)
    r = s.receipt
    if s.frame.step == 0
        r === nothing || throw(ArgumentError("unstepped material Yee frame has a receipt"))
        return nothing
    end
    expected = haskey(cfg, :collisions) ? _MYCollisionReceipt{D,T} : _MYReceipt{D,T}
    r isa expected &&
        0 < r.steps <= s.frame.step &&
        isequal(r.dt, cfg.dt) &&
        r.opening.step == s.frame.step - r.steps ||
        throw(ArgumentError("material Yee opening interval differs"))
    _my_check_frame(cfg, r.opening)
    frame, replay = _my_advance(cfg, r.opening, r.steps)
    _my_match_frame(s.frame, frame)
    events = legacy ? _my_legacy_events(replay.events, cfg.dt) : replay.events
    isequal(r.events, events) &&
        isequal(r.current, replay.current) &&
        isequal(r.work, replay.work) &&
        isequal(_my_transfers(r), _my_transfers(replay)) || throw(
        ArgumentError("material Yee contacts, current, collisions or energy differ from replay"),
    )
    return replay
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
        receipt = _validate_checkpoint_state(saved, model)
        model.frame, model.receipt = saved.frame, receipt
        model
    end
end

load_checkpoint!(model::MaterialYeePIC, path::AbstractString) =
    _my_restore!(model, deserialize(path))
load_archive!(model::MaterialYeePIC, path::AbstractString) =
    _my_restore!(model, load_run(path).state)
