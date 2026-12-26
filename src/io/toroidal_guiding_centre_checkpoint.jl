const _TGC_CHECKPOINT_KEYS = (
    :integrator,
    :schema,
    :phase,
    :configuration,
    :populations,
    :momentum,
    :initial_energy,
    :histories,
    :events,
    :report,
    :opening,
    :elapsed,
    :time,
    :last_dt,
    :step,
)

function _tgc_checkpoint_snapshot(st)
    return deepcopy((
        integrator = :toroidal_guiding_centre,
        schema = 1,
        phase = :synchronous_canonical_toroidal_v1,
        configuration = st.configuration,
        populations = st.populations,
        momentum = st.momentum,
        initial_energy = st.initial_energy,
        histories = st.histories,
        events = st.events,
        report = st.report,
        opening = st.opening,
        elapsed = st.elapsed,
        time = st.time,
        last_dt = st.last_dt,
        step = st.step,
    ))
end

# Every step is an integer multiple of the smallest positive T. Mirror
# brackets and their differences also admit up to precision(T) halvings.
function _tgc_time_denominator(::Type{T}) where {T}
    return denominator(_exact_rational(nextfloat(zero(T))))
end

_tgc_time_on_grid(x, limit) = isfinite(x) && ispow2(denominator(x)) && denominator(x) <= limit

function _tgc_validate_history(
    histories,
    populations::Vector{GyrocentreSet{T}},
    elapsed,
    step,
) where {T}
    histories isa Vector{Vector{_TGCBounces}} && length(histories) == length(populations) ||
        throw(ArgumentError("tokamak checkpoint bounce history has an invalid layout"))
    # Each degree-six turning polynomial provides at most six roots
    # in its accepted right-closed interval.
    max_turns = 6 * BigInt(step)
    width = elapsed / (big(1) << precision(T))
    limit = _tgc_time_denominator(T) << precision(T)
    for (rows, ps) in zip(histories, populations)
        length(rows) == length(ps.weight) || throw(
            ArgumentError("tokamak checkpoint bounce history differs from the particle inventory"),
        )
        for (i, h) in enumerate(rows)
            intervals = (h.positive, h.negative)
            0 <= h.count <= max_turns &&
                count(!isnothing, intervals) == min(2, h.count) &&
                (h.period === nothing) == (h.count < 3) || throw(
                ArgumentError("tokamak checkpoint bounce counts differ from the recorded brackets"),
            )
            iszero(h.count) && continue
            iszero(ps.mu[i]) &&
                throw(ArgumentError("tokamak checkpoint zero-moment marker has a turn"))
            for bracket in intervals
                bracket === nothing && continue
                all(x -> _tgc_time_on_grid(x, limit), bracket) &&
                    0 <= bracket[1] <= bracket[2] <= elapsed &&
                    bracket[2] > 0 &&
                    bracket[2] - bracket[1] <= width ||
                    throw(ArgumentError("tokamak checkpoint bounce bracket exceeds its clock"))
            end
            p, n = intervals
            positive = n === nothing || (p !== nothing && n[2] <= p[1])
            latest, other = positive ? (p, n) : (n, p)
            latest === nothing && throw(ArgumentError("tokamak checkpoint lacks a latest turn"))
            if other !== nothing
                other[2] <= latest[1] && other != latest ||
                    throw(ArgumentError("tokamak checkpoint opposite bounce brackets overlap"))
            end
            v = ps.vpar[i]
            if iszero(v)
                latest == (elapsed, elapsed) ||
                    throw(ArgumentError("tokamak checkpoint closing turn differs from its clock"))
            else
                (v > 0) == positive || throw(
                    ArgumentError("tokamak checkpoint outgoing turn differs from parallel speed"),
                )
            end
            if h.period !== nothing
                all(x -> _tgc_time_on_grid(x, limit), h.period) ||
                    throw(ArgumentError("tokamak checkpoint period cannot follow its turn history"))
                # Invert the two endpoint subtractions in _tgc_record_bounce.
                # The previous turn with this sign precedes the opposite one.
                lo, hi = latest[2] - h.period[2], latest[1] - h.period[1]
                other !== nothing &&
                    0 <= lo <= hi <= other[1] &&
                    hi > 0 &&
                    hi - lo <= width &&
                    (lo, hi) != other &&
                    (lo, hi) != latest ||
                    throw(ArgumentError("tokamak checkpoint period cannot follow its turn history"))
            end
        end
    end
    return nothing
end

function _tgc_validate_seed_values(
    cfg,
    populations::Vector{GyrocentreSet{T}},
    momentum,
    energies,
) where {T}
    Q = _exact_rational
    for (k, ps) in enumerate(populations)
        q, m = Q(ps.q), Q(ps.m)
        for i in eachindex(ps.weight)
            x, z = Q(ps.X[1][i]), Q(ps.X[2][i])
            field = _tgc_magnitude(cfg, T, x, z)
            v = Q(ps.vpar[i])
            momentum[k][i] == q * field.ψ + m * v * field.R * field.I / field.norm &&
                energies[k][i] == m * v^2 / 2 + Q(ps.mu[i]) * field.B || throw(
                ArgumentError("tokamak initial checkpoint canonical momentum or energy differs"),
            )
        end
    end
    return nothing
end

function _tgc_opening_particles(
    cfg,
    populations::Vector{GyrocentreSet{T}},
    momentum,
    opening,
) where {T}
    Q = _exact_rational
    opened = GyrocentreSet{T}[]
    for (k, ps) in enumerate(populations)
        x = opening.coordinates[k]
        n = length(ps.weight)
        all(d -> length(x[d]) == n && all(isfinite, x[d]), 1:3) && all(t -> 0 <= t < 1, x[3]) ||
            throw(ArgumentError("tokamak checkpoint opening coordinates differ from its chart"))
        # The history needs the opening speed. The subsequent report
        # computes and checks the energy and canonical residual.
        q, m = Q(ps.q), Q(ps.m)
        velocity = Vector{T}(undef, n)
        for i = 1:n
            field = _tgc_magnitude(cfg, T, Q(x[1][i]), Q(x[2][i]))
            velocity[i] = _tgc_speed(T, field, momentum[k][i], q, m)
        end
        push!(opened, GyrocentreSet{T}(x, velocity, ps.mu, ps.weight, ps.id, ps.tag, ps.q, ps.m))
    end
    return opened
end

function _tgc_checkpoint_replay(s, st::ToroidalGuidingCentre{T}) where {T}
    _validate_checkpoint_container(s, _TGC_CHECKPOINT_KEYS)
    keys(s) == _TGC_CHECKPOINT_KEYS &&
        s.integrator === :toroidal_guiding_centre &&
        s.schema === 1 &&
        s.phase === :synchronous_canonical_toroidal_v1 ||
        throw(ArgumentError("tokamak guiding-centre checkpoint family or phase differs"))
    cfg = st.configuration
    typeof(s.configuration) === typeof(cfg) && isequal(s.configuration, cfg) ||
        throw(ArgumentError("tokamak checkpoint equilibrium or orbit policy differs"))
    _validate_checkpoint_clock_state(s, T)
    s.elapsed isa _TGCQ &&
        isfinite(s.elapsed) &&
        s.elapsed >= 0 &&
        s.last_dt isa T &&
        isfinite(s.last_dt) &&
        s.last_dt >= 0 &&
        isequal(s.time, _tah_round(T, s.elapsed, "tokamak checkpoint clock")) ||
        throw(ArgumentError("tokamak checkpoint exact elapsed time differs from the stored clock"))

    populations = s.populations
    inventory = st._accepted.populations
    populations isa Vector{GyrocentreSet{T}} && length(populations) == length(inventory) ||
        throw(ArgumentError("tokamak checkpoint populations differ from the target inventory"))
    _tgc_check_particles(populations)
    n = length(populations)
    s.momentum isa Vector{Vector{_TGCQ}} &&
        s.initial_energy isa Vector{Vector{_TGCQ}} &&
        length(s.momentum) == length(s.initial_energy) == n &&
        s.events isa Vector{_TGCEvent} &&
        s.report isa _TGCReport ||
        throw(ArgumentError("tokamak checkpoint invariant or event history has an invalid layout"))
    arrays =
        Any[s.momentum, s.initial_energy, s.momentum..., s.initial_energy..., s.histories, s.events]
    bounds = _tgc_momentum_bounds(cfg)
    for (k, (ps, target)) in enumerate(zip(populations, inventory))
        isequal(
            (ps.q, ps.m, ps.mu, ps.weight, ps.id, ps.tag),
            (target.q, target.m, target.mu, target.weight, target.id, target.tag),
        ) || throw(ArgumentError("tokamak checkpoint fixed population inventory differs"))
        length(s.momentum[k]) == length(s.initial_energy[k]) == length(ps.weight) &&
            all(isfinite, s.momentum[k]) &&
            all(e -> isfinite(e) && e >= 0, s.initial_energy[k]) || throw(
            ArgumentError(
                "tokamak checkpoint carried momentum or reference energy has an invalid layout",
            ),
        )
        q = _exact_rational(ps.q)
        for p in s.momentum[k]
            _tgc_guard_momentum(bounds, p, q)
        end
        append!(arrays, _sg_arrays(ps))
    end
    _tgc_validate_history(s.histories, populations, s.elapsed, s.step)
    append!(arrays, s.histories)
    report = _tgc_report(cfg, populations, s.momentum, s.initial_energy)
    isequal(report, s.report) ||
        throw(ArgumentError("tokamak checkpoint endpoint invariants differ from their receipt"))
    if iszero(s.step)
        iszero(s.elapsed) &&
            isequal(s.last_dt, zero(T)) &&
            s.opening === nothing &&
            isempty(s.events) &&
            all(rows -> all(h -> h.count == 0, rows), s.histories) ||
            throw(ArgumentError("tokamak initial checkpoint contains a completed orbit history"))
        _yee_check_independent_arrays(arrays)
        _tgc_validate_seed_values(cfg, populations, s.momentum, s.initial_energy)
        return nothing
    end

    opening = s.opening
    opening isa _TGCOpening{T} &&
        length(opening.coordinates) == n &&
        s.last_dt > 0 &&
        0 <= opening.elapsed < s.elapsed &&
        _tgc_time_on_grid(opening.elapsed, _tgc_time_denominator(T)) &&
        opening.elapsed + _exact_rational(s.last_dt) == s.elapsed &&
        (s.step == 1 ? iszero(opening.elapsed) : opening.elapsed > 0) ||
        throw(ArgumentError("tokamak checkpoint opening interval differs from the accepted clock"))
    # The first opening after initialization is exactly one stored timestep.
    # Later sums can lie between floats, but every displayed clock advanced.
    prior = _tah_round(T, opening.elapsed, "tokamak checkpoint opening clock")
    prior < s.time &&
        s.step - 1 <= _fixed_clock_bits(prior) &&
        (s.step != 2 || _exact_rational(prior) == opening.elapsed) ||
        throw(ArgumentError("tokamak checkpoint opening interval differs from the accepted clock"))
    append!(
        arrays,
        (
            opening.coordinates,
            opening.histories,
            opening.histories...,
            (a for coords in opening.coordinates for a in coords)...,
        ),
    )
    _yee_check_independent_arrays(arrays)
    source = _tgc_opening_particles(cfg, populations, s.momentum, opening)
    _tgc_validate_history(opening.histories, source, opening.elapsed, s.step - 1)
    _tgc_report(cfg, source, s.momentum, s.initial_energy)
    if s.step == 1
        all(rows -> all(h -> h.count == 0, rows), opening.histories) ||
            throw(ArgumentError("tokamak first accepted orbit begins with prior bounce events"))
        _tgc_validate_seed_values(cfg, source, s.momentum, s.initial_energy)
    end
    replay, histories, events, replay_report = _tgc_advance(
        cfg,
        source,
        s.momentum,
        s.initial_energy,
        opening.histories,
        opening.elapsed,
        _exact_rational(s.last_dt),
    )
    all(
            k ->
                isequal(replay[k].X, populations[k].X) &&
                    isequal(replay[k].vpar, populations[k].vpar),
            eachindex(populations),
        ) &&
        isequal(histories, s.histories) &&
        isequal(events, s.events) &&
        isequal(replay_report, s.report) || throw(
        ArgumentError(
            "tokamak checkpoint orbit endpoints, bounce brackets or invariant work differ from replay",
        ),
    )
    return nothing
end

function _validate_checkpoint_state(s, st::ToroidalGuidingCentre)
    return _tgc_operation(st) do
        _tgc_checkpoint_replay(s, st)
    end
end

function _tgc_restore!(st, s)
    return _tgc_operation(st) do
        _tgc_checkpoint_replay(s, st)
        saved = deepcopy(s)
        histories = saved.histories::Vector{Vector{_TGCBounces}}
        events = saved.events::Vector{_TGCEvent}
        accepted = _TGCAccepted(
            saved.populations,
            saved.momentum,
            saved.initial_energy,
            histories,
            events,
            saved.report,
            saved.opening,
            saved.elapsed,
            saved.time,
            saved.last_dt,
            saved.step,
        )
        st.populations, st.momentum, st.initial_energy =
            saved.populations, saved.momentum, saved.initial_energy
        st.histories, st.events = histories, events
        st.report, st.opening = saved.report, saved.opening
        st.elapsed, st.time, st.last_dt, st.step =
            saved.elapsed, saved.time, saved.last_dt, saved.step
        st._accepted = accepted
        st
    end
end

function save_checkpoint(path::AbstractString, st::ToroidalGuidingCentre)
    return _tgc_operation(st) do
        _tgc_require_accepted(st)
        state = _tgc_checkpoint_snapshot(st)
        _tgc_checkpoint_replay(state, st)
        _atomic_serialize(path, state)
    end
end

load_checkpoint!(st::ToroidalGuidingCentre, path::AbstractString) =
    _tgc_restore!(st, deserialize(path))

function archive_run(
    path::AbstractString,
    st::ToroidalGuidingCentre;
    rng_seed::Integer = 0,
    normalization::AbstractString = "nonrelativistic guiding-centre; coherent electromagnetic units",
    filter_desc::AbstractString = "",
    boundary_desc::AbstractString = "axisymmetric circular equilibrium; reject circular wall",
    diagnostic_desc::AbstractString = "",
    rank_layout::AbstractString = "",
)
    return _tgc_operation(st) do
        _tgc_require_accepted(st)
        state = _tgc_checkpoint_snapshot(st)
        _tgc_checkpoint_replay(state, st)
        meta = capture_metadata(;
            rng_seed,
            normalization,
            filter_desc,
            boundary_desc,
            diagnostic_desc,
            rank_layout,
        )
        save_run(path, state, meta)
    end
end

load_archive!(st::ToroidalGuidingCentre, path::AbstractString) =
    _tgc_restore!(st, load_run(path).state)
