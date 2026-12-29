# Classical sources create a pair at the represented closing time, after
# both kicks. Positions share a draw between species, with one Philox
# domain per axis. The original marker prefix never participates in the
# analytical cancellation of coincident pairs.
function _cex_growth_config(cfg, rows, shape, supply, photo)
    supply === nothing && photo === nothing && return cfg
    T = typeof(cfg.dt)
    counts = map(ps -> length(ps.weight), rows)
    policy =
        photo === nothing ? _ces_pair_configuration(supply, rows, counts) :
        _ces_photo_configuration(photo, rows, counts)
    _cex_bin_layout(rows, cfg, shape, policy.capacity)
    # The shared policy validates Float64 inputs. Narrow directly from the
    # supplied values so that a Float64 midpoint cannot hide a subnormal
    # Float32 weight or change the prescribed velocity by an ulp.
    inputs = photo === nothing ? supply : photo
    weight = _cex_scalar(T, inputs.weight, "source marker weight")
    policy = merge(policy, (; weight, positions = :philox_pair_per_axis_v1))
    if photo === nothing
        drift = get(supply, :velocity, policy.velocity)
        velocity = map(x -> _cex_scalar(T, x, "source drift"), drift)
        return merge(cfg, (; pair_supply = merge(policy, (; velocity))))
    end
    # The D1 binary64 policy already rounds toward the energy budget.
    # A second downward rounding preserves that inequality in Float32.
    speeds = map(policy.speeds) do u
        v = _cex_scalar(T, u, "photoionization recoil")
        v > u && (v = prevfloat(v))
        _ch_supported(v) && (iszero(u) || v > 0) ||
            throw(ArgumentError("Cartesian photoionization recoil cannot stay normal"))
        Float64(v)
    end
    return merge(
        cfg,
        (;
            photoionization = merge(
                policy,
                (; speeds, deposition = :omit_exactly_coincident_source_pairs),
            )
        ),
    )
end

function _cex_growth_storage!(arrays, st)
    cfg = _ces_growth_config(st.configuration)
    photo = _ces_photo_config(st.configuration)
    ready = cfg !== nothing && st.initialized
    ready == (st.pair_supply !== nothing) == (st.pair_prefix !== nothing) &&
        (st.initialized && photo !== nothing) == (st.photo_stock !== nothing) ||
        throw(ArgumentError("Cartesian source binding differs from its configuration"))
    ready || return nothing
    for (n, leaves) in zip(st.pair_supply.initial_counts, st.pair_prefix)
        for a in leaves
            _ch_vector_binding(a, n, st.context, st.device)
            push!(arrays, a)
        end
    end
    if st.photo_stock !== nothing
        stock = st.photo_stock
        _ch_vector_binding(stock.lifetimes, photo.capacity, st.context, st.device)
        _ch_vector_binding(stock.counts, 2, st.context, st.device)
        push!(arrays, stock.lifetimes, stock.counts)
    end
    return nothing
end

function _cex_partner(positions, source, s)
    (source === nothing || iszero(source.born)) && return nothing
    return (positions[3-s], source.initial_counts[s], source.initial_counts[3-s])
end
@inline _cex_coincident(x, p, ::Nothing) = false
@inline function _cex_coincident(x, p, partner)
    other, before, offset = partner
    p > before || return false
    @inbounds for d in eachindex(x)
        x[d][p] == other[d][offset+(p-before)] || return false
    end
    return true
end

# Checking the optical depth at its own ordinal, plus strict order and
# length, establishes the whole permutation without a second sorted copy.
function _cex_lifetimes!(status, lifetimes, key, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            record = lifetimes[p]
            depth, id = record
            1 <= id <= count &&
                isequal(depth, _ces_photo_optical_depth(id, key)) &&
                (p == 1 || _ces_photo_order(lifetimes[p-1], record)) || _ch_flag!(status, 4, p, 2)
        end
    end
    return nothing
end

@inline function _cex_birth_position(slot, key, L::NTuple{D,T}, dx, n) where {D,T}
    coordinates = ntuple(Val(D)) do d
        x, ok = _ces_pair_position(slot, key, Float64(L[d]), UInt32(d))
        y = T(x)
        y == L[d] && (y = zero(T))
        s = CUDA.div_rn(y, dx[d])
        good =
            ok &&
            _ch_supported(y) &&
            (iszero(x) || !iszero(T(x))) &&
            0 <= y < L[d] &&
            isfinite(s) &&
            0 <= floor(s) <= n[d]
        return y, good
    end
    return map(first, coordinates), all(last, coordinates)
end

@inline function _cex_birth_row!(row, i, x, v, w, id, tag, ::Val{write}) where {write}
    pos, vel, weights, ids, tags, offsets, bath = row
    T = eltype(weights)
    @inbounds begin
        for d in eachindex(x)
            if write
                pos[d][i] = x[d]
                offsets === nothing || (offsets[d][i] = 0.0)
            else
                isequal(pos[d][i], x[d]) && (offsets === nothing || isequal(offsets[d][i], 0.0)) ||
                    return false
            end
        end
        for d = 1:3
            if write
                vel[d][i] = T(v[d])
            else
                isequal(vel[d][i], T(v[d])) || return false
            end
        end
        if bath !== nothing
            # Validate the endpoint before a subsequent drift can retire
            # this birth. Reuse the signed, rounded source velocity above.
            values = ntuple(d -> vel[d][i], 3)
            if bath.coefficient !== nothing
                values, failed =
                    _cex_bath_values(values, bath.coefficient, bath.key, bath.channel, i, bath.step)
                iszero(failed) || return false
            end
            for d = 1:3
                isequal(values[d], bath.closing[d][i]) || return false
            end
        end
        if write
            weights[i], ids[i], tags[i] = w, id, tag
        else
            isequal(weights[i], w) && ids[i] == id && tags[i] == tag || return false
        end
    end
    return true
end

function _cex_births!(
    status,
    rows,
    before,
    origin,
    prior,
    schedule,
    key,
    weight,
    tag,
    velocity,
    L,
    dx,
    n,
    mode,
    count,
)
    p = _ch_index()
    if p <= count
        if schedule === nothing
            slot = UInt64(prior + p)
            id = _ces_pair_id(origin, slot, 1)
            draw = id
            va, vb, ok = velocity, velocity, true
        else
            @inbounds slot = schedule[prior+p][2]
            id = _ces_pair_id(origin, slot, 1)
            draw = slot
            va, vb, ok = _ces_photo_recoil(slot, key, velocity)
        end
        x, valid = _cex_birth_position(draw, key, L, dx, n)
        ok &&
            valid &&
            _cex_birth_row!(rows[1], before[1] + p, x, va, weight, id, tag, mode) &&
            _cex_birth_row!(rows[2], before[2] + p, x, vb, weight, id + one(UInt64), tag, mode) ||
            _ch_flag!(status, 4, p, 3)
    end
    return nothing
end

function _cex_births(st, rows, motion, phase, stock, mode::Val{write}, step) where {write}
    iszero(phase.last_born) && return nothing
    cfg = _ces_growth_config(st.configuration)
    prior = phase.born - phase.last_born
    before = map(k -> k + prior, phase.initial_counts)
    leaves = ntuple(2) do s
        ps, w = rows[s], motion[s]
        offsets = w.offsets === nothing ? nothing : w.offsets.accepted
        settings = _ces_bath(st.configuration)
        check = if !write && _cex_bath_active(settings, s)
            immediate = _cex_birth_first(st.configuration)
            # Growth fixes epoch zero. On restore the destination clock
            # may be unrelated to the incoming time and particle counts.
            (;
                closing = ps.v,
                # A delayed first bath leaves both copies at the issued velocity.
                coefficient = immediate ? settings.coefficients[s] : nothing,
                key = _CH._counter_cell_key(settings.seed, _CES_BATH_FAMILY, zero(UInt64)),
                channel = (UInt32(s) << 16) | UInt32(s),
                step = _CH._counter_cell_word("CUDA electrostatic bath step", step, 1),
            )
        end
        velocity = check === nothing ? ps.v : w.bath.before
        (ps.x, velocity, ps.weight, ps.id, ps.tag, offsets, check)
    end
    _ch_launch!(
        st,
        "Cartesian source endpoint",
        _cex_births!,
        phase.last_born,
        leaves,
        before,
        phase.initial_max_id,
        prior,
        stock === nothing ? nothing : stock.lifetimes,
        _ces_photo_key(cfg),
        cfg.weight,
        cfg.tag,
        stock === nothing ? cfg.velocity : cfg.speeds,
        st.g.L,
        st.g.dx,
        st.g.n,
        mode,
    )
    return nothing
end

function _cex_check_growth(st, rows, motion, phase, prefix, stock, time, step)
    cfg = _ces_growth_config(st.configuration)
    counts = map(ps -> length(ps.weight), rows)
    if stock === nothing
        _ces_pair_phase(cfg, phase, time, step, st.dt, counts)
    else
        _ces_photo_phase(cfg, phase, time, step, st.dt, counts)
    end
    label = "Cartesian source inventory"
    fill!(st.status, Int64(0))
    if stock !== nothing
        _ch_enqueue!(st, label, _cex_lifetimes!, cfg.capacity, stock.lifetimes, _ces_photo_key(cfg))
        _ch_enqueue!(
            st,
            label,
            _ces_photo_counts!,
            1,
            stock.counts,
            stock.lifetimes,
            cfg.hazard,
            phase.last_opening,
            Float64(time),
        )
    end
    for (s, ps) in enumerate(rows)
        _ch_enqueue!(
            st,
            label,
            _ces_pair_metadata!,
            counts[s],
            ps.weight,
            ps.id,
            ps.tag,
            prefix[s],
            phase.initial_max_id,
            cfg.weight,
            cfg.tag,
            s,
            phase.initial_counts[s],
            stock === nothing ? nothing : stock.lifetimes,
        )
    end
    _ch_status!(st.status, st.stream, label)
    if stock !== nothing
        previous, current = Tuple(Array(stock.counts))
        previous == phase.born - phase.last_born && current == phase.born ||
            throw(ArgumentError("Cartesian photoionization phase disagrees with optical clock"))
    end
    _cex_births(st, rows, motion, phase, stock, Val(false), step)
    return nothing
end

# Write the old particles directly into the prefix of the larger trial.
# Until the closing kick succeeds, only the original counts participate
# in field assembly. The tail is initialized by the source, never by a
# particle push. All accepted buffers remain untouched on failure.
function _cex_growing_step!(st::_CartesianES{T,P}, phase, time, step) where {T,P}
    D = length(st.g.n)
    added = phase.last_born
    cfg = st.configuration
    _cex_bin_layout(st.species, cfg, st.shape, added)
    rows = Vector{P}(undef, 2)
    motion = similar(st.motion)
    work = ntuple(2) do s
        ps = st.species[s]
        n = length(ps.weight)
        allocate(leaf) = similar(leaf, n + added)
        extend = function (leaf)
            out = allocate(leaf)
            n > 0 && copyto!(out, 1, leaf, 1, n)
            return out
        end
        x, v = map(allocate, ps.x), map(allocate, ps.v)
        rows[s] = _CH.ParticleSet{D,T}(
            x,
            v,
            extend(ps.weight),
            extend(ps.id),
            extend(ps.tag),
            ps.q,
            ps.m,
        )
        motion[s] = _cex_motion(Val(D), T, n + added, cfg, s)
        offsets = if T === Float32
            (; accepted = st.motion[s].offsets.accepted, proposed = motion[s].offsets.accepted)
        end
        (; x, v, offsets)
    end
    _cex_field_step!(st, work)
    _cex_births(st, rows, motion, phase, st.photo_stock, Val(true), step)
    bath = if st.bath !== nothing
        counter = _CH._counter_cell_word("CUDA electrostatic bath step", step, 1)
        total = _cex_bath_transfer!(st, rows, motion, st.bath.epoch, counter; newborn = added)
        receipt = _ces_bath_update(st, total, counter)
        for (s, ps) in enumerate(rows)
            _cex_bath_active(_ces_bath(cfg), s) || continue
            w = motion[s]
            # Keep the unmodified birth velocities as a source witness
            # in both orders. The closing tail depends on the order.
            velocities = ps.v
            ps.v = w.bath.spare
            buffers = merge(w.bath, (; before = velocities, spare = w.bath.before))
            motion[s] = merge(w, (; bath = buffers))
        end
        receipt
    end
    return _cex_prepare(
        st,
        rows,
        motion,
        time,
        step,
        bath,
        nothing,
        phase,
        st.pair_prefix,
        st.photo_stock,
    )
end
