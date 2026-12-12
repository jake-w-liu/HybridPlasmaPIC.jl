const _MES_CROSS_SHUFFLE = 0x4d45534553585331
const _MES_CROSS_ANGLE = 0x4d45534553584131
const _MES_CROSS_REUSE_SHUFFLE = 0x4d45534152555348
const _MES_CROSS_REUSE_ANGLE = 0x4d4553415255414e
const _MES_CROSS_REUSE_WEIGHT = 0x4d52555700000000

include("../device_es_cross_reuse.jl")

_mes_coulomb_cross_configuration(::Nothing, dt, species) = nothing

function _mes_coulomb_cross_configuration(settings, dt, species)
    pairing = _des_cross_pairing(settings, "Metal electrostatic")
    pair = settings.species
    pair isa Tuple &&
        length(pair) == 2 &&
        all(x -> x isa Integer && !(x isa Bool), pair) &&
        1 <= pair[1] < pair[2] <= length(species) || throw(
        ArgumentError("Metal electrostatic cross Coulomb needs two ascending species indices"),
    )
    indices = map(Int, pair)
    a, b = map(i -> species[i], indices)
    !(_mes_zero(a.q) || _mes_zero(b.q)) ||
        throw(ArgumentError("Metal electrostatic cross Coulomb needs two nonzero charges"))
    coefficient = _mes_coulomb_coefficient(settings.gcoeff)
    coefficient > 0.0f0 ||
        throw(ArgumentError("Metal electrostatic cross Coulomb gcoeff must be positive"))
    ma, mb = map(_MES._exact_rational, (a.m, b.m))
    total = ma + mb
    fractions = map(m -> _MES._from_exact(Float32, m / total), (ma, mb))
    all(f -> _mes_supported(f) && 0.0f0 < f <= 1.0f0, fractions) || throw(
        ArgumentError("Metal electrostatic cross Coulomb mass fractions must stay positive normal"),
    )
    if pairing === :reuse
        return (
            policy = :cyclic_shuffled_occupancy_reuse_float32_v1,
            species = indices,
            coefficient = coefficient,
            gcdt = _des_cross_scaled_interval(coefficient, dt),
            fractions = fractions,
            pairing = :reuse,
        )
    end
    return (
        policy = :disjoint_shuffled_minimum_cell_pairs_float32_v1,
        species = indices,
        coefficient = coefficient,
        gcdt = _mes_coulomb_amount(coefficient, dt),
        fractions = fractions,
    )
end

_mes_zero_cross_coulomb(epoch::UInt64) =
    (pair_events = 0, total_pair_events = 0, transfer = ntuple(_ -> _mes_zero_bath(epoch), 2))

function _mes_validate_cross_coulomb(phase, epoch, step)
    all(k -> k.epoch == epoch && _mes_coulomb_transfer_valid(k), phase.transfer) &&
        0 <= phase.pair_events <= phase.total_pair_events ||
        throw(ArgumentError("Metal electrostatic cross Coulomb ledger differs"))
    if iszero(phase.pair_events)
        all(
            k -> isequal(k.last_work, 0.0) && isequal(k.last_momentum, (0.0, 0.0, 0.0)),
            phase.transfer,
        ) || throw(ArgumentError("Metal electrostatic cross Coulomb transfer needs pair events"))
    end
    if iszero(phase.total_pair_events)
        isequal(phase, _mes_zero_cross_coulomb(epoch)) ||
            throw(ArgumentError("Metal electrostatic cross Coulomb empty history must be zero"))
    end
    if iszero(step)
        isequal(phase, _mes_zero_cross_coulomb(epoch)) ||
            throw(ArgumentError("Metal electrostatic cross Coulomb initial phase must be zero"))
    elseif step == 1
        phase.pair_events == phase.total_pair_events && all(
            k -> isequal(k.previous_work, 0.0) && isequal(k.previous_momentum, (0.0, 0.0, 0.0)),
            phase.transfer,
        ) || throw(
            ArgumentError("Metal electrostatic cross Coulomb first opening ledger must be zero"),
        )
    end
    return nothing
end

function _mes_coulomb_shared_weight!(flag, count, left, right)
    if _mes_index() == 1 && !_mes_failed(flag)
        @inbounds shared = left[1] == right[1]
        shared || _mes_mark!(flag)
    end
    return nothing
end

function _mes_coulomb_admit_cross_weights!(st, species, cross)
    a, b = map(i -> species[i].weight, cross.species)
    if !(isempty(a) || isempty(b))
        _mes_launch!(st, _mes_coulomb_shared_weight!, 1, a, b)
    end
    return nothing
end

_mes_cross_present(::Nothing, species) = false
_mes_cross_present(cross, species) = all(i -> !isempty(species[i].weight), cross.species)

function _mes_cross_coulomb_shuffle!(flag, cells, keys, offsets, key, channel, step)
    cell = _mes_index()
    if cell <= cells && !_mes_failed(flag)
        @inbounds first, stop = Int(offsets[cell]), Int(offsets[cell+1])
        if stop - first > 1
            _mes_coulomb_shuffle_rows!(keys, first, stop, key, channel, UInt32(cell), step) ||
                _mes_mark!(flag)
        end
    end
    return nothing
end

@inline function _mes_cross_coulomb_span(keys, offsets, cell)
    @inbounds if length(keys) == 1
        return 1, (_mes_coulomb_cell(keys[1]) == cell ? 2 : 1)
    else
        return Int(offsets[cell]), Int(offsets[cell+1])
    end
end

@inline function _mes_cross_coulomb_kick(factor, power, change)
    _mes_zero(change) && return change, true
    fraction, exponent = _mes_bath_fraction(abs(change))
    magnitude, valid = _mes_bath_scale(factor * fraction, power + exponent)
    return copysign(magnitude, change), valid
end

@inline function _mes_cross_coulomb_velocity(v, factor, power, change, accepted)
    accepted || return v, true
    kick, valid = _mes_cross_coulomb_kick(factor, power, change)
    _mes_zero(kick) && return v, valid
    next, added = _mes_add(v, kick)
    return next, valid && added
end

@inline function _mes_cross_coulomb_velocities(a, b, fractions, speed, change, use_a, use_b)
    fa, ea = _mes_bath_fraction(fractions[1])
    fb, eb = _mes_bath_fraction(fractions[2])
    fs, es = _mes_bath_fraction(speed)
    factor_a, factor_b = fs * fb, fs * fa
    # Materialize each increment only after applying its partner's mass fraction.
    rows = ntuple(Val(3)) do d
        na, oka = _mes_cross_coulomb_velocity(a[d], factor_a, es + eb, change[d], use_a)
        nb, okb = _mes_cross_coulomb_velocity(b[d], factor_b, es + ea, -change[d], use_b)
        return na, nb, oka && okb
    end
    return map(first, rows), map(row -> row[2], rows), all(last, rows)
end

function _mes_cross_coulomb_scatter!(
    flag,
    count,
    left,
    right,
    scan_left,
    counts,
    index,
    fractions,
    amount,
    floor_speed,
    key,
    weight_key,
    channel,
    step,
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        va, ka, oa, ta, wa, ma = left
        vb, kb, ob, tb, wb, mb = right
        @inbounds begin
            cell = _mes_coulomb_cell(scan_left ? ka[p] : kb[p])
            first_a, stop_a = _mes_cross_coulomb_span(ka, oa, cell)
            first_b, stop_b = _mes_cross_coulomb_span(kb, ob, cell)
            pairs = min(stop_a - first_a, stop_b - first_b)
            slot = p - (scan_left ? first_a : first_b)
            slot < pairs || return nothing
            iszero(slot) && Metal.atomic_fetch_add_explicit(pointer(counts, index), UInt32(pairs))
            i, j = _mes_coulomb_row(ka[first_a+slot]), _mes_coulomb_row(kb[first_b+slot])
            a = ntuple(d -> va[d][i], Val(3))
            b = ntuple(d -> vb[d][j], Val(3))
            device_cell, event = UInt32(cell), slot + 1
            speed, change, valid = _mes_coulomb_rotation(
                a,
                b,
                amount,
                floor_speed,
                false,
                key,
                channel,
                device_cell,
                step,
                event,
            )
            if !valid
                _mes_mark!(flag)
                return nothing
            end
            _mes_zero(speed) && return nothing
            use_a, use_b, valid =
                _mes_coulomb_accepts(weight_key, wa, wb, i, j, device_cell, step, event)
            if !valid
                _mes_mark!(flag)
                return nothing
            end
            na, nb, valid =
                _mes_cross_coulomb_velocities(a, b, fractions, speed, change, use_a, use_b)
            if !valid
                _mes_mark!(flag)
                return nothing
            end
            da, oka = _mes_coulomb_particle_transfer(a, na, wa[i], ma)
            db, okb = _mes_coulomb_particle_transfer(b, nb, wb[j], mb)
            if !(oka && okb)
                _mes_mark!(flag)
                return nothing
            end
            for d = 1:3
                va[d][i], vb[d][j] = na[d], nb[d]
            end
            for d = 1:4
                ta[d][i], tb[d][j] = da[d], db[d]
            end
        end
    end
    return nothing
end

@inline function _mes_cross_reuse_base(amount, larger, repeats)
    count, ec = _mes_bath_fraction(Float32(larger))
    reuse, er = _mes_bath_fraction(Float32(repeats))
    return (amount[1] * count) / reuse, amount[2] + ec - er
end

@inline function _mes_cross_reuse_amount(base, weight)
    macro_weight, ew = _mes_bath_fraction(weight)
    return base[1] * macro_weight, base[2] + ew
end

@inline function _mes_cross_reuse_event(
    a,
    b,
    wa,
    wb,
    fractions,
    amount,
    floor_speed,
    key,
    weight_key,
    channel,
    cell,
    step,
    event,
)
    speed, change, valid =
        _mes_coulomb_rotation(a, b, amount, floor_speed, false, key, channel, cell, step, event)
    valid || return a, b, false
    _mes_zero(speed) && return a, b, true
    use_a, use_b, admitted =
        _MES._counter_weight_accepts(wa, wb, weight_key, cell, step, UInt32(event))
    admitted || return a, b, false
    return _mes_cross_coulomb_velocities(a, b, fractions, speed, change, use_a, use_b)
end

@inline function _mes_cross_reuse_publish!(v, transfer, row, before, after, mass, weight)
    delta, valid = _mes_coulomb_particle_transfer(before, after, weight, mass)
    valid || return false
    @inbounds begin
        for d = 1:3
            v[d][row] = after[d]
        end
        for d = 1:4
            transfer[d][row] = delta[d]
        end
    end
    return true
end

function _mes_cross_reuse_scatter!(
    flag,
    count,
    left,
    right,
    scan_left,
    counts,
    index,
    fractions,
    amount,
    floor_speed,
    key,
    weight_key,
    channel,
    step,
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            scan = scan_left ? left : right
            cell = _mes_coulomb_cell(scan[2][p])
            first_a, stop_a = _mes_cross_coulomb_span(left[2], left[3], cell)
            first_b, stop_b = _mes_cross_coulomb_span(right[2], right[3], cell)
            na, nb = stop_a - first_a, stop_b - first_b
            small_left = na <= nb
            smaller, larger = minmax(na, nb)
            # The scan side only supplies candidate slots. Each admitted
            # slot owns the locally smaller row and its larger-row residues.
            slot = p - (scan_left ? first_a : first_b)
            slot < smaller || return nothing
            iszero(slot) && Metal.atomic_fetch_add_explicit(pointer(counts, index), UInt32(larger))
            vs, ks, _, ts, ws, ms = small_left ? left : right
            vl, kl, _, tl, wl, ml = small_left ? right : left
            first_s, first_l = small_left ? (first_a, first_b) : (first_b, first_a)
            small = _mes_coulomb_row(ks[first_s+slot])
            small_weight = ws[small]
            opening = ntuple(d -> vs[d][small], Val(3))
            held = opening
            repeats = _des_cross_repeats(slot, smaller, larger)
            base = _mes_cross_reuse_base(amount, larger, repeats)
            device_cell = UInt32(cell)
            for ordinal = slot:smaller:(larger-1)
                row = _mes_coulomb_row(kl[first_l+ordinal])
                old = ntuple(d -> vl[d][row], Val(3))
                large_weight = wl[row]
                a, b = small_left ? (held, old) : (old, held)
                wa, wb = small_left ? (small_weight, large_weight) : (large_weight, small_weight)
                rate = _mes_cross_reuse_amount(base, max(wa, wb))
                next_a, next_b, valid = _mes_cross_reuse_event(
                    a,
                    b,
                    wa,
                    wb,
                    fractions,
                    rate,
                    floor_speed,
                    key,
                    weight_key,
                    channel,
                    device_cell,
                    step,
                    ordinal + 1,
                )
                if !valid
                    _mes_mark!(flag)
                    return nothing
                end
                held, next = small_left ? (next_a, next_b) : (next_b, next_a)
                if !_mes_cross_reuse_publish!(vl, tl, row, old, next, ml, large_weight)
                    _mes_mark!(flag)
                    return nothing
                end
            end
            _mes_cross_reuse_publish!(vs, ts, small, opening, held, ms, small_weight) ||
                _mes_mark!(flag)
        end
    end
    return nothing
end

function _mes_cross_coulomb_bound(pop, ps, self_active)
    n = length(ps.weight)
    keys = (n == 1 || self_active) ? pop.keys : pop.sorted
    return pop.candidate, keys, pop.offsets, pop.transfer, ps.weight, ps.m
end

function _mes_cross_coulomb_kernels!(st, source, species, cfg, cross, counter_step, epoch)
    a, b = cross.species
    left, right = map(cross.species) do i
        _mes_cross_coulomb_bound(source.populations[i], species[i], _mes_coulomb_self_active(cfg, i))
    end
    na, nb = length(left[2]), length(right[2])
    cells = only(st.configuration.n)
    reuse = _des_cross_reuse(cross)
    shuffle = _MES._counter_cell_key(
        cfg.seed,
        reuse ? _MES_CROSS_REUSE_SHUFFLE : _MES_CROSS_SHUFFLE,
        epoch,
    )
    scatter =
        _MES._counter_cell_key(cfg.seed, reuse ? _MES_CROSS_REUSE_ANGLE : _MES_CROSS_ANGLE, epoch)
    channel = (UInt32(a) << 16) | UInt32(b)
    reverse_channel = (UInt32(b) << 16) | UInt32(a)
    for (list, stream) in zip((left, right), (channel, reverse_channel))
        _, keys, offsets, transfer, _, _ = list
        if length(keys) > 1
            _mes_launch!(
                st,
                _mes_cross_coulomb_shuffle!,
                cells,
                keys,
                offsets,
                shuffle,
                stream,
                counter_step,
            )
        end
        foreach(a -> fill!(a, 0.0f0), transfer)
    end
    n = length(species)
    weight_key = if reuse && _mes_coulomb_stochastic(cfg)
        _MES._counter_weight_key(cfg.seed, _MES_CROSS_REUSE_WEIGHT, epoch, channel)
    else
        _mes_coulomb_weight_key(cfg, epoch, channel)
    end
    kernel = reuse ? _mes_cross_reuse_scatter! : _mes_cross_coulomb_scatter!
    _mes_launch!(
        st,
        kernel,
        min(na, nb),
        left,
        right,
        na <= nb,
        source.counts,
        2n + 1,
        cross.fractions,
        cross.gcdt,
        cfg.u_floor,
        scatter,
        weight_key,
        channel,
        counter_step,
    )
    _mes_coulomb_reduce!(st, na, source.receipt, 4n, left[4])
    _mes_coulomb_reduce!(st, nb, source.receipt, 4n + 4, right[4])
    return nothing
end

function _mes_cross_coulomb_receipt(cross, species, receipt, counts)
    a, b = cross.species
    cap = _des_cross_cap(cross, length(species[a].weight), length(species[b].weight))
    pairs = Int(last(counts))
    0 <= pairs <= cap ||
        throw(ArgumentError("Metal electrostatic cross Coulomb count exceeds its pairing bound"))
    transfer = ntuple(Val(2)) do i
        start = 4 * (length(species) + i - 1)
        work = Float64(receipt[start+1])
        momentum = ntuple(d -> Float64(receipt[start+d+1]), Val(3))
        return work, momentum
    end
    return (; pairs, transfer)
end

function _mes_advance_cross_coulomb(old, changes)
    transfer = map(old.transfer, changes.transfer) do phase, latest
        _mes_bath_phase(phase.epoch, phase.total_work, phase.total_momentum, latest...)
    end
    return (
        pair_events = changes.pairs,
        total_pair_events = Base.checked_add(old.total_pair_events, changes.pairs),
        transfer = transfer,
    )
end
