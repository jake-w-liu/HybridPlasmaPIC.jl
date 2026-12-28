# Independent cross-list shuffle (CUDAESXS) and cross-pair angle (CUDAESXA).
const _CES_CROSS_SHUFFLE = 0x4355444145535853
const _CES_CROSS_SCATTER = 0x4355444145535841
const _CES_CROSS_REUSE_SHUFFLE = 0x4355444152555348
const _CES_CROSS_REUSE_SCATTER = 0x435544415255414e
const _CES_CROSS_REUSE_WEIGHT = 0x4352555700000000

include("../device_es_cross_reuse.jl")

_ces_coulomb_cross_configuration(::Nothing, dt, species) = nothing

function _ces_coulomb_mass_fractions(a, b)
    ma, mb = map(_CH._exact_rational, (a.m, b.m))
    mass = ma + mb
    fractions = map(m -> _CH._from_exact(Float64, m / mass), (ma, mb))
    for fraction in fractions
        _ch_positive("cross Coulomb mass fraction", fraction)
    end
    return fractions
end

function _ces_coulomb_cross_configuration(settings, dt, species)
    pairing = _des_cross_pairing(settings, "CUDA electrostatic")
    pair = settings.species
    pair isa Tuple &&
        length(pair) == 2 &&
        all(x -> x isa Integer && !(x isa Bool), pair) &&
        1 <= pair[1] < pair[2] <= length(species) ||
        throw(ArgumentError("CUDA electrostatic cross Coulomb needs two ascending species indices"))
    indices = map(Int, pair)
    a, b = map(s -> species[s], indices)
    !(_ch_zero(a.q) || _ch_zero(b.q)) ||
        throw(ArgumentError("CUDA electrostatic cross Coulomb needs two nonzero charges"))
    coefficient = _ces_coulomb_coefficient(settings.gcoeff)
    coefficient > 0.0 ||
        throw(ArgumentError("CUDA electrostatic cross Coulomb gcoeff must be positive"))
    fractions = _ces_coulomb_mass_fractions(a, b)
    if pairing === :reuse
        return (
            policy = :cyclic_shuffled_occupancy_reuse_v1,
            species = indices,
            coefficient = coefficient,
            gcdt = _des_cross_scaled_interval(coefficient, dt),
            fractions = fractions,
            pairing = :reuse,
        )
    end
    return (
        policy = :disjoint_shuffled_minimum_cell_pairs_v1,
        species = indices,
        coefficient = coefficient,
        gcdt = _ces_coulomb_amount(coefficient, dt),
        fractions = fractions,
    )
end

_ces_zero_cross_coulomb(epoch::UInt64) =
    (pair_events = 0, total_pair_events = 0, transfer = ntuple(_ -> _ces_zero_bath(epoch), 2))

function _ces_validate_cross_coulomb(cross, epoch, step)
    all(k -> k.epoch == epoch && _des_coulomb_transfer_valid(k, cross), cross.transfer) &&
        0 <= cross.pair_events <= cross.total_pair_events ||
        throw(ArgumentError("CUDA electrostatic cross Coulomb ledger differs"))
    if iszero(cross.total_pair_events)
        all(k -> isequal(k, _ces_zero_bath(epoch)), cross.transfer) ||
            throw(ArgumentError("CUDA electrostatic cross Coulomb empty history must be zero"))
    end
    if iszero(step)
        isequal(cross, _ces_zero_cross_coulomb(epoch)) ||
            throw(ArgumentError("CUDA electrostatic cross Coulomb initial phase must be zero"))
    elseif step == 1
        cross.pair_events == cross.total_pair_events && all(
            k -> isequal(k.previous_work, 0.0) && isequal(k.previous_momentum, (0.0, 0.0, 0.0)),
            cross.transfer,
        ) || throw(
            ArgumentError("CUDA electrostatic cross Coulomb first opening ledger must be zero"),
        )
    end
    return nothing
end

function _ces_coulomb_check_cross_weight!(status, left, right, count)
    if _ch_index() == 1
        @inbounds shared = left[1] == right[1]
        shared || _ch_flag!(status, 6, 1, 0)
    end
    return nothing
end

function _ces_coulomb_admit_cross_weights(st, species, cross)
    a, b = map(s -> species[s].weight, cross.species)
    if !(isempty(a) || isempty(b))
        _ch_launch!(st, "common cross Coulomb weight", _ces_coulomb_check_cross_weight!, 1, a, b)
    end
    return nothing
end

function _ces_cross_shuffle!(status, keys, offsets, key, channel, step, count)
    cell = _ch_index()
    if cell <= count
        @inbounds first, stop = offsets[cell], offsets[cell+1]
        if stop - first > 1
            _ces_coulomb_shuffle_rows!(keys, first, stop, key, channel, cell % UInt32, step) ||
                _ch_flag!(status, 6, cell, 2)
        end
    end
    return nothing
end

@inline function _ces_cross_kick(factor, power, change)
    _ch_zero(change) && return change, true
    _ch_supported(change) || return 0.0, false
    f, e = _ces_bath_fraction(abs(change))
    magnitude = ldexp(CUDA.mul_rn(factor, f), power + e)
    kick = change < 0.0 ? -magnitude : magnitude
    return kick, _ch_supported(magnitude) && magnitude > 0.0
end

@inline function _ces_cross_pair_velocities(a, b, fractions, speed, change, keep_a, keep_b)
    fa, ea = _ces_bath_fraction(fractions[1])
    fb, eb = _ces_bath_fraction(fractions[2])
    fs, es = _ces_bath_fraction(speed)
    # Scale each partner's mass fraction before materializing its increment.
    # An unsubdivided relative kick can overflow even when both kicks fit.
    factor_a = CUDA.mul_rn(fs, fb)
    factor_b = CUDA.mul_rn(fs, fa)
    rows = ntuple(Val(3)) do d
        ka, oka = keep_a ? _ces_cross_kick(factor_a, es + eb, change[d]) : (0.0, true)
        kb, okb = keep_b ? _ces_cross_kick(factor_b, es + ea, change[d]) : (0.0, true)
        na = _ch_zero(ka) ? a[d] : CUDA.add_rn(a[d], ka)
        nb = _ch_zero(kb) ? b[d] : CUDA.sub_rn(b[d], kb)
        (na, nb, oka && okb && _ch_supported(na) && _ch_supported(nb))
    end
    return map(first, rows), map(row -> row[2], rows), all(last, rows)
end

function _ces_cross_scatter!(
    status,
    left,
    right,
    scan_left,
    receipt,
    fractions,
    amount,
    floor_speed,
    key,
    weight_key,
    channel,
    step,
    rows,
)
    p = _ch_index()
    if p <= rows
        va, ka, oa, ta, wa, ma = left
        vb, kb, ob, tb, wb, mb = right
        @inbounds begin
            cell = _ces_coulomb_cell(scan_left ? ka[p] : kb[p])
            first_a, first_b = oa[cell], ob[cell]
            pairs = min(oa[cell+1] - first_a, ob[cell+1] - first_b)
            slot = p - (scan_left ? first_a : first_b)
            slot < pairs || return nothing
            iszero(slot) && CUDA.atomic_add!(pointer(receipt, 1), pairs)
            i, j = _ces_coulomb_row(ka[first_a+slot]), _ces_coulomb_row(kb[first_b+slot])
            a = ntuple(d -> Float64(va[d][i]), Val(3))
            b = ntuple(d -> Float64(vb[d][j]), Val(3))
            speed, change, valid = _ces_coulomb_rotation(
                a,
                b,
                amount,
                floor_speed,
                false,
                key,
                channel,
                cell % UInt32,
                step,
                slot + 1,
            )
            if !valid
                _ch_flag!(status, 6, p, 3)
                return nothing
            end
            _ch_zero(speed) && return nothing
            keep_a, keep_b, valid = _CH._counter_weight_accepts(
                wa[i],
                wb[j],
                weight_key,
                cell % UInt32,
                step,
                (slot + 1) % UInt32,
            )
            if !valid
                _ch_flag!(status, 6, p, 3)
                return nothing
            end
            na, nb, valid =
                _ces_cross_pair_velocities(a, b, fractions, speed, change, keep_a, keep_b)
            if !valid
                _ch_flag!(status, 6, p, 3)
                return nothing
            end
            final_a, valid_a = _ces_coulomb_endpoint(eltype(wa), na)
            final_b, valid_b = _ces_coulomb_endpoint(eltype(wb), nb)
            if !(valid_a && valid_b)
                _ch_flag!(status, 6, p, 3)
                return nothing
            end
            da = _ces_bath_particle_transfer(a, map(Float64, final_a), ma, Float64(wa[i]))
            db = _ces_bath_particle_transfer(b, map(Float64, final_b), mb, Float64(wb[j]))
            if !(all(isfinite, da) && all(isfinite, db))
                _ch_flag!(status, 6, p, 4)
                return nothing
            end
            for d = 1:3
                va[d][i], vb[d][j] = final_a[d], final_b[d]
            end
            ta[i], tb[j] = da, db
        end
    end
    return nothing
end

@inline function _ces_cross_reuse_base(amount, larger, repeats)
    count, ec = _ces_bath_fraction(Float64(larger))
    reuse, er = _ces_bath_fraction(Float64(repeats))
    return CUDA.div_rn(CUDA.mul_rn(amount[1], count), reuse), amount[2] + ec - er
end

@inline function _ces_cross_reuse_amount(base, weight)
    macro_weight, ew = _ces_bath_fraction(weight)
    return CUDA.mul_rn(base[1], macro_weight), base[2] + ew
end

@inline function _ces_cross_reuse_event(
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
        _ces_coulomb_rotation(a, b, amount, floor_speed, false, key, channel, cell, step, event)
    valid || return a, b, false
    _ch_zero(speed) && return a, b, true
    keep_a, keep_b, admitted =
        _CH._counter_weight_accepts(wa, wb, weight_key, cell, step, event % UInt32)
    admitted || return a, b, false
    return _ces_cross_pair_velocities(a, b, fractions, speed, change, keep_a, keep_b)
end

@inline function _ces_cross_reuse_publish!(v, transfer, row, before, after, mass, weight)
    endpoint, valid = _ces_coulomb_endpoint(typeof(weight), after)
    valid || return false
    delta = _ces_bath_particle_transfer(before, map(Float64, endpoint), mass, Float64(weight))
    all(isfinite, delta) || return false
    @inbounds begin
        for d = 1:3
            v[d][row] = endpoint[d]
        end
        transfer[row] = delta
    end
    return true
end

function _ces_cross_reuse_scatter!(
    status,
    left,
    right,
    scan_left,
    receipt,
    fractions,
    amount,
    floor_speed,
    key,
    weight_key,
    channel,
    step,
    rows,
)
    p = _ch_index()
    if p <= rows
        @inbounds begin
            scan = scan_left ? left : right
            cell = _ces_coulomb_cell(scan[2][p])
            first_a, first_b = left[3][cell], right[3][cell]
            na = left[3][cell+1] - first_a
            nb = right[3][cell+1] - first_b
            small_left = na <= nb
            smaller, larger = minmax(na, nb)
            # The globally shorter scan side supplies slots even where it is
            # locally larger. Each slot owns one smaller row and one residue
            # class of larger rows, so different threads never share a kick.
            slot = p - (scan_left ? first_a : first_b)
            slot < smaller || return nothing
            iszero(slot) && CUDA.atomic_add!(pointer(receipt, 1), larger)
            vs, ks, _, ts, ws, ms = small_left ? left : right
            vl, kl, _, tl, wl, ml = small_left ? right : left
            first_s, first_l = small_left ? (first_a, first_b) : (first_b, first_a)
            small = _ces_coulomb_row(ks[first_s+slot])
            small_weight = ws[small]
            opening = ntuple(d -> Float64(vs[d][small]), Val(3))
            held = opening
            repeats = _des_cross_repeats(slot, smaller, larger)
            base = _ces_cross_reuse_base(amount, larger, repeats)
            device_cell = cell % UInt32
            for ordinal = slot:smaller:(larger-1)
                row = _ces_coulomb_row(kl[first_l+ordinal])
                old = ntuple(d -> Float64(vl[d][row]), Val(3))
                large_weight = wl[row]
                a, b = small_left ? (held, old) : (old, held)
                wa, wb = small_left ? (small_weight, large_weight) : (large_weight, small_weight)
                rate = _ces_cross_reuse_amount(base, Float64(max(wa, wb)))
                next_a, next_b, valid = _ces_cross_reuse_event(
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
                    _ch_flag!(status, 6, p, 3)
                    return nothing
                end
                held, next = small_left ? (next_a, next_b) : (next_b, next_a)
                if !_ces_cross_reuse_publish!(vl, tl, row, old, next, ml, large_weight)
                    _ch_flag!(status, 6, p, 4)
                    return nothing
                end
            end
            _ces_cross_reuse_publish!(vs, ts, small, opening, held, ms, small_weight) ||
                _ch_flag!(status, 6, p, 4)
        end
    end
    return nothing
end

function _ces_cross_coulomb_changes!(st, species, motion, cfg, cross, step, epoch, receipt; replay)
    a, b = cross.species
    pa, pb = species[a], species[b]
    counts = (length(pa.weight), length(pb.weight))
    zeros_delta = (0.0, 0.0, 0.0, 0.0)
    any(iszero, counts) && return (zeros_delta, zeros_delta), 0
    reuse = _des_cross_reuse(cross)
    shuffle = _CH._counter_cell_key(
        cfg.seed,
        reuse ? _CES_CROSS_REUSE_SHUFFLE : _CES_CROSS_SHUFFLE,
        epoch,
    )
    scatter = _CH._counter_cell_key(
        cfg.seed,
        reuse ? _CES_CROSS_REUSE_SCATTER : _CES_CROSS_SCATTER,
        epoch,
    )
    channel = (UInt32(a) << 16) | UInt32(b)
    reverse_channel = (UInt32(b) << 16) | UInt32(a)
    weight_key = if reuse && _ces_stochastic_weights(cfg)
        _CH._counter_weight_key(cfg.seed, _CES_CROSS_REUSE_WEIGHT, epoch, channel)
    else
        _ces_weight_key(cfg, epoch, channel)
    end
    for (s, count, shuffle_channel) in zip((a, b), counts, (channel, reverse_channel))
        candidate = motion[s]
        work = candidate.coulomb
        if count > 1 && _ces_coulomb_self_active(cfg, s)
            # Restore canonical row order after self shuffle. Cell offsets are unchanged.
            sort!(work.keys)
        else
            x = _ces_coulomb_positions(candidate, species[s], replay)
            _ces_coulomb_order!(st, work, x, count)
        end
        _ch_launch!(
            st,
            "cross Coulomb cell shuffle",
            _ces_cross_shuffle!,
            prod(st.g.n),
            work.keys,
            work.offsets,
            shuffle,
            shuffle_channel,
            step,
        )
        fill!(work.transfer, zeros_delta)
    end
    wa, wb = motion[a].coulomb, motion[b].coulomb
    left = (wa.after, wa.keys, wa.offsets, wa.transfer, pa.weight, Float64(pa.m))
    right = (wb.after, wb.keys, wb.offsets, wb.transfer, pb.weight, Float64(pb.m))
    fill!(wa.receipt, Int64(0))
    scan_left = counts[1] <= counts[2]
    kernel, label =
        reuse ? (_ces_cross_reuse_scatter!, "cross Coulomb occupancy reuse") :
        (_ces_cross_scatter!, "cross Coulomb matched scattering")
    _ch_launch!(
        st,
        label,
        kernel,
        min(counts...),
        left,
        right,
        scan_left,
        wa.receipt,
        cross.fractions,
        cross.gcdt,
        cfg.u_floor,
        scatter,
        weight_key,
        channel,
        step,
    )
    events = first(Array(wa.receipt))
    0 <= events <= _des_cross_cap(cross, counts...) ||
        throw(ArgumentError("CUDA electrostatic cross Coulomb count exceeds its pairing bound"))
    delta = (_ces_bath_sum!(st, wa.transfer, receipt), _ces_bath_sum!(st, wb.transfer, receipt))
    return delta, events
end
