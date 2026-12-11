# Independent shuffle and scatter domains, "CUDAESCS" and "CUDAESCA".
const _CES_COULOMB_SHUFFLE = 0x4355444145534353
const _CES_COULOMB_SCATTER = 0x4355444145534341
const _CESCoulombPhase = @NamedTuple{
    transfer::_CESBathPhase,
    pair_events::Int,
    triplets::Int,
    total_pair_events::Int,
    total_triplets::Int,
}

struct _CUDAESCoulombMotion
    before::NTuple{3,_CHF}
    after::NTuple{3,_CHF}
    transfer::_CESBathBuffer
    keys::_CHI
    offsets::_CHStatus
    receipt::_CHStatus
end

_ces_coulomb(cfg) = get(cfg, :coulomb, nothing)
_ces_coulomb_active(cfg, s) = cfg !== nothing && !_ch_zero(cfg.gcdt[s])
_ces_coulomb_rows(w::_CUDAESCoulombMotion) =
    (w.before..., w.after..., w.transfer, w.keys)

function _ces_coulomb_motion(cfg, s, n, cells)
    _ces_coulomb_active(cfg, s) || return nothing
    return _CUDAESCoulombMotion(
        ntuple(_ -> _ch_float(n), 3),
        ntuple(_ -> _ch_float(n), 3),
        _CESBathBuffer(undef, n),
        _CHI(undef, n),
        _CHStatus(undef, cells + 1),
        _CHStatus(undef, 2),
    )
end

function _ces_coulomb_coefficient(value)
    value isa Real && value >= 0 ||
        throw(ArgumentError("CUDA electrostatic Coulomb gcoeff must be real and nonnegative"))
    return _ces_signed(value, "Coulomb coefficient")
end

function _ces_coulomb_configuration(settings, dt, species)
    settings === nothing && return nothing
    required = (:gcoeff, :u_floor, :seed)
    settings isa NamedTuple && length(settings) == length(required) &&
        all(name -> haskey(settings, name), required) ||
        throw(ArgumentError("CUDA electrostatic coulomb requires gcoeff, u_floor and seed"))
    n = length(species)
    n <= _CH._COUNTER_CELL_MAX_SPECIES ||
        throw(ArgumentError("CUDA electrostatic Coulomb supports at most 65535 species"))
    settings.seed isa Integer && !(settings.seed isa Bool) ||
        throw(ArgumentError("CUDA electrostatic Coulomb seed must be an integer"))
    seed = _CH._nonnegative_uint64("CUDA electrostatic Coulomb seed", settings.seed)
    settings.u_floor isa Real ||
        throw(ArgumentError("CUDA electrostatic Coulomb u_floor must be real"))
    u_floor = _ces_signed(settings.u_floor, "Coulomb speed floor")
    u_floor > 0 || throw(ArgumentError("CUDA electrostatic Coulomb u_floor must be positive"))
    coefficients = if settings.gcoeff isa Real
        value = _ces_coulomb_coefficient(settings.gcoeff)
        ntuple(_ -> value, n)
    else
        settings.gcoeff isa Tuple && length(settings.gcoeff) == n ||
            throw(ArgumentError("CUDA electrostatic Coulomb needs one coefficient per species"))
        map(_ces_coulomb_coefficient, settings.gcoeff)
    end
    Q = _CH._exact_rational
    gcdt = map(coefficients) do value
        _ch_zero(value) && return 0.0
        scaled = _CH._from_exact(Float64, Q(value) * Q(dt))
        _ch_supported(scaled) && scaled > 0.0 ||
            throw(ArgumentError("CUDA electrostatic Coulomb coefficient times dt must stay normal"))
        return scaled
    end
    return (;
        policy = :equal_weight_cell_takizuka_abe_seeded_triplets_v1,
        cell_policy = :represented_closing_coordinate_dx_v1,
        arithmetic_policy = :scaled_variance_native_guarded_rne_v1,
        coefficients,
        gcdt,
        u_floor,
        seed,
    )
end

function _ces_zero_coulomb(epoch::UInt64)
    return (
        transfer = _ces_zero_bath(epoch),
        pair_events = 0,
        triplets = 0,
        total_pair_events = 0,
        total_triplets = 0,
    )
end

function _ces_validate_coulomb(cfg, phase, step)
    if cfg === nothing
        phase === nothing || throw(ArgumentError("unexpected CUDA electrostatic Coulomb phase"))
        return nothing
    end
    _CH._counter_cell_word("CUDA electrostatic Coulomb step", step, 0)
    phase isa _CESCoulombPhase ||
        throw(ArgumentError("CUDA electrostatic Coulomb phase layout differs"))
    k = phase.transfer
    all(isfinite, (k.previous_work, k.last_work, k.total_work)) &&
        all(isfinite, (k.previous_momentum..., k.last_momentum..., k.total_momentum...)) &&
        isequal(k.previous_work + k.last_work, k.total_work) &&
        isequal(map(+, k.previous_momentum, k.last_momentum), k.total_momentum) ||
        throw(ArgumentError("CUDA electrostatic Coulomb energy or impulse ledger differs"))
    (; pair_events, triplets, total_pair_events, total_triplets) = phase
    0 <= triplets <= div(pair_events, 3) &&
        0 <= pair_events <= total_pair_events &&
        0 <= triplets <= total_triplets <= div(total_pair_events, 3) ||
        throw(ArgumentError("CUDA electrostatic Coulomb pair counts differ"))
    if iszero(step) || all(_ch_zero, cfg.gcdt)
        isequal(phase, _ces_zero_coulomb(k.epoch)) ||
            throw(ArgumentError("CUDA electrostatic inactive Coulomb phase must be zero"))
    elseif step == 1
        pair_events == total_pair_events && triplets == total_triplets &&
            isequal(k.previous_work, 0.0) && isequal(k.previous_momentum, (0.0, 0.0, 0.0)) ||
            throw(ArgumentError("CUDA electrostatic first Coulomb opening ledger must be zero"))
    end
    return nothing
end

function _ces_coulomb_weights!(status, weights, count)
    p = _ch_index()
    if p <= count
        @inbounds value = weights[p]
        @inbounds reference = weights[1]
        value == reference && _ch_supported(value) && value > 0 ||
            _ch_flag!(status, 6, p, 0)
    end
    return nothing
end

function _ces_coulomb_admit_weights(st, species, motion)
    for (ps, candidate) in zip(species, motion)
        candidate.coulomb === nothing && continue
        _ch_launch!(st, "equal Coulomb weights", _ces_coulomb_weights!, length(ps.weight), ps.weight)
    end
    return nothing
end

function _ces_coulomb_seed!(st, species, motion)
    _ces_coulomb_admit_weights(st, species, motion)
    for (ps, candidate) in zip(species, motion)
        work = candidate.coulomb
        work === nothing || foreach(copyto!, work.before, ps.v)
    end
    return nothing
end

function _ces_coulomb_keys!(status, keys, x, dx, cells, count)
    p = _ch_index()
    if p <= count
        @inbounds coordinate = CUDA.div_rn(x[p], dx)
        if !isfinite(coordinate) || coordinate < 0.0
            _ch_flag!(status, 6, p, 1)
            return nothing
        end
        # Valid positions are in [0,L); the last division can round to n.
        cell = coordinate >= Float64(cells) ? cells : unsafe_trunc(Int, floor(coordinate)) + 1
        @inbounds keys[p] = (UInt64(cell) << 32) | UInt64(p)
    end
    return nothing
end

@inline _ces_coulomb_cell(key::UInt64) = (key >> 32) % Int
@inline _ces_coulomb_row(key::UInt64) = Int(key % UInt32)

function _ces_coulomb_offsets!(status, offsets, keys, rows, count)
    cell = _ch_index()
    if cell <= count
        left, right = 1, rows + 1
        while left < right
            mid = left + (right - left) ÷ 2
            @inbounds smaller = _ces_coulomb_cell(keys[mid]) < cell
            if smaller
                left = mid + 1
            else
                right = mid
            end
        end
        @inbounds offsets[cell] = left
    end
    return nothing
end

function _ces_coulomb_shuffle!(status, keys, offsets, receipt, key, channel, step, count)
    cell = _ch_index()
    if cell <= count
        @inbounds first, stop = offsets[cell], offsets[cell+1]
        rows = stop - first
        rows < 2 && return nothing
        stream = _CH._CounterCellStream(key, channel, cell % UInt32, step)
        cursor = _CH._counter_cursor()
        for p = (stop-1):-1:(first+1)
            j, cursor = _CH._counter_index(stream, cursor, first, UInt64(p - first + 1))
            if cursor.exhausted
                _ch_flag!(status, 6, cell, 2)
                return nothing
            end
            @inbounds keys[p], keys[j] = keys[j], keys[p]
        end
        triplet = isodd(rows)
        events = triplet ? 3 + (rows - 3) ÷ 2 : rows ÷ 2
        CUDA.atomic_add!(pointer(receipt, 1), events)
        triplet && CUDA.atomic_add!(pointer(receipt, 2), Int64(1))
    end
    return nothing
end

@inline function _ces_coulomb_open(high, low)
    word = (UInt64(high) << 32) | UInt64(low)
    return (Float64(word >> 12) + 0.5) * 0x1p-52
end

@inline _ces_coulomb_cross(a, b) = (
    a[2] * b[3] - a[3] * b[2],
    a[3] * b[1] - a[1] * b[3],
    a[1] * b[2] - a[2] * b[1],
)
@inline _ces_coulomb_norm(a) = hypot(hypot(a[1], a[2]), a[3])

@inline function _ces_coulomb_angle(amount, speed, fraction, key, channel, cell, step, event)
    rate, erate = _ces_bath_fraction(amount)
    velocity, evelocity = _ces_bath_fraction(speed)
    mantissa = rate / (velocity * velocity * velocity)
    exponent = erate - Int32(3) * evelocity - Int32(fraction)
    variance = ldexp(mantissa, exponent)
    # Each pair owns two fixed blocks. No rejection draw in another cell or
    # event can enter this address, even for the three sequential odd-cell kicks.
    block = (2 * (event - 1)) % UInt32
    a = _CH._philox4x32_10((block, channel, cell, step), key)
    b = _CH._philox4x32_10((block + UInt32(1), channel, cell, step), key)
    u, v = _ces_coulomb_open(a[1], a[2]), _ces_coulomb_open(a[3], a[4])
    azimuth = 2 * _ces_coulomb_open(b[1], b[2])
    if variance > 1.0
        c = 2u - 1.0
        return c - 1.0, sqrt((1.0 - c) * (1.0 + c)), azimuth, true
    end
    draw = sqrt(-2.0 * log(u)) * cospi(2v)
    tangent = ldexp(
        sqrt(isodd(exponent) ? 2mantissa : mantissa) * draw,
        fld(exponent, Int32(2)),
    )
    _ch_zero(draw) && return 0.0, 0.0, azimuth, true
    if !_ch_supported(tangent) || _ch_zero(tangent)
        return 0.0, 0.0, azimuth, false
    end
    if abs(tangent) <= 1.0
        q = tangent^2
        return -2q / (1.0 + q), 2tangent / (1.0 + q), azimuth, _ch_supported(q) && q > 0
    end
    reciprocal = inv(tangent)
    q = reciprocal^2
    return -2.0 / (1.0 + q), 2reciprocal / (1.0 + q), azimuth, true
end

@inline function _ces_coulomb_pair!(
    out, i, j, amount, floor_speed, half, key, channel, cell, step, event,
)
    @inbounds begin
        a = ntuple(d -> out[d][i], Val(3))
        b = ntuple(d -> out[d][j], Val(3))
        g = map(CUDA.sub_rn, a, b)
        all(_ch_supported, g) || return false
        speed = _ces_coulomb_norm(g)
        _ch_zero(speed) && return true
        _ch_supported(speed) || return false
        longitudinal, transverse, azimuth, valid = _ces_coulomb_angle(
            amount, max(speed, floor_speed), half, key, channel, cell, step, event,
        )
        valid || return false
        _ch_zero(longitudinal) && _ch_zero(transverse) && return true

        direction = map(x -> x / speed, g)
        x, y, z = map(abs, direction)
        # Use the least aligned axis to keep the perpendicular normalization
        # independent of how close the relative direction is to a pole.
        axis = x <= y && x <= z ? (1.0, 0.0, 0.0) :
               y <= z ? (0.0, 1.0, 0.0) : (0.0, 0.0, 1.0)
        normal = _ces_coulomb_cross(direction, axis)
        normal_length = _ces_coulomb_norm(normal)
        perpendicular = map(x -> x / normal_length, normal)
        tangent = _ces_coulomb_cross(direction, perpendicular)
        sine, cosine = sincospi(azimuth)
        polar, azim = transverse * cosine, transverse * sine
        kick = ntuple(Val(3)) do d
            (speed / 2) * ((longitudinal * direction[d] + polar * perpendicular[d]) +
                          azim * tangent[d])
        end
        newa, newb = map(CUDA.add_rn, a, kick), map(CUDA.sub_rn, b, kick)
        all(_ch_supported, (kick..., newa..., newb...)) || return false
        for d = 1:3
            out[d][i], out[d][j] = newa[d], newb[d]
        end
    end
    return true
end

function _ces_coulomb_scatter!(status, out, keys, offsets, amount, floor_speed, key, channel, step, rows)
    p = _ch_index()
    if p <= rows
        @inbounds cell = _ces_coulomb_cell(keys[p])
        @inbounds first, stop = offsets[cell], offsets[cell+1]
        total = stop - first
        total < 2 && return nothing
        local_row = p - first
        device_cell = cell % UInt32
        valid = true
        if isodd(total) && local_row < 3
            if iszero(local_row)
                @inbounds a, b, c = map(_ces_coulomb_row, (keys[p], keys[p+1], keys[p+2]))
                for (event, (i, j)) in enumerate(((a, b), (b, c), (c, a)))
                    valid = _ces_coulomb_pair!(
                        out, i, j, amount, floor_speed, true, key, channel, device_cell, step, event,
                    )
                    valid || break
                end
            end
        else
            prefix = isodd(total) ? 3 : 0
            remainder = local_row - prefix
            if iseven(remainder)
                @inbounds i, j = _ces_coulomb_row(keys[p]), _ces_coulomb_row(keys[p+1])
                event = prefix + remainder ÷ 2 + 1
                valid = _ces_coulomb_pair!(
                    out, i, j, amount, floor_speed, false, key, channel, device_cell, step, event,
                )
            end
        end
        valid || _ch_flag!(status, 6, p, 3)
    end
    return nothing
end

function _ces_coulomb_transfer!(status, transfer, before, after, weight, mass, rows)
    p = _ch_index()
    if p <= rows
        @inbounds begin
            a = ntuple(d -> before[d][p], Val(3))
            b = ntuple(d -> after[d][p], Val(3))
            delta = _ces_bath_particle_transfer(a, b, mass, weight[p])
            all(isfinite, delta) || _ch_flag!(status, 6, p, 4)
            transfer[p] = delta
        end
    end
    return nothing
end

function _ces_coulomb_changes!(st, species, motion, counter_step, epoch; replay = false)
    cfg = _ces_coulomb(st.configuration)
    shuffle = _CH._counter_cell_key(cfg.seed, _CES_COULOMB_SHUFFLE, epoch)
    scatter = _CH._counter_cell_key(cfg.seed, _CES_COULOMB_SCATTER, epoch)
    cells, dx = only(st.g.n), only(st.g.dx)
    delta = (0.0, 0.0, 0.0, 0.0)
    pairs, triplets = 0, 0
    receipt = Vector{_CESBathTransfer}(undef, 1)
    for (s, (ps, candidate)) in enumerate(zip(species, motion))
        w = candidate.coulomb
        w === nothing && continue
        n = length(ps.weight)
        iszero(n) && continue
        x = replay ? only(ps.x) : candidate.x
        before = replay ? w.before : (candidate.vx, ps.v[2], ps.v[3])
        foreach(copyto!, w.after, before)
        if n > 1
            channel = (UInt32(s) << 16) | UInt32(s)
            _ch_launch!(st, "Coulomb closing cells", _ces_coulomb_keys!, n, w.keys, x, dx, cells)
            sort!(w.keys)
            _ch_launch!(
                st, "Coulomb cell offsets", _ces_coulomb_offsets!, cells + 1, w.offsets, w.keys, n,
            )
            fill!(w.receipt, Int64(0))
            _ch_launch!(
                st, "Coulomb cell shuffle", _ces_coulomb_shuffle!, cells,
                w.keys, w.offsets, w.receipt, shuffle, channel, counter_step,
            )
            _ch_launch!(
                st, "Coulomb pair scatter", _ces_coulomb_scatter!, n,
                w.after, w.keys, w.offsets, cfg.gcdt[s], cfg.u_floor, scatter, channel, counter_step,
            )
            events, odd = Array(w.receipt)
            pairs += events
            triplets += odd
            _ch_launch!(
                st, "Coulomb transfer", _ces_coulomb_transfer!, n,
                w.transfer, before, w.after, ps.weight, ps.m,
            )
            delta = map(+, delta, _ces_bath_sum!(st, w.transfer, receipt))
        end
        if replay
            _ch_launch!(st, "Coulomb velocity replay", _ces_coulomb_check!, n, ps.v, w.after)
        end
    end
    return delta, pairs, triplets
end

function _ces_coulomb_check!(status, stored, replayed, n)
    p = _ch_index()
    if p <= n
        @inbounds for d = 1:3
            reinterpret(UInt64, stored[d][p]) == reinterpret(UInt64, replayed[d][p]) ||
                _ch_flag!(status, 6, p, d)
        end
    end
    return nothing
end

_ces_apply_coulomb!(st, species, ::Nothing) = nothing
function _ces_apply_coulomb!(st, species, counter_step::UInt32)
    old = st.coulomb
    budget = old.transfer
    delta, pair_events, triplets = _ces_coulomb_changes!(
        st, species, st.motion, counter_step, budget.epoch,
    )
    last_work, last_momentum = first(delta), Base.tail(delta)
    previous_work, previous_momentum = budget.total_work, budget.total_momentum
    transfer = (;
        epoch = budget.epoch,
        previous_work,
        last_work,
        total_work = previous_work + last_work,
        previous_momentum,
        last_momentum,
        total_momentum = map(+, previous_momentum, last_momentum),
    )
    phase = (;
        transfer,
        pair_events,
        triplets,
        total_pair_events = Base.checked_add(old.total_pair_events, pair_events),
        total_triplets = Base.checked_add(old.total_triplets, triplets),
    )
    _ces_validate_coulomb(_ces_coulomb(st.configuration), phase, Int(counter_step))
    return phase
end
