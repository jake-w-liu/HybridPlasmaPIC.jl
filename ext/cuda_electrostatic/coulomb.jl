# Independent shuffle and scatter domains, "CUDAESCS" and "CUDAESCA".
const _CES_COULOMB_SHUFFLE = 0x4355444145534353
const _CES_COULOMB_SCATTER = 0x4355444145534341
# "CESW" with the low 32 bits reserved for the ordered species channel.
const _CES_COULOMB_WEIGHT = 0x4345535700000000
const _CESCoulombPhase = @NamedTuple{
    transfer::_CESBathPhase,
    pair_events::Int,
    triplets::Int,
    total_pair_events::Int,
    total_triplets::Int,
}
const _CESCrossCoulombReceipt =
    @NamedTuple{pair_events::Int, total_pair_events::Int, transfer::NTuple{2,_CESBathPhase}}
const _CESCoulombWithCrossPhase = @NamedTuple{
    transfer::_CESBathPhase,
    pair_events::Int,
    triplets::Int,
    total_pair_events::Int,
    total_triplets::Int,
    cross::_CESCrossCoulombReceipt,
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
_ces_stochastic_weights(::Nothing) = false
_ces_stochastic_weights(cfg) = get(cfg, :weight_policy, :equal) === :stochastic
function _ces_weight_key(cfg, epoch, channel)
    _ces_stochastic_weights(cfg) || return nothing
    return _CH._counter_weight_key(cfg.seed, _CES_COULOMB_WEIGHT, epoch, channel)
end
_ces_cross_channel(::Nothing) = nothing
_ces_cross_channel(cfg) = get(cfg, :cross, nothing)
_ces_coulomb_self_active(cfg, s) = cfg !== nothing && !_ch_zero(cfg.gcdt[s])
function _ces_coulomb_active(cfg, s)
    cross = _ces_cross_channel(cfg)
    return _ces_coulomb_self_active(cfg, s) || (cross !== nothing && s in cross.species)
end
_ces_coulomb_rows(w::_CUDAESCoulombMotion) = (w.before..., w.after..., w.transfer, w.keys)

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

function _ces_coulomb_amount(value, dt)
    _ch_zero(value) && return 0.0
    Q = _CH._exact_rational
    scaled = _CH._from_exact(Float64, Q(value) * Q(dt))
    _ch_supported(scaled) && scaled > 0.0 ||
        throw(ArgumentError("CUDA electrostatic Coulomb coefficient times dt must stay normal"))
    return scaled
end

include("physical_coulomb.jl")

# D1 files predating the nonzero kick guard can have a different
# contraction of the longitudinal component. Select the arithmetic before
# replay. A failed replay must never search for a more favorable order.
function _ces_d1_coulomb_configuration(settings, dt, species, dx)
    if settings isa NamedTuple && haskey(settings, :self_rotation)
        settings.self_rotation === :longitudinal_fma ||
            throw(ArgumentError("CUDA electrostatic self_rotation must be :longitudinal_fma"))
        base = Base.structdiff(settings, NamedTuple{(:self_rotation,)})
        cfg = _ces_coulomb_configuration(base, dt, species, dx)
        return merge(cfg, (; self_rotation = :longitudinal_fma))
    end
    return _ces_coulomb_configuration(settings, dt, species, dx)
end

function _ces_coulomb_configuration(settings, dt, species, dx)
    settings === nothing && return nothing
    physical = settings isa NamedTuple && haskey(settings, :coulomb_log)
    required =
        physical ? (:coulomb_log, :epsilon0, :weight_to_number, :u_floor, :seed) :
        (:gcoeff, :u_floor, :seed)
    allowed = physical ? (required..., :weight_policy) : (required..., :cross, :weight_policy)
    settings isa NamedTuple &&
        all(name -> haskey(settings, name), required) &&
        all(name -> name in allowed, keys(settings)) || throw(
        ArgumentError(
            "CUDA electrostatic coulomb requires u_floor, seed and either gcoeff or coulomb_log, epsilon0, weight_to_number",
        ),
    )
    policy = get(settings, :weight_policy, :equal)
    policy === :equal ||
        policy === :stochastic ||
        throw(
            ArgumentError("CUDA electrostatic Coulomb weight_policy must be :equal or :stochastic"),
        )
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
    physical && return _ces_physical_coulomb(settings, dt, species, dx, seed, u_floor, policy)
    coefficients = if settings.gcoeff isa Real
        value = _ces_coulomb_coefficient(settings.gcoeff)
        ntuple(_ -> value, n)
    else
        settings.gcoeff isa Tuple && length(settings.gcoeff) == n ||
            throw(ArgumentError("CUDA electrostatic Coulomb needs one coefficient per species"))
        map(_ces_coulomb_coefficient, settings.gcoeff)
    end
    gcdt = map(value -> _ces_coulomb_amount(value, dt), coefficients)
    config = (;
        policy = :equal_weight_cell_takizuka_abe_seeded_triplets_v1,
        cell_policy = :represented_closing_coordinate_dx_v1,
        arithmetic_policy = :scaled_variance_native_guarded_rne_v1,
        coefficients,
        gcdt,
        u_floor,
        seed,
    )
    if policy === :stochastic
        config = merge(
            config,
            (
                policy = :stochastic_weight_cell_takizuka_abe_seeded_triplets_v1,
                weight_policy = policy,
            ),
        )
    end
    cross = _ces_coulomb_cross_configuration(get(settings, :cross, nothing), dt, species)
    return cross === nothing ? config : merge(config, (; cross))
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

function _ces_zero_coulomb(epoch::UInt64, cfg)
    phase = _ces_zero_coulomb(epoch)
    _ces_cross_channel(cfg) === nothing && return phase
    return merge(phase, (cross = _ces_zero_cross_coulomb(epoch),))
end

function _ces_coulomb_reinitialize(st)
    st.coulomb === nothing && return nothing
    previous = st.coulomb.transfer.epoch
    epoch = st.initialized ? Base.checked_add(previous, one(UInt64)) : previous
    return _ces_zero_coulomb(epoch, _ces_coulomb(st.configuration))
end

function _ces_validate_coulomb(cfg, phase, step, species, cells)
    if cfg === nothing
        phase === nothing || throw(ArgumentError("unexpected CUDA electrostatic Coulomb phase"))
        return nothing
    end
    _CH._counter_cell_word("CUDA electrostatic Coulomb step", step, 0)
    cross = _ces_cross_channel(cfg)
    (cross === nothing ? phase isa _CESCoulombPhase : phase isa _CESCoulombWithCrossPhase) ||
        throw(ArgumentError("CUDA electrostatic Coulomb phase layout differs"))
    k = phase.transfer
    _des_coulomb_transfer_valid(k, phase) ||
        throw(ArgumentError("CUDA electrostatic Coulomb energy or impulse ledger differs"))
    (; pair_events, triplets, total_pair_events, total_triplets) = phase
    _des_coulomb_counts_valid(phase) ||
        throw(ArgumentError("CUDA electrostatic Coulomb pair counts differ"))
    if iszero(step) || all(_ch_zero, cfg.gcdt)
        iszero(total_pair_events) &&
            iszero(total_triplets) &&
            isequal(k, _ces_zero_bath(k.epoch)) ||
            throw(ArgumentError("CUDA electrostatic inactive Coulomb phase must be zero"))
    elseif step == 1
        pair_events == total_pair_events &&
            triplets == total_triplets &&
            isequal(k.previous_work, 0.0) &&
            isequal(k.previous_momentum, (0.0, 0.0, 0.0)) ||
            throw(ArgumentError("CUDA electrostatic first Coulomb opening ledger must be zero"))
    end
    cross === nothing || _ces_validate_cross_coulomb(phase.cross, k.epoch, step)
    return _des_coulomb_inventory("CUDA electrostatic", phase, step, species, cells, cross) do i
        _ces_coulomb_self_active(cfg, i)
    end
end

function _ces_coulomb_weights!(status, weights, stochastic, count)
    p = _ch_index()
    if p <= count
        @inbounds value = weights[p]
        @inbounds reference = weights[1]
        (stochastic || value == reference) && _ch_supported(value) && value > 0 ||
            _ch_flag!(status, 6, p, 0)
    end
    return nothing
end

function _ces_coulomb_admit_weights(st, species, motion)
    cfg = _ces_coulomb(st.configuration)
    stochastic = _ces_stochastic_weights(cfg)
    for (ps, candidate) in zip(species, motion)
        candidate.coulomb === nothing && continue
        _ch_launch!(
            st,
            "Coulomb weights",
            _ces_coulomb_weights!,
            length(ps.weight),
            ps.weight,
            stochastic,
        )
    end
    stochastic && return nothing
    cross = _ces_cross_channel(cfg)
    cross === nothing || _ces_coulomb_admit_cross_weights(st, species, cross)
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

@inline function _ces_coulomb_shuffle_rows!(keys, first, stop, key, channel, cell, step)
    stream = _CH._CounterCellStream(key, channel, cell, step)
    cursor = _CH._counter_cursor()
    for p = (stop-1):-1:(first+1)
        j, cursor = _CH._counter_index(stream, cursor, first, UInt64(p - first + 1))
        cursor.exhausted && return false
        @inbounds keys[p], keys[j] = keys[j], keys[p]
    end
    return true
end

function _ces_coulomb_shuffle!(status, keys, offsets, receipt, key, channel, step, count)
    cell = _ch_index()
    if cell <= count
        @inbounds first, stop = offsets[cell], offsets[cell+1]
        rows = stop - first
        rows < 2 && return nothing
        if !_ces_coulomb_shuffle_rows!(keys, first, stop, key, channel, cell % UInt32, step)
            _ch_flag!(status, 6, cell, 2)
            return nothing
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

@inline _ces_coulomb_cross(a, b) =
    (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
@inline _ces_coulomb_norm(a) = hypot(hypot(a[1], a[2]), a[3])

@inline _ces_coulomb_rate_parts(amount::Float64) = _ces_bath_fraction(amount)
@inline _ces_coulomb_rate_parts(amount::Tuple{Float64,Int32}) = amount

@inline function _ces_coulomb_angle(amount, speed, fraction, key, channel, cell, step, event)
    rate, erate = _ces_coulomb_rate_parts(amount)
    velocity, evelocity = _ces_bath_fraction(speed)
    mantissa = rate / (velocity * velocity * velocity)
    exponent = erate - Int32(3) * evelocity - Int32(fraction)
    variance = ldexp(mantissa, exponent)
    # The CPU can resolve the discontinuous switch with exact rational
    # bounds on π. Refuse the uncertainty interval on a resident device.
    if amount isa _CESPhysicalRate &&
       abs(variance - 1.0) <= (64 + 4 * _ces_rate_dimension(amount)) * eps(Float64)
        return 0.0, 0.0, 0.0, false
    end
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
    tangent = ldexp(sqrt(isodd(exponent) ? 2mantissa : mantissa) * draw, fld(exponent, Int32(2)))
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

@inline function _ces_coulomb_rotation(
    a,
    b,
    amount,
    floor_speed,
    half,
    key,
    channel,
    cell,
    step,
    event,
    order = Val(false),
)
    z = (0.0, 0.0, 0.0)
    g = map(CUDA.sub_rn, a, b)
    all(_ch_supported, g) || return 0.0, z, false
    speed = _ces_coulomb_norm(g)
    _ch_zero(speed) && return 0.0, z, true
    _ch_supported(speed) || return 0.0, z, false
    longitudinal, transverse, azimuth, valid =
        _ces_coulomb_angle(amount, max(speed, floor_speed), half, key, channel, cell, step, event)
    valid || return 0.0, z, false
    _ch_zero(longitudinal) && _ch_zero(transverse) && return 0.0, z, true

    direction = map(x -> x / speed, g)
    x, y, zdir = map(abs, direction)
    # Use the least aligned axis to keep the perpendicular normalization
    # independent of how close the relative direction is to a pole.
    axis = x <= y && x <= zdir ? (1.0, 0.0, 0.0) : y <= zdir ? (0.0, 1.0, 0.0) : (0.0, 0.0, 1.0)
    normal = _ces_coulomb_cross(direction, axis)
    normal_length = _ces_coulomb_norm(normal)
    perpendicular = map(x -> x / normal_length, normal)
    tangent = _ces_coulomb_cross(direction, perpendicular)
    sine, cosine = sincospi(azimuth)
    polar, azim = transverse * cosine, transverse * sine
    change = ntuple(Val(3)) do d
        if order isa Val{true}
            angular = CUDA.mul_rn(polar, perpendicular[d])
            fma(azim, tangent[d], fma(longitudinal, direction[d], angular))
        else
            (longitudinal * direction[d] + polar * perpendicular[d]) + azim * tangent[d]
        end
    end
    return speed, change, true
end

# The rotation uses binary64. Store a represented endpoint at each
# publication, including each of the three successive self events.
@inline _ces_coulomb_endpoint(::Type{Float64}, v) = v, all(_ch_supported, v)
@inline function _ces_coulomb_endpoint(::Type{Float32}, v)
    u = map(Float32, v)
    ok = all(_ch_supported, u) && all(d -> !_ch_zero(u[d]) || _ch_zero(v[d]), 1:3)
    return u, ok
end

@inline function _ces_coulomb_pair!(
    out,
    weights,
    weight_key,
    i,
    j,
    amount,
    total,
    floor_speed,
    half,
    key,
    channel,
    cell,
    step,
    event,
    order,
)
    @inbounds begin
        T = eltype(weights)
        a = ntuple(d -> Float64(out[d][i]), Val(3))
        b = ntuple(d -> Float64(out[d][j]), Val(3))
        rate = _ces_self_amount(amount, total, Float64(weights[i]), Float64(weights[j]))
        speed, change, valid = _ces_coulomb_rotation(
            a,
            b,
            rate,
            floor_speed,
            half,
            key,
            channel,
            cell,
            step,
            event,
            order,
        )
        valid || return false
        _ch_zero(speed) && return true
        keep_a, keep_b, valid = _CH._counter_weight_accepts(
            weights[i],
            weights[j],
            weight_key,
            cell,
            step,
            event % UInt32,
        )
        valid || return false
        kick = map(u -> (speed / 2) * u, change)
        # Zero is valid for an exactly absent component. Reject underflow
        # of a finite nonzero component, as in the cross-species kernel.
        for d = 1:3
            !_ch_zero(change[d]) && _ch_zero(kick[d]) && return false
        end
        newa = keep_a ? map(CUDA.add_rn, a, kick) : a
        newb = keep_b ? map(CUDA.sub_rn, b, kick) : b
        final_a, valid_a = _ces_coulomb_endpoint(T, newa)
        final_b, valid_b = _ces_coulomb_endpoint(T, newb)
        all(_ch_supported, kick) && valid_a && valid_b || return false
        for d = 1:3
            keep_a && (out[d][i] = final_a[d])
            keep_b && (out[d][j] = final_b[d])
        end
    end
    return true
end

function _ces_coulomb_scatter!(
    status,
    out,
    weights,
    weight_key,
    keys,
    offsets,
    amount,
    floor_speed,
    key,
    channel,
    step,
    order,
    rows,
)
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
                        out,
                        weights,
                        weight_key,
                        i,
                        j,
                        amount,
                        total,
                        floor_speed,
                        true,
                        key,
                        channel,
                        device_cell,
                        step,
                        event,
                        order,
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
                    out,
                    weights,
                    weight_key,
                    i,
                    j,
                    amount,
                    total,
                    floor_speed,
                    false,
                    key,
                    channel,
                    device_cell,
                    step,
                    event,
                    order,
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
            delta = _ces_bath_particle_transfer(
                map(Float64, a),
                map(Float64, b),
                Float64(mass),
                Float64(weight[p]),
            )
            all(isfinite, delta) || _ch_flag!(status, 6, p, 4)
            transfer[p] = delta
        end
    end
    return nothing
end

function _ces_coulomb_order!(st, work, x, count)
    cells = prod(st.g.n)
    if x isa Tuple
        _ch_launch!(
            st,
            "Cartesian Coulomb closing cells",
            _cex_coulomb_keys!,
            count,
            work.keys,
            x,
            st.g.dx,
            st.g.n,
        )
    else
        _ch_launch!(
            st,
            "Coulomb closing cells",
            _ces_coulomb_keys!,
            count,
            work.keys,
            x,
            only(st.g.dx),
            cells,
        )
    end
    sort!(work.keys)
    _ch_launch!(
        st,
        "Coulomb cell offsets",
        _ces_coulomb_offsets!,
        cells + 1,
        work.offsets,
        work.keys,
        count,
    )
    return nothing
end

function _ces_coulomb_changes!(st, species, motion, counter_step, epoch; replay = false)
    cfg = _ces_coulomb(st.configuration)
    shuffle = _CH._counter_cell_key(cfg.seed, _CES_COULOMB_SHUFFLE, epoch)
    scatter = _CH._counter_cell_key(cfg.seed, _CES_COULOMB_SCATTER, epoch)
    cells = prod(st.g.n)
    delta = (0.0, 0.0, 0.0, 0.0)
    pairs, triplets = 0, 0
    receipt = Vector{_CESBathTransfer}(undef, 1)
    for (s, (ps, candidate)) in enumerate(zip(species, motion))
        w = candidate.coulomb
        w === nothing && continue
        n = length(ps.weight)
        iszero(n) && continue
        before = replay ? w.before : _ces_coulomb_opening(candidate, ps, st.configuration)
        foreach(copyto!, w.after, before)
        if n > 1 && _ces_coulomb_self_active(cfg, s)
            channel = (UInt32(s) << 16) | UInt32(s)
            _ces_coulomb_order!(st, w, _ces_coulomb_positions(candidate, ps, replay), n)
            fill!(w.receipt, Int64(0))
            _ch_launch!(
                st,
                "Coulomb cell shuffle",
                _ces_coulomb_shuffle!,
                cells,
                w.keys,
                w.offsets,
                w.receipt,
                shuffle,
                channel,
                counter_step,
            )
            weight_key = _ces_weight_key(cfg, epoch, channel)
            _ch_launch!(
                st,
                "Coulomb pair scatter",
                _ces_coulomb_scatter!,
                n,
                w.after,
                ps.weight,
                weight_key,
                w.keys,
                w.offsets,
                cfg.gcdt[s],
                cfg.u_floor,
                scatter,
                channel,
                counter_step,
                Val(haskey(cfg, :self_rotation)),
            )
            events, odd = Array(w.receipt)
            pairs += events
            triplets += odd
            _ch_launch!(
                st,
                "Coulomb transfer",
                _ces_coulomb_transfer!,
                n,
                w.transfer,
                before,
                w.after,
                ps.weight,
                ps.m,
            )
            delta = map(+, delta, _ces_bath_sum!(st, w.transfer, receipt))
        end
    end
    cross = _ces_cross_channel(cfg)
    cross_delta, cross_pairs = if cross === nothing
        nothing, 0
    else
        _ces_cross_coulomb_changes!(
            st,
            species,
            motion,
            cfg,
            cross,
            counter_step,
            epoch,
            receipt;
            replay,
        )
    end
    if replay
        for (ps, candidate) in zip(species, motion)
            w = candidate.coulomb
            w === nothing && continue
            _ch_launch!(
                st,
                "Coulomb velocity replay",
                _ces_coulomb_check!,
                length(ps.weight),
                _ces_coulomb_closing(candidate, ps, st.configuration),
                w.after,
            )
        end
    end
    return (; delta, pairs, triplets, cross_delta, cross_pairs)
end

function _ces_coulomb_check!(status, stored, replayed, n)
    p = _ch_index()
    if p <= n
        @inbounds for d = 1:3
            isequal(stored[d][p], replayed[d][p]) || _ch_flag!(status, 6, p, d)
        end
    end
    return nothing
end

function _ces_advance_coulomb_transfer(budget, delta)
    last_work, last_momentum = first(delta), Base.tail(delta)
    previous_work, previous_momentum = budget.total_work, budget.total_momentum
    return (;
        epoch = budget.epoch,
        previous_work,
        last_work,
        total_work = previous_work + last_work,
        previous_momentum,
        last_momentum,
        total_momentum = map(+, previous_momentum, last_momentum),
    )
end

_ces_apply_coulomb!(st, species, ::Nothing) = nothing
function _ces_apply_coulomb!(st, species, counter_step::UInt32)
    old = st.coulomb
    budget = old.transfer
    changes = _ces_coulomb_changes!(st, species, st.motion, counter_step, budget.epoch)
    pair_events, triplets = changes.pairs, changes.triplets
    phase = (;
        transfer = _ces_advance_coulomb_transfer(budget, changes.delta),
        pair_events,
        triplets,
        total_pair_events = Base.checked_add(old.total_pair_events, pair_events),
        total_triplets = Base.checked_add(old.total_triplets, triplets),
    )
    if changes.cross_delta !== nothing
        cross = (
            pair_events = changes.cross_pairs,
            total_pair_events = Base.checked_add(old.cross.total_pair_events, changes.cross_pairs),
            transfer = map(_ces_advance_coulomb_transfer, old.cross.transfer, changes.cross_delta),
        )
        phase = merge(phase, (; cross))
    end
    cfg = _ces_coulomb(st.configuration)
    _ces_validate_coulomb(cfg, phase, Int(counter_step), species, prod(st.g.n))
    return phase
end

include("cross_coulomb.jl")
