const _MES_COULOMB_SHUFFLE = 0x4d45534553435331
const _MES_COULOMB_ANGLE = 0x4d45534553434131
const _MES_COULOMB_WEIGHT = 0x4d45535700000000
const _MESCoulombPhase = @NamedTuple{
    transfer::_MESBathPhase,
    pair_events::Int,
    triplets::Int,
    total_pair_events::Int,
    total_triplets::Int,
}
const _MESCrossCoulombPhase =
    @NamedTuple{pair_events::Int, total_pair_events::Int, transfer::NTuple{2,_MESBathPhase}}
const _MESCoulombWithCrossPhase = @NamedTuple{
    transfer::_MESBathPhase,
    pair_events::Int,
    triplets::Int,
    total_pair_events::Int,
    total_triplets::Int,
    cross::_MESCrossCoulombPhase,
}

struct _MetalESCoulombPopulation
    previous_transverse::NTuple{2,_MESF}
    pre_vx::_MESF
    candidate::NTuple{3,_MESF}
    transfer::NTuple{4,_MESF}
    keys::_MESI
    sorted::_MESI
    offsets::_MEST
end

struct _MetalESCoulomb
    phase::Union{_MESCoulombPhase,_MESCoulombWithCrossPhase}
    populations::Vector{Union{Nothing,_MetalESCoulombPopulation}}
    receipt::_MESSharedF
    counts::_MESFlag
end

_mes_coulomb_config(cfg) = get(cfg, :coulomb, nothing)
_mes_coulomb_cross(cfg) = get(cfg, :cross, nothing)
_mes_coulomb_stochastic(cfg) = get(cfg, :weight_policy, :equal) === :stochastic
_mes_coulomb_self_active(cfg, i) = !_mes_zero(cfg.gcdt[i])
_mes_coulomb_cross_active(::Nothing, i) = false
_mes_coulomb_cross_active(cross, i) = i in cross.species
_mes_coulomb_active(cfg, i) =
    _mes_coulomb_self_active(cfg, i) || _mes_coulomb_cross_active(_mes_coulomb_cross(cfg), i)

function _mes_coulomb_sort_backend()
    isdefined(Metal, :MPSGraphs) || return nothing
    mps = Metal.MPSGraphs
    isdefined(mps, :MPSGRAPH_VALID_SORT_TYPES) && UInt64 in mps.MPSGRAPH_VALID_SORT_TYPES ||
        return nothing
    if isdefined(mps, :sort!) && mps.sort! !== Base.sort!
        return :sort
    elseif isdefined(mps, :graph_sort!)
        return :graph_sort
    end
    return nothing
end

function _mes_coulomb_sort!(out, keys, backend)
    if backend === :sort
        Metal.MPSGraphs.supports(Metal.MPSGraphs.sort!, out, keys; dims = 1) || throw(
            ArgumentError("Metal electrostatic Coulomb cannot sort this resident UInt64 buffer"),
        )
        Metal.MPSGraphs.sort!(out, keys; dims = 1)
    elseif backend === :graph_sort
        Metal.MPSGraphs.graph_sort!(out, keys; dim = 1)
    else
        throw(
            ArgumentError("Metal electrostatic Coulomb requires resident MPSGraph UInt64 sorting"),
        )
    end
    return nothing
end

function _mes_coulomb_coefficient(value)
    value isa Real && _MES._stored_nonnegative(value) ||
        throw(ArgumentError("Metal electrostatic Coulomb gcoeff must be real and nonnegative"))
    return _mes_scalar(value, "Coulomb coefficient")
end

function _mes_coulomb_amount(coefficient, dt)
    _mes_zero(coefficient) && return 0.0f0
    Q = _MES._exact_rational
    value = _MES._from_exact(Float32, Q(coefficient) * Q(dt))
    _mes_supported(value) && value > 0.0f0 ||
        throw(ArgumentError("Metal electrostatic Coulomb coefficient times dt must stay normal"))
    return value
end

include("cross_coulomb.jl")

function _mes_coulomb_configuration(settings, dt, species)
    settings === nothing && return nothing
    required = (:gcoeff, :u_floor, :seed)
    settings isa NamedTuple &&
        all(k -> haskey(settings, k), required) &&
        all(k -> k in (required..., :cross, :weight_policy), keys(settings)) || throw(
        ArgumentError(
            "Metal electrostatic Coulomb requires gcoeff, u_floor and seed and accepts cross and weight_policy",
        ),
    )
    weight_policy = get(settings, :weight_policy, :equal)
    (weight_policy === :equal || weight_policy === :stochastic) || throw(
        ArgumentError("Metal electrostatic Coulomb weight_policy must be :equal or :stochastic"),
    )
    n = length(species)
    n <= _MES._COUNTER_CELL_MAX_SPECIES ||
        throw(ArgumentError("Metal electrostatic Coulomb supports up to 65535 species"))
    settings.seed isa Integer && !(settings.seed isa Bool) ||
        throw(ArgumentError("Metal electrostatic Coulomb seed must be an integer"))
    seed = _MES._nonnegative_uint64("Metal electrostatic Coulomb seed", settings.seed)
    settings.u_floor isa Real ||
        throw(ArgumentError("Metal electrostatic Coulomb speed floor must be real"))
    u_floor = _mes_scalar(settings.u_floor, "Coulomb speed floor")
    u_floor > 0.0f0 ||
        throw(ArgumentError("Metal electrostatic Coulomb speed floor must be positive"))
    coefficients = if settings.gcoeff isa Real
        gc = _mes_coulomb_coefficient(settings.gcoeff)
        ntuple(_ -> gc, n)
    else
        settings.gcoeff isa Tuple && length(settings.gcoeff) == n || throw(
            ArgumentError("Metal electrostatic Coulomb needs one coefficient per population"),
        )
        map(_mes_coulomb_coefficient, settings.gcoeff)
    end
    gcdt = map(gc -> _mes_coulomb_amount(gc, dt), coefficients)
    cross = _mes_coulomb_cross_configuration(get(settings, :cross, nothing), dt, species)
    (cross === nothing && all(_mes_zero, gcdt)) ||
        _mes_coulomb_sort_backend() !== nothing ||
        throw(
            ArgumentError("Metal electrostatic Coulomb requires resident MPSGraph UInt64 sorting"),
        )
    policy = if weight_policy === :stochastic
        :stochastic_weight_cell_takizuka_abe_seeded_triplets_v1
    else
        :equal_weight_cell_takizuka_abe_seeded_triplets_float32_v1
    end
    cfg = (
        policy = policy,
        cell_policy = :represented_closing_coordinate_dx_v1,
        arithmetic_policy = :scaled_variance_uint32_shuffle_native_float32_v1,
        coefficients = coefficients,
        gcdt = gcdt,
        u_floor = u_floor,
        seed = seed,
    )
    if weight_policy === :stochastic
        cfg = merge(cfg, (; weight_policy))
    end
    return cross === nothing ? cfg : merge(cfg, (; cross))
end

function _mes_zero_coulomb(epoch = zero(UInt64), cross = nothing)
    phase = (
        transfer = _mes_zero_bath(epoch),
        pair_events = 0,
        triplets = 0,
        total_pair_events = 0,
        total_triplets = 0,
    )
    return cross === nothing ? phase : merge(phase, (; cross = _mes_zero_cross_coulomb(epoch)))
end

function _mes_validate_coulomb_phase(cfg, phase, step)
    if cfg === nothing
        phase === nothing || throw(ArgumentError("unexpected Metal electrostatic Coulomb phase"))
        return nothing
    end
    _MES._counter_cell_word("Metal electrostatic Coulomb step", step, 0)
    cross = _mes_coulomb_cross(cfg)
    (cross === nothing ? phase isa _MESCoulombPhase : phase isa _MESCoulombWithCrossPhase) ||
        throw(ArgumentError("Metal electrostatic Coulomb phase layout differs"))
    k = phase.transfer
    _mes_coulomb_transfer_valid(k) ||
        throw(ArgumentError("Metal electrostatic Coulomb transfer history differs"))
    (; pair_events, triplets, total_pair_events, total_triplets) = phase
    0 <= triplets <= div(pair_events, 3) &&
        0 <= pair_events <= total_pair_events &&
        0 <= triplets <= total_triplets <= div(total_pair_events, 3) ||
        throw(ArgumentError("Metal electrostatic Coulomb event history differs"))
    if iszero(step) || all(_mes_zero, cfg.gcdt)
        isequal(k, _mes_zero_bath(k.epoch)) &&
            all(iszero, (pair_events, triplets, total_pair_events, total_triplets)) || throw(
            ArgumentError("Metal electrostatic Coulomb initial or inactive state must be empty"),
        )
    elseif step == 1
        isequal(k.previous_work, 0.0) &&
            isequal(k.previous_momentum, (0.0, 0.0, 0.0)) &&
            pair_events == total_pair_events &&
            triplets == total_triplets ||
            throw(ArgumentError("Metal electrostatic Coulomb first opening ledger must be zero"))
    end
    cross === nothing || _mes_validate_cross_coulomb(phase.cross, k.epoch, step)
    return nothing
end

function _mes_coulomb_transfer_valid(k)
    return all(isfinite, (k.previous_work, k.last_work, k.total_work)) &&
           all(isfinite, (k.previous_momentum..., k.last_momentum..., k.total_momentum...)) &&
           isequal(k.previous_work + k.last_work, k.total_work) &&
           isequal(map(+, k.previous_momentum, k.last_momentum), k.total_momentum)
end

_mes_new_coulomb(::Nothing, counts, cells, phase = nothing) = nothing
function _mes_new_coulomb(
    cfg,
    counts,
    cells,
    phase = _mes_zero_coulomb(zero(UInt64), _mes_coulomb_cross(cfg)),
)
    populations = Union{Nothing,_MetalESCoulombPopulation}[
        _mes_coulomb_active(cfg, i) ?
        _MetalESCoulombPopulation(
            ntuple(_ -> _mes_float(n), 2),
            _mes_float(n),
            ntuple(_ -> _mes_float(n), 3),
            ntuple(_ -> _mes_float(n), 4),
            _MESI(undef, n),
            _MESI(undef, n),
            _MEST(undef, n > 1 ? cells + 1 : 0),
        ) : nothing for (i, n) in enumerate(counts)
    ]
    receipt_size, counts_size = _mes_coulomb_receipt_sizes(cfg, length(counts))
    return _MetalESCoulomb(
        phase,
        populations,
        _MESSharedF(undef, receipt_size),
        _MESFlag(undef, counts_size),
    )
end

function _mes_coulomb_receipt_sizes(cfg, n)
    return _mes_coulomb_cross(cfg) === nothing ? (4n, 2n) : (4n + 8, 2n + 1)
end

_mes_coulomb_rows(pop::_MetalESCoulombPopulation) = (
    pop.previous_transverse...,
    pop.pre_vx,
    pop.candidate...,
    pop.transfer...,
    pop.keys,
    pop.sorted,
)
_mes_coulomb_arrays!(arrays, ::Nothing) = arrays
function _mes_coulomb_arrays!(arrays, coulomb::_MetalESCoulomb)
    push!(arrays, coulomb.receipt, coulomb.counts)
    for pop in coulomb.populations
        pop === nothing || append!(arrays, (_mes_coulomb_rows(pop)..., pop.offsets))
    end
    return arrays
end

function _mes_coulomb_storage(st, counts, bound)
    owner, source, cfg =
        "Metal electrostatic Coulomb", st.coulomb, _mes_coulomb_config(st.configuration)
    (source === nothing) == (cfg === nothing) ||
        throw(ArgumentError("$owner storage differs from its mode"))
    source === nothing && return nothing
    n = length(counts)
    length(source.populations) == n || throw(ArgumentError("$owner population count differs"))
    receipt, counts_size = _mes_coulomb_receipt_sizes(cfg, n)
    _mes_storage_leaf(source.receipt, receipt, st.device; owner)
    _mes_storage_leaf(source.counts, counts_size, st.device; owner)
    cells = only(st.configuration.n)
    for (i, pop) in enumerate(source.populations)
        (pop !== nothing) == _mes_coulomb_active(cfg, i) ||
            throw(ArgumentError("$owner active population differs"))
        pop === nothing && continue
        foreach(
            a -> _mes_storage_leaf(a, bound ? counts[i] : length(a), st.device; owner),
            _mes_coulomb_rows(pop),
        )
        _mes_storage_leaf(pop.offsets, counts[i] > 1 ? cells + 1 : 0, st.device; owner)
    end
    return nothing
end

function _mes_coulomb_weights!(flag, count, weights, require_equal)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            value = weights[p]
            _mes_supported(value) && value > 0.0f0 && (!require_equal || value == weights[1]) ||
                _mes_mark!(flag)
        end
    end
    return nothing
end

function _mes_coulomb_admit_weights!(st, source, species)
    source === nothing && return nothing
    cfg = _mes_coulomb_config(st.configuration)
    require_equal = !_mes_coulomb_stochastic(cfg)
    for (pop, ps) in zip(source.populations, species)
        pop === nothing ||
            _mes_launch!(st, _mes_coulomb_weights!, length(ps.weight), ps.weight, require_equal)
    end
    cross = _mes_coulomb_cross(cfg)
    require_equal && cross !== nothing && _mes_coulomb_admit_cross_weights!(st, species, cross)
    return nothing
end

function _mes_coulomb_seed!(source, species)
    source === nothing && return nothing
    for (pop, ps) in zip(source.populations, species)
        pop === nothing && continue
        copyto!(pop.pre_vx, ps.v[1])
        foreach(copyto!, pop.previous_transverse, (ps.v[2], ps.v[3]))
    end
    return nothing
end

@inline _mes_coulomb_cell(key::UInt64) = (key >> 32) % Int
@inline _mes_coulomb_row(key::UInt64) = Int(key % UInt32)

function _mes_coulomb_keys!(flag, count, keys, x, dx, cells)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds coordinate, valid = _mes_div(x[p], dx)
        if !valid || coordinate < 0.0f0
            _mes_mark!(flag)
            return nothing
        end
        cell = coordinate >= Float32(cells) ? cells : Int(_floor_int32(coordinate)) + 1
        @inbounds keys[p] = (UInt64(cell) << 32) | UInt64(p)
    end
    return nothing
end

function _mes_coulomb_sorted!(flag, count, sorted, keys, cells)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds key = sorted[p]
        row, cell = _mes_coulomb_row(key), _mes_coulomb_cell(key)
        @inbounds valid =
            1 <= row <= count &&
            1 <= cell <= cells &&
            keys[row] == key &&
            (p == 1 || sorted[p-1] < key)
        valid || _mes_mark!(flag)
    end
    return nothing
end

function _mes_coulomb_preserve_keys!(flag, count, keys, sorted)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds keys[p] = sorted[p]
    end
    return nothing
end

function _mes_coulomb_offsets!(flag, cells_with_end, offsets, sorted, rows)
    cell = _mes_index()
    if cell <= cells_with_end && !_mes_failed(flag)
        left, right = 1, rows + 1
        while left < right
            mid = left + (right - left) ÷ 2
            @inbounds smaller = _mes_coulomb_cell(sorted[mid]) < cell
            if smaller
                left = mid + 1
            else
                right = mid
            end
        end
        @inbounds offsets[cell] = UInt32(left)
    end
    return nothing
end

@inline function _mes_coulomb_shuffle_rows!(keys, first, stop, key, channel, cell, step)
    block = UInt32(0)
    for p = (stop-1):-1:(first+1)
        span = UInt32(p - first + 1)
        cutoff = mod(zero(UInt32) - span, span)
        while true
            word = _MES._philox4x32_10((block, channel, cell, step), key)[1]
            block == typemax(UInt32) && return false
            block += one(UInt32)
            if word >= cutoff
                j = first + Int(mod(word, span))
                @inbounds keys[p], keys[j] = keys[j], keys[p]
                break
            end
        end
    end
    return true
end

function _mes_coulomb_shuffle!(flag, cells, keys, offsets, counts, offset, key, channel, step)
    cell = _mes_index()
    if cell <= cells && !_mes_failed(flag)
        @inbounds first, stop = Int(offsets[cell]), Int(offsets[cell+1])
        rows = stop - first
        rows < 2 && return nothing
        if !_mes_coulomb_shuffle_rows!(keys, first, stop, key, channel, UInt32(cell), step)
            _mes_mark!(flag)
            return nothing
        end
        triplet = isodd(rows)
        events = triplet ? 3 + (rows - 3) ÷ 2 : rows ÷ 2
        Metal.atomic_fetch_add_explicit(pointer(counts, offset + 1), UInt32(events))
        triplet && Metal.atomic_fetch_add_explicit(pointer(counts, offset + 2), UInt32(1))
    end
    return nothing
end

@inline function _mes_coulomb_direction(g)
    magnitude = max(abs(g[1]), abs(g[2]), abs(g[3]))
    _mes_zero(magnitude) && return g, magnitude, true
    ratios = map(x -> _mes_div(x, magnitude), g)
    all(last, ratios) || return g, magnitude, false
    scaled = map(first, ratios)
    squares = map(x -> _mes_mul(x, x), scaled)
    all(last, squares) || return g, magnitude, false
    # At least one ratio is exactly ±1, and the squared sum is in [1, 3].
    norm = sqrt(first(squares[1]) + first(squares[2]) + first(squares[3]))
    speed, valid = _mes_mul(magnitude, norm)
    unit = map(x -> _mes_div(x, norm), scaled)
    return map(first, unit), speed, valid && all(last, unit)
end

@inline _mes_coulomb_rate_parts(amount::Float32) = _mes_bath_fraction(amount)
@inline _mes_coulomb_rate_parts(amount::Tuple{Float32,Int32}) = amount

@inline function _mes_coulomb_angle(amount, speed, half, key, channel, cell, step, event)
    rate, rate_power = _mes_coulomb_rate_parts(amount)
    velocity, velocity_power = _mes_bath_fraction(speed)
    mantissa = rate / (velocity * velocity * velocity)
    exponent = rate_power - Int32(3) * velocity_power - Int32(half)
    fraction, power = _mes_bath_fraction(mantissa)
    variance_power = exponent + power
    words = _MES._philox4x32_10((UInt32(event - 1), channel, cell, step), key)
    u, v = _mes_bath_uniform(words[1]), _mes_bath_uniform(words[2])
    azimuth = 2.0f0 * _mes_bath_uniform(words[3])
    if variance_power > Int32(1) || (variance_power == Int32(1) && fraction > 0.5f0)
        cosine = 2.0f0 * u - 1.0f0
        return cosine - 1.0f0, sqrt((1.0f0 - cosine) * (1.0f0 + cosine)), azimuth, true
    end
    draw = sqrt(-2.0f0 * log(u)) * cospi(2.0f0 * v)
    _mes_zero(draw) && return 0.0f0, 0.0f0, azimuth, true
    scale = sqrt(isodd(exponent) ? 2.0f0 * mantissa : mantissa)
    tangent, valid = _mes_bath_scale(scale * draw, fld(exponent, Int32(2)))
    valid || return 0.0f0, 0.0f0, azimuth, false
    if abs(tangent) <= 1.0f0
        square, oks = _mes_mul(tangent, tangent)
        longitudinal, okl = _mes_div(-2.0f0 * square, 1.0f0 + square)
        transverse, okt = _mes_div(2.0f0 * tangent, 1.0f0 + square)
        return longitudinal, transverse, azimuth, oks && okl && okt
    end
    reciprocal = 1.0f0 / tangent
    square = reciprocal * reciprocal
    return -2.0f0 / (1.0f0 + square), 2.0f0 * reciprocal / (1.0f0 + square), azimuth, true
end

@inline function _mes_coulomb_cross_component(a, b, c, d)
    left, okl = _mes_mul(a, b)
    right, okr = _mes_mul(c, d)
    value, ok = _mes_add(left, -right)
    return value, okl && okr && ok
end

@inline function _mes_coulomb_change(longitudinal, direction, polar, normal, azimuth, tangent)
    l, okl = _mes_mul(longitudinal, direction)
    p, okp = _mes_mul(polar, normal)
    a, oka = _mes_mul(azimuth, tangent)
    first_two, okf = _mes_add(l, p)
    change, okc = _mes_add(first_two, a)
    return change, okl && okp && oka && okf && okc
end

@inline function _mes_coulomb_rotation(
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
)
    zero_vector = (0.0f0, 0.0f0, 0.0f0)
    differences = map((x, y) -> _mes_add(x, -y), a, b)
    all(last, differences) || return 0.0f0, zero_vector, false
    direction, speed, valid = _mes_coulomb_direction(map(first, differences))
    valid || return 0.0f0, zero_vector, false
    _mes_zero(speed) && return 0.0f0, zero_vector, true
    longitudinal, transverse, azimuth, valid =
        _mes_coulomb_angle(amount, max(speed, floor_speed), half, key, channel, cell, step, event)
    valid || return 0.0f0, zero_vector, false
    _mes_zero(longitudinal) && _mes_zero(transverse) && return 0.0f0, zero_vector, true
    x, y, z = direction
    # The cross product with the least-aligned axis cannot vanish.
    normal =
        abs(x) <= abs(y) && abs(x) <= abs(z) ? (0.0f0, z, -y) :
        abs(y) <= abs(z) ? (-z, 0.0f0, x) : (y, -x, 0.0f0)
    perpendicular, _, valid = _mes_coulomb_direction(normal)
    valid || return 0.0f0, zero_vector, false
    px, py, pz = perpendicular
    tx, okx = _mes_coulomb_cross_component(y, pz, z, py)
    ty, oky = _mes_coulomb_cross_component(z, px, x, pz)
    tz, okz = _mes_coulomb_cross_component(x, py, y, px)
    polar, polar_ok = _mes_mul(transverse, cospi(azimuth))
    azim, oka = _mes_mul(transverse, sinpi(azimuth))
    okx && oky && okz && polar_ok && oka || return 0.0f0, zero_vector, false
    changes = map(direction, perpendicular, (tx, ty, tz)) do d, n, t
        _mes_coulomb_change(longitudinal, d, polar, n, azim, t)
    end
    return speed, map(first, changes), all(last, changes)
end

_mes_coulomb_weight_key(cfg, epoch, channel) =
    _mes_coulomb_stochastic(cfg) ?
    _MES._counter_weight_key(cfg.seed, _MES_COULOMB_WEIGHT, epoch, channel) : nothing

@inline _mes_coulomb_accepts(::Nothing, wa, wb, i, j, cell, step, event) = (true, true, true)

@inline function _mes_coulomb_accepts(key, wa, wb, i, j, cell, step, event)
    @inbounds return _MES._counter_weight_accepts(wa[i], wb[j], key, cell, step, UInt32(event))
end

@inline function _mes_coulomb_pair!(
    out,
    weights,
    i,
    j,
    amount,
    floor_speed,
    half,
    key,
    weight_key,
    channel,
    cell,
    step,
    event,
)
    @inbounds begin
        a = ntuple(d -> out[d][i], Val(3))
        b = ntuple(d -> out[d][j], Val(3))
    end
    speed, change, valid =
        _mes_coulomb_rotation(a, b, amount, floor_speed, half, key, channel, cell, step, event)
    valid || return false
    _mes_zero(speed) && return true
    use_a, use_b, valid =
        _mes_coulomb_accepts(weight_key, weights, weights, i, j, cell, step, event)
    valid || return false
    half_speed, valid = _mes_mul(speed, 0.5f0)
    valid || return false
    kicks = map(d -> _mes_mul(half_speed, d), change)
    all(last, kicks) || return false
    updates = map(a, b, kicks) do vp, vq, kick
        delta = first(kick)
        _mes_zero(delta) && return vp, vq, true
        nextp, okp = use_a ? _mes_add(vp, delta) : (vp, true)
        nextq, okq = use_b ? _mes_add(vq, -delta) : (vq, true)
        return nextp, nextq, okp && okq
    end
    all(last, updates) || return false
    @inbounds for d in eachindex(out)
        out[d][i], out[d][j] = updates[d][1], updates[d][2]
    end
    return true
end

function _mes_coulomb_scatter!(
    flag,
    count,
    out,
    weights,
    keys,
    offsets,
    amount,
    floor_speed,
    key,
    weight_key,
    channel,
    step,
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds cell = _mes_coulomb_cell(keys[p])
        @inbounds first, stop = Int(offsets[cell]), Int(offsets[cell+1])
        total = stop - first
        total < 2 && return nothing
        local_row = p - first
        device_cell = UInt32(cell)
        valid = true
        if isodd(total) && local_row < 3
            if iszero(local_row)
                @inbounds a, b, c = map(_mes_coulomb_row, (keys[p], keys[p+1], keys[p+2]))
                for (event, (i, j)) in enumerate(((a, b), (b, c), (c, a)))
                    valid = _mes_coulomb_pair!(
                        out,
                        weights,
                        i,
                        j,
                        amount,
                        floor_speed,
                        true,
                        key,
                        weight_key,
                        channel,
                        device_cell,
                        step,
                        event,
                    )
                    valid || break
                end
            end
        else
            prefix = isodd(total) ? 3 : 0
            remainder = local_row - prefix
            if iseven(remainder)
                @inbounds i, j = _mes_coulomb_row(keys[p]), _mes_coulomb_row(keys[p+1])
                event = prefix + remainder ÷ 2 + 1
                valid = _mes_coulomb_pair!(
                    out,
                    weights,
                    i,
                    j,
                    amount,
                    floor_speed,
                    false,
                    key,
                    weight_key,
                    channel,
                    device_cell,
                    step,
                    event,
                )
            end
        end
        valid || _mes_mark!(flag)
    end
    return nothing
end

function _mes_coulomb_transfer!(flag, count, transfer, before, after, weight, mass)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            a = ntuple(d -> before[d][p], Val(3))
            b = ntuple(d -> after[d][p], Val(3))
            delta, valid = _mes_coulomb_particle_transfer(a, b, weight[p], mass)
            if valid
                transfer[1][p], transfer[2][p], transfer[3][p], transfer[4][p] = delta
            else
                _mes_mark!(flag)
            end
        end
    end
    return nothing
end

@inline function _mes_coulomb_particle_transfer(a, b, weight, mass)
    fm, em = _mes_bath_fraction(mass)
    fw, ew = _mes_bath_fraction(weight)
    factor, power = fm * fw, em + ew
    work, okw = _mes_bath_energy(a, b, factor, power)
    p1, okx = _mes_bath_momentum(a[1], b[1], factor, power)
    p2, oky = _mes_bath_momentum(a[2], b[2], factor, power)
    p3, okz = _mes_bath_momentum(a[3], b[3], factor, power)
    return (work, p1, p2, p3), okw && okx && oky && okz
end

function _mes_coulomb_reduce!(st, rows, receipt, offset, transfer)
    stride = 1
    while stride < rows
        _mes_launch!(st, _mes_bath_pairs!, cld(rows, 2 * stride), transfer, stride, rows)
        stride *= 2
    end
    _mes_launch!(st, _mes_bath_receipt!, 4, receipt, offset, transfer)
    return nothing
end

_mes_coulomb_group(cfg, active_cross, i) =
    _mes_coulomb_self_active(cfg, i) || _mes_coulomb_cross_active(active_cross, i)

function _mes_coulomb_kernels!(st, source, species, counter_step, positions, opening, replay::Bool)
    cfg = _mes_coulomb_config(st.configuration)
    cross = _mes_coulomb_cross(cfg)
    active_cross = _mes_cross_present(cross, species) ? cross : nothing
    epoch = source.phase.transfer.epoch
    shuffle_key = _MES._counter_cell_key(cfg.seed, _MES_COULOMB_SHUFFLE, epoch)
    angle_key = _MES._counter_cell_key(cfg.seed, _MES_COULOMB_ANGLE, epoch)
    cells, dx = only(st.configuration.n), only(st.configuration.dx)
    fill!(source.receipt, 0.0f0)
    fill!(source.counts, UInt32(0))
    needs_sort = false
    for (i, (pop, ps, x, before)) in enumerate(zip(source.populations, species, positions, opening))
        pop === nothing && continue
        foreach(copyto!, pop.candidate, before)
        rows = length(ps.weight)
        if (rows > 1 && _mes_coulomb_group(cfg, active_cross, i)) ||
           (rows == 1 && _mes_coulomb_cross_active(active_cross, i))
            _mes_launch!(st, _mes_coulomb_keys!, rows, pop.keys, x, dx, cells)
            needs_sort |= rows > 1
        end
    end
    owner = "Metal electrostatic Coulomb"
    if needs_sort
        _mes_ready!(st, "closing positions and grouping keys"; owner)
        backend = _mes_coulomb_sort_backend()
        for (i, (pop, ps)) in enumerate(zip(source.populations, species))
            length(ps.weight) > 1 && _mes_coulomb_group(cfg, active_cross, i) || continue
            _mes_coulomb_sort!(pop.sorted, pop.keys, backend)
        end
        # This also waits for Metal 1.11's separate MPS command buffers.
        Metal.synchronize()
    end
    for (i, (pop, ps, before)) in enumerate(zip(source.populations, species, opening))
        pop === nothing && continue
        rows = length(ps.weight)
        if rows > 1 && _mes_coulomb_group(cfg, active_cross, i)
            _mes_launch!(st, _mes_coulomb_sorted!, rows, pop.sorted, pop.keys, cells)
            _mes_launch!(st, _mes_coulomb_offsets!, cells + 1, pop.offsets, pop.sorted, rows)
        end
        if rows > 1 && _mes_coulomb_self_active(cfg, i)
            if _mes_coulomb_cross_active(active_cross, i)
                # The row-key input can now hold the canonical order for the cross stage.
                _mes_launch!(st, _mes_coulomb_preserve_keys!, rows, pop.keys, pop.sorted)
            end
            channel = (UInt32(i) << 16) | UInt32(i)
            _mes_launch!(
                st,
                _mes_coulomb_shuffle!,
                cells,
                pop.sorted,
                pop.offsets,
                source.counts,
                2 * (i - 1),
                shuffle_key,
                channel,
                counter_step,
            )
            _mes_launch!(
                st,
                _mes_coulomb_scatter!,
                rows,
                pop.candidate,
                ps.weight,
                pop.sorted,
                pop.offsets,
                cfg.gcdt[i],
                cfg.u_floor,
                angle_key,
                _mes_coulomb_weight_key(cfg, epoch, channel),
                channel,
                counter_step,
            )
            _mes_launch!(
                st,
                _mes_coulomb_transfer!,
                rows,
                pop.transfer,
                before,
                pop.candidate,
                ps.weight,
                ps.m,
            )
            _mes_coulomb_reduce!(st, rows, source.receipt, 4 * (i - 1), pop.transfer)
        end
    end
    if active_cross !== nothing
        _mes_cross_coulomb_kernels!(st, source, species, cfg, active_cross, counter_step, epoch)
    end
    if replay
        for (pop, ps) in zip(source.populations, species)
            pop === nothing && continue
            for (stored, result) in zip(ps.v, pop.candidate)
                _mes_launch!(st, _mes_check_field_phase!, length(ps.weight), stored, result)
            end
        end
    end
    _mes_ready!(st, replay ? "source replay" : "velocity update or signed transfer"; owner)
    receipt, counts = Array(source.receipt), Array(source.counts)
    totals = ntuple(Val(4)) do k
        total = 0.0
        for i in eachindex(species)
            total += Float64(receipt[4*(i-1)+k])
        end
        return total
    end
    pair_events, triplets = 0, 0
    for (i, ps) in enumerate(species)
        pairs, odd = Int(counts[2*i-1]), Int(counts[2*i])
        n = _mes_coulomb_self_active(cfg, i) ? length(ps.weight) : 0
        0 <= pairs <= n && 0 <= odd <= div(pairs, 3) ||
            throw(ArgumentError("$owner device count exceeds its disjoint pairing bound"))
        pair_events = Base.checked_add(pair_events, pairs)
        triplets = Base.checked_add(triplets, odd)
    end
    changes =
        cross === nothing ? nothing : _mes_cross_coulomb_receipt(cross, species, receipt, counts)
    return first(totals), Base.tail(totals), pair_events, triplets, changes
end

_mes_advance_coulomb(st, species, step, ::Nothing) = nothing
function _mes_advance_coulomb(st, species, step, source::_MetalESCoulomb)
    counter_step = _MES._counter_cell_word("Metal electrostatic Coulomb step", step, 1)
    positions = (w.x for w in st.motion)
    opening = ((w.vx, ps.v[2], ps.v[3]) for (w, ps) in zip(st.motion, species))
    work, momentum, pair_events, triplets, changes =
        _mes_coulomb_kernels!(st, source, species, counter_step, positions, opening, false)
    old = source.phase
    ledger = old.transfer
    phase = (
        transfer = _mes_bath_phase(
            ledger.epoch,
            ledger.total_work,
            ledger.total_momentum,
            work,
            momentum,
        ),
        pair_events = pair_events,
        triplets = triplets,
        total_pair_events = Base.checked_add(old.total_pair_events, pair_events),
        total_triplets = Base.checked_add(old.total_triplets, triplets),
    )
    if changes !== nothing
        phase = merge(phase, (; cross = _mes_advance_cross_coulomb(old.cross, changes)))
    end
    _mes_validate_coulomb_phase(_mes_coulomb_config(st.configuration), phase, step)
    populations = Union{Nothing,_MetalESCoulombPopulation}[
        pop === nothing ? nothing :
        _MetalESCoulombPopulation(
            (before[2], before[3]),
            before[1],
            (pop.pre_vx, pop.previous_transverse...),
            pop.transfer,
            pop.keys,
            pop.sorted,
            pop.offsets,
        ) for (pop, before) in zip(source.populations, opening)
    ]
    return _MetalESCoulomb(phase, populations, source.receipt, source.counts)
end

function _mes_finish_velocity(ps, w, source::_MetalESCoulomb, i)
    population = source.populations[i]
    return population === nothing ? _mes_finish_velocity(ps, w, nothing, i) : population.candidate
end
