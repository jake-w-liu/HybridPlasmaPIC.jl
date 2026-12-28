const _CESPhotoRecord = Tuple{Float64,UInt64}
const _CESPhotoRecords = CUDA.CuArray{_CESPhotoRecord,1,CUDA.DeviceMemory}
const _CES_PHOTO_KEYS =
    (:hazard, :capacity, :weight, :photon_energy, :binding_energy, :seed, :birth_limit, :tag)

struct _CESPhotoStock
    lifetimes::_CESPhotoRecords
    counts::_CHStatus
end

_ces_photo_config(cfg) = get(cfg, :photoionization, nothing)
function _ces_growth_config(cfg)
    photo = _ces_photo_config(cfg)
    return photo === nothing ? _ces_pair_supply(cfg) : photo
end

function _ces_photo_speeds(species, excess)
    iszero(excess) && return (0.0, 0.0)
    Q = _CH._exact_rational
    masses = map(ps -> Q(ps.m), (species[1], species[2]))
    reduced = prod(masses) / sum(masses)
    momentum = _CH._scaled_positive_rational_root(Float64, 2 * reduced * excess, RoundDown)
    speeds = map(masses) do m
        target = momentum / m
        speed = _CH._from_exact(Float64, target)
        isfinite(speed) || throw(
            ArgumentError("CUDA electrostatic photoionization recoil exceeds native range"),
        )
        Q(speed) > target && (speed = prevfloat(speed))
        _ch_positive("photoionization recoil speed", speed)
    end
    sum(i -> masses[i] * Q(speeds[i])^2 / 2, 1:2) <= excess || throw(
        ArgumentError("CUDA electrostatic photoionization recoil exceeds photon excess energy"),
    )
    return speeds
end

function _ces_photo_configuration(settings, species, counts)
    settings === nothing && return nothing
    settings isa NamedTuple &&
        all(k -> k in _CES_PHOTO_KEYS, keys(settings)) &&
        all(
            k -> haskey(settings, k),
            (:hazard, :capacity, :weight, :photon_energy, :binding_energy),
        ) || throw(
        ArgumentError(
            "CUDA electrostatic photoionization needs hazard, capacity, weight, photon_energy and binding_energy",
        ),
    )
    length(species) == 2 && species[1].q < 0 && species[2].q == -species[1].q || throw(
        ArgumentError(
            "CUDA electrostatic photoionization needs equal opposite charges in negative/positive order",
        ),
    )
    all(
        k -> getproperty(settings, k) isa Real,
        (:hazard, :weight, :photon_energy, :binding_energy),
    ) || throw(ArgumentError("CUDA electrostatic photoionization scalar inputs must be real"))
    hazard = _ces_signed(settings.hazard, "photoionization hazard")
    hazard >= 0 ||
        throw(ArgumentError("CUDA electrostatic photoionization hazard must be nonnegative"))
    weight =
        _ch_positive("neutral marker weight", _ces_signed(settings.weight, "neutral marker weight"))
    photon = _ch_positive("photon energy", _ces_signed(settings.photon_energy, "photon energy"))
    binding = _ch_positive("binding energy", _ces_signed(settings.binding_energy, "binding energy"))
    settings.photon_energy >= settings.binding_energy && photon >= binding || throw(
        ArgumentError("CUDA electrostatic photoionization photon must reach the binding threshold"),
    )
    settings.photon_energy > settings.binding_energy &&
        photon == binding &&
        throw(ArgumentError("CUDA electrostatic photoionization excess is lost in Float64"))
    capacity =
        _CH._paired_empic_integer(settings.capacity, "CUDA electrostatic neutral capacity", Int)
    limit = _CH._paired_empic_integer(
        get(settings, :birth_limit, capacity),
        "CUDA electrostatic reaction birth limit",
        Int,
    )
    seed =
        _CH._paired_empic_integer(get(settings, :seed, 0), "CUDA electrostatic photon seed", UInt64)
    tag = _CH._paired_empic_integer(
        get(settings, :tag, 0),
        "CUDA electrostatic photoionization tag",
        UInt32,
    )
    _ces_pair_capacity(capacity, Tuple(counts))
    Q = _CH._exact_rational
    return (
        hazard = hazard,
        capacity = capacity,
        weight = weight,
        seed = seed,
        photon_energy = photon,
        binding_energy = binding,
        speeds = _ces_photo_speeds(species, Q(photon) - Q(binding)),
        birth_limit = limit,
        tag = tag,
        namespace = :shared_neutral_ordinal,
        clock = :represented_verlet_boundary,
        optical_policy = :philox_open52_log_sorted_exact_depth,
        recoil_policy = :stationary_cold_neutral_six_axis_quadrature,
    )
end

_ces_photo_key(cfg) = (cfg.seed % UInt32, (cfg.seed >> 32) % UInt32)

@inline function _ces_photo_optical_depth(slot::UInt64, key)
    words = _CH._philox4x32_10((slot % UInt32, (slot >> 32) % UInt32, 0x00000000, 0x50484f54), key)
    word = (UInt64(words[1]) << 32) | UInt64(words[2])
    # A 52-bit midpoint uniform is strictly between zero and one after RN.
    uniform = (Float64(word >> 12) + 0.5) * 0x1p-52
    return -log(uniform)
end

@inline _ces_photo_order(a, b) = a[1] < b[1] || (a[1] == b[1] && a[2] < b[2])

function _ces_photo_lifetimes!(status, records, key, count)
    p = _ch_index()
    if p <= count
        slot = UInt64(p)
        depth = _ces_photo_optical_depth(slot, key)
        _ch_supported(depth) && depth >= 0x1p-54 || _ch_flag!(status, 4, p, 0)
        @inbounds records[p] = (depth, slot)
    end
    return nothing
end

function _ces_photo_sorted!(status, records, count)
    p = _ch_index()
    if 1 < p <= count
        @inbounds _ces_photo_order(records[p-1], records[p]) || _ch_flag!(status, 4, p, 0)
    end
    return nothing
end

function _ces_photo_new_stock(st, cfg)
    cfg === nothing && return nothing
    records = _CESPhotoRecords(undef, cfg.capacity)
    if cfg.capacity > 0
        _ch_launch!(
            st,
            "photoionization optical lifetimes",
            _ces_photo_lifetimes!,
            cfg.capacity,
            records,
            _ces_photo_key(cfg),
        )
        if cfg.capacity > 1
            sort!(records; lt = _ces_photo_order)
            _ch_launch!(
                st,
                "ordered photoionization lifetimes",
                _ces_photo_sorted!,
                cfg.capacity,
                records,
            )
        end
    end
    return _CESPhotoStock(records, _CHStatus(undef, 2))
end

@inline function _ces_photo_expired(depth, hazard, time)
    rounded = CUDA.mul_rn(hazard, time)
    # RN preserves comparisons to a represented depth unless they tie. A
    # checked midpoint lifetime exceeds 2^-54, so the fused residual at a tie
    # cannot lose the sign of the exact product's least significant bit.
    return rounded == depth ? CUDA.fma_rn(hazard, time, -depth) >= 0.0 : rounded > depth
end

@inline function _ces_photo_count(records, hazard, time)
    lo, hi = 1, length(records) + 1
    while lo < hi
        mid = (lo + hi) >>> 1
        @inbounds depth = records[mid][1]
        if _ces_photo_expired(depth, hazard, time)
            lo = mid + 1
        else
            hi = mid
        end
    end
    return lo - 1
end

function _ces_photo_counts!(status, out, records, hazard, opening, closing, count)
    if _ch_index() == 1
        @inbounds out[1] = _ces_photo_count(records, hazard, opening)
        @inbounds out[2] = _ces_photo_count(records, hazard, closing)
    end
    return nothing
end

function _ces_photo_counts(st, stock, cfg, opening, closing)
    _ch_launch!(
        st,
        "photoionization expired neutral prefixes",
        _ces_photo_counts!,
        1,
        stock.counts,
        stock.lifetimes,
        cfg.hazard,
        Float64(opening),
        Float64(closing),
    )
    return Tuple(Array(stock.counts))
end

function _ces_photo_phase(cfg, phase, time, step, dt, counts)
    phase isa _CESPairPhase ||
        throw(ArgumentError("CUDA electrostatic photoionization phase has an invalid layout"))
    _ces_pair_capacity(cfg.capacity, phase.initial_counts)
    _ces_pair_check_namespace(phase.initial_max_id, cfg.capacity)
    0 <= phase.born <= cfg.capacity &&
        0 <= phase.last_born <= min(cfg.birth_limit, phase.born) &&
        all(s -> counts[s] == phase.initial_counts[s] + phase.born, 1:2) ||
        throw(ArgumentError("CUDA electrostatic photoionization inventory differs from its phase"))
    if iszero(step)
        iszero(phase.born) && isequal(phase.last_opening, 0.0) || throw(
            ArgumentError("CUDA electrostatic initial neutral reservoir contains ionizations"),
        )
    else
        isequal(phase.last_opening, Float64(_CH._fixed_step_replayed_time(dt, step - 1))) &&
            phase.last_opening < time &&
            isequal(typeof(dt)(phase.last_opening) + dt, time) || throw(
            ArgumentError(
                "CUDA electrostatic photoionization interval differs from the accepted clock",
            ),
        )
    end
    return nothing
end

function _ces_photo_proposal(st, time)
    phase, stock = st.pair_supply, st.photo_stock
    cfg = _ces_photo_config(st.configuration)
    opening, born = _ces_photo_counts(st, stock, cfg, st.time, time)
    added = born - opening
    opening == phase.born && 0 <= added <= cfg.birth_limit || throw(
        ArgumentError(
            "CUDA electrostatic photoionization prefix or closing batch violates admission",
        ),
    )
    return merge(phase, (born = born, last_born = added, last_opening = Float64(st.time)))
end

@inline function _ces_photo_direction(slot::UInt64, key)
    attempt = UInt32(0)
    while true
        words = _CH._philox4x32_10((slot % UInt32, (slot >> 32) % UInt32, attempt, 0x5245434f), key)
        axis = words[1] & 0x00000003
        axis < 0x00000003 && return (Int(axis) + 1, isodd(words[2]) ? -1 : 1)
        attempt == typemax(UInt32) && return 0, 0
        attempt += one(UInt32)
    end
end

@inline function _ces_photo_recoil(slot, key, speeds)
    zero_velocity = (0.0, 0.0, 0.0)
    iszero(speeds[1]) && return zero_velocity, zero_velocity, true
    axis, sign = _ces_photo_direction(slot, key)
    axis == 0 && return zero_velocity, zero_velocity, false
    negative = ntuple(d -> d == axis ? sign * speeds[1] : 0.0, 3)
    positive = ntuple(d -> d == axis ? -sign * speeds[2] : 0.0, 3)
    return negative, positive, true
end

function _ces_photo_births!(
    status,
    negative,
    positive,
    opening,
    records,
    prior,
    origin,
    key,
    weight,
    speeds,
    tag,
    L,
    dx,
    n,
    shape,
    mode,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds slot = records[prior+p][2]
        id = _ces_pair_id(origin, slot, 1)
        position, represented = _ces_pair_position(slot, key, L)
        _, valid = _ces_stencil(shape, position, L, dx, n)
        left_v, right_v, sampled = _ces_photo_recoil(slot, key, speeds)
        if !(represented && 0 <= position < L && valid && sampled)
            _ch_flag!(status, 4, p, 2)
            return nothing
        end
        left =
            _ces_pair_birth_row!(negative, opening[1] + p, position, left_v, weight, id, tag, mode)
        right = _ces_pair_birth_row!(
            positive,
            opening[2] + p,
            position,
            right_v,
            weight,
            id + one(UInt64),
            tag,
            mode,
        )
        left && right || _ch_flag!(status, 4, p, 3)
    end
    return nothing
end

function _ces_photo_apply!(st, binding, phase, opening, stock, mode)
    iszero(phase.last_born) && return nothing
    cfg = _ces_photo_config(st.configuration)
    _ch_launch!(
        st,
        "photoionization endpoint recoil",
        _ces_photo_births!,
        phase.last_born,
        binding[1],
        binding[2],
        opening,
        stock.lifetimes,
        phase.born - phase.last_born,
        phase.initial_max_id,
        _ces_photo_key(cfg),
        cfg.weight,
        cfg.speeds,
        cfg.tag,
        only(st.g.L),
        only(st.g.dx),
        only(st.g.n),
        st.shape,
        mode,
    )
    return nothing
end

function _ces_photo_check_lifetimes!(status, actual, stored, count)
    p = _ch_index()
    if p <= count
        @inbounds isequal(actual[p], stored[p]) || _ch_flag!(status, 4, p, 0)
    end
    return nothing
end

function _ces_restore_photo_stock(st, snapshot, saved)
    cfg = _ces_photo_config(st.configuration)
    stock = _ces_photo_new_stock(st, cfg)
    _ch_launch!(
        st,
        "photoionization optical lifetime replay",
        _ces_photo_check_lifetimes!,
        cfg.capacity,
        stock.lifetimes,
        _ch_device_vector(snapshot.lifetimes),
    )
    old, born = _ces_photo_counts(st, stock, cfg, snapshot.phase.last_opening, saved.time)
    born == snapshot.phase.born && born - old == snapshot.phase.last_born || throw(
        ArgumentError(
            "CUDA electrostatic photoionization checkpoint clock differs from lifetime replay",
        ),
    )
    return stock
end

function _ces_photo_transfer(cfg, species, lifetimes, slots)
    Q = _CH._exact_rational
    count = length(slots)
    w = Q(cfg.weight)
    masses = map(ps -> Q(ps.m), (species[1], species[2]))
    speeds = map(Q, cfg.speeds)
    kinetic = w * sum(masses .* (speeds .^ 2)) / 2
    imbalance = w * (masses[1] * speeds[1] - masses[2] * speeds[2])
    direction = zeros(Int, 3)
    key = _ces_photo_key(cfg)
    if !iszero(imbalance)
        for i in slots
            axis, sign = _ces_photo_direction(lifetimes[i][2], key)
            axis > 0 ||
                throw(ArgumentError("CUDA electrostatic photoionization recoil counter exhausted"))
            direction[axis] += sign
        end
    end
    number = w * count
    absorbed = Q(cfg.photon_energy) * number
    binding = Q(cfg.binding_energy) * number
    return (
        neutral_number_removed = number,
        neutral_mass_removed = number * sum(masses),
        neutral_kinetic_removed = zero(kinetic),
        photons_absorbed = number,
        photon_energy_absorbed = absorbed,
        binding_energy = binding,
        kinetic_energy = kinetic * count,
        recoil_energy_rounding = absorbed - binding - kinetic * count,
        recoil_momentum_rounding = ntuple(i -> imbalance * direction[i], 3),
    )
end
