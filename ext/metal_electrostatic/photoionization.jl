const _MES_PHOTO_KEYS =
    (:hazard, :capacity, :weight, :photon_energy, :binding_energy, :seed, :birth_limit, :tag)

struct _MESPhotoStock
    lifetimes::_MESI
    counts::_MESFlag
end

_mes_photo_config(cfg) = get(cfg, :photoionization, nothing)
function _mes_growth_config(cfg)
    photo = _mes_photo_config(cfg)
    return photo === nothing ? _mes_pair_config(cfg) : photo
end

function _mes_photo_speeds(species, excess)
    iszero(excess) && return (0.0f0, 0.0f0)
    Q = _MES._exact_rational
    masses = (Q(species[1].m), Q(species[2].m))
    momentum_squared = 2 * (prod(masses) / sum(masses)) * excess
    max_speed_squared = Q(floatmax(Float32))^2
    speeds = map(masses) do mass
        squared = momentum_squared / mass^2
        squared <= max_speed_squared || throw(
            ArgumentError("Metal electrostatic photoionization recoil speed exceeds Float32 range"),
        )
        speed = _MES._sqrt_from_exact(Float32, squared, Int128(0), RoundDown, false)
        _mes_supported(speed) && speed > 0.0f0 || throw(
            ArgumentError(
                "Metal electrostatic photoionization recoil speed must stay positive normal Float32",
            ),
        )
        return speed
    end
    sum(i -> masses[i] * Q(speeds[i])^2 / 2, 1:2) <= excess || throw(
        ArgumentError("Metal electrostatic photoionization recoil exceeds photon excess energy"),
    )
    return speeds
end

function _mes_photo_configuration(settings, species, counts)
    settings === nothing && return nothing
    settings isa NamedTuple &&
        all(k -> k in _MES_PHOTO_KEYS, keys(settings)) &&
        all(
            k -> haskey(settings, k),
            (:hazard, :capacity, :weight, :photon_energy, :binding_energy),
        ) || throw(
        ArgumentError(
            "Metal photoionization requires hazard, capacity, weight, photon_energy and binding_energy",
        ),
    )
    length(species) == 2 && species[1].q < 0.0f0 && species[2].q == -species[1].q || throw(
        ArgumentError(
            "Metal photoionization requires equal opposite charges in negative/positive order",
        ),
    )
    all(
        k -> getproperty(settings, k) isa Real,
        (:hazard, :weight, :photon_energy, :binding_energy),
    ) || throw(ArgumentError("Metal photoionization scalar inputs must be real"))
    hazard = _mes_scalar(settings.hazard, "photoionization hazard")
    weight = _mes_scalar(settings.weight, "neutral marker weight")
    photon = _mes_scalar(settings.photon_energy, "photon energy")
    binding = _mes_scalar(settings.binding_energy, "binding energy")
    settings.hazard >= 0 &&
        hazard >= 0.0f0 &&
        weight > 0.0f0 &&
        binding > 0.0f0 &&
        settings.photon_energy >= settings.binding_energy &&
        photon >= binding || throw(
        ArgumentError(
            "Metal photoionization requires nonnegative hazard, positive weight and a photon at or above the positive binding threshold",
        ),
    )
    settings.photon_energy > settings.binding_energy &&
        photon == binding &&
        throw(ArgumentError("Metal photoionization excess energy is lost in Float32"))
    capacity = _MES._paired_empic_integer(settings.capacity, "Metal neutral marker capacity", Int)
    limit = _MES._paired_empic_integer(
        get(settings, :birth_limit, capacity),
        "Metal reaction birth limit",
        Int,
    )
    seed = _MES._paired_empic_integer(get(settings, :seed, 0), "Metal photon seed", UInt64)
    tag = _MES._paired_empic_integer(get(settings, :tag, 0), "Metal photoionization tag", UInt32)
    _mes_pair_capacity(capacity, Tuple(counts))
    max(capacity, sum(counts)) <= 1 ||
        _mes_coulomb_sort_backend() !== nothing ||
        throw(ArgumentError("Metal photoionization requires resident MPSGraph UInt64 sorting"))
    Q = _MES._exact_rational
    return (
        hazard = hazard,
        capacity = capacity,
        weight = weight,
        seed = seed,
        photon_energy = photon,
        binding_energy = binding,
        speeds = _mes_photo_speeds(species, Q(photon) - Q(binding)),
        birth_limit = limit,
        tag = tag,
        namespace = :shared_neutral_ordinal,
        clock = :represented_verlet_boundary,
        optical_policy = :philox_open23_packed_log_exact_binary_depth,
        recoil_policy = :stationary_cold_neutral_six_axis_quadrature,
        deposition = :omit_coincident_charge_and_identical_path_impulse,
    )
end

_mes_photo_key(cfg) = (cfg.seed % UInt32, (cfg.seed >> 32) % UInt32)
@inline _mes_photo_slot(record) = record % UInt32
@inline _mes_photo_depth_bits(record) = (record >> 32) % UInt32
@inline _mes_photo_depth(record) = reinterpret(Float32, _mes_photo_depth_bits(record))

function _mes_photo_lifetimes!(flag, count, lifetimes, key)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        slot = UInt32(p)
        words = _MES._philox4x32_10((slot, 0x00000000, 0x00000000, 0x50484f54), key)
        # The open 23-bit midpoint grid lies in [2^-24, 1-2^-24].
        unit = (Float32(words[1] >> 9) + 0.5f0) * 1.1920928955078125f-7
        depth = -log(unit)
        _mes_supported(depth) && depth > 0.0f0 || _mes_mark!(flag)
        @inbounds lifetimes[p] = (UInt64(reinterpret(UInt32, depth)) << 32) | UInt64(slot)
    end
    return nothing
end

function _mes_photo_sorted!(flag, count, ordered, original)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            record = ordered[p]
            slot = Int(_mes_photo_slot(record))
            1 <= slot <= count && original[slot] == record && (p == 1 || ordered[p-1] < record) ||
                _mes_mark!(flag)
        end
    end
    return nothing
end

function _mes_photo_stock(st, cfg)
    cfg === nothing && return nothing
    original = _MESI(undef, cfg.capacity)
    if cfg.capacity == 0
        return _MESPhotoStock(original, _MESFlag(undef, 2))
    end
    _mes_launch!(st, _mes_photo_lifetimes!, cfg.capacity, original, _mes_photo_key(cfg))
    _mes_ready!(st, "photoionization optical lifetimes")
    records = if cfg.capacity == 1
        original
    else
        out = _MESI(undef, cfg.capacity)
        _mes_coulomb_sort!(out, original, _mes_coulomb_sort_backend())
        Metal.synchronize()
        _mes_launch!(st, _mes_photo_sorted!, cfg.capacity, out, original)
        _mes_ready!(st, "ordered photoionization lifetimes")
        out
    end
    return _MESPhotoStock(records, _MESFlag(undef, 2))
end

@inline _mes_photo_exponent(bits) = Int32((bits >> 23) & 0x000000ff)
@inline _mes_photo_significand(bits) = UInt64((bits & 0x007fffff) | 0x00800000)

@inline function _mes_photo_expired(record, hazard, time)
    (_mes_zero(hazard) || _mes_zero(time)) && return false
    a, b, d = reinterpret(UInt32, hazard), reinterpret(UInt32, time), _mes_photo_depth_bits(record)
    # Every input is a positive normal. If bits store exponent e, the
    # value is its 24-bit significand times 2^(e-150). Both products fit
    # in at most 48 bits wherever the exponents allow them to overlap.
    shift = _mes_photo_exponent(d) - _mes_photo_exponent(a) - _mes_photo_exponent(b) + Int32(150)
    shift <= 0 && return true
    shift > 24 && return false
    return _mes_photo_significand(a) * _mes_photo_significand(b) >=
           (_mes_photo_significand(d) << shift)
end

@inline function _mes_photo_count(records, hazard, time)
    lo, hi = 1, length(records) + 1
    while lo < hi
        mid = (lo + hi) >>> 1
        @inbounds expired = _mes_photo_expired(records[mid], hazard, time)
        if expired
            lo = mid + 1
        else
            hi = mid
        end
    end
    return lo - 1
end

function _mes_photo_counts!(flag, count, out, records, hazard, opening, closing)
    if _mes_index() == 1 && !_mes_failed(flag)
        @inbounds out[1] = UInt32(_mes_photo_count(records, hazard, opening))
        @inbounds out[2] = UInt32(_mes_photo_count(records, hazard, closing))
    end
    return nothing
end

function _mes_photo_counts(st, stock, cfg, opening, closing)
    _mes_launch!(
        st,
        _mes_photo_counts!,
        1,
        stock.counts,
        stock.lifetimes,
        cfg.hazard,
        opening,
        closing,
    )
    _mes_ready!(st, "photoionization expired neutral prefixes")
    a, b = Array(stock.counts)
    return Int(a), Int(b)
end

function _mes_photo_phase(cfg, phase, time, step, dt, counts)
    phase isa _MESPairPhase || throw(ArgumentError("Metal photoionization phase layout differs"))
    _mes_pair_capacity(cfg.capacity, phase.initial_counts)
    _mes_pair_namespace(phase.initial_max_id, cfg.capacity)
    0 <= phase.born <= cfg.capacity &&
        0 <= phase.last_born <= min(cfg.birth_limit, phase.born) &&
        all(i -> counts[i] == phase.initial_counts[i] + phase.born, 1:2) ||
        throw(ArgumentError("Metal photoionization counts differ from the accepted phase"))
    opening = phase.last_opening
    if step == 0
        iszero(phase.born) && isequal(opening, 0.0f0) ||
            throw(ArgumentError("Metal unstepped photoionization contains ionizations"))
    else
        isequal(opening, _MES._fixed_step_replayed_time(dt, step - 1)) &&
            opening < time &&
            isequal(opening + dt, time) ||
            throw(ArgumentError("Metal photoionization interval differs from the accepted clock"))
    end
    return nothing
end

function _mes_photo_proposal(st, time)
    cfg = _mes_photo_config(st.configuration)
    phase = st.pair_supply
    before, born = _mes_photo_counts(st, st.photo_stock, cfg, st.time, time)
    batch = born - before
    before == phase.born && 0 <= batch <= cfg.birth_limit ||
        throw(ArgumentError("Metal photoionization prefix or closing batch exceeds admission"))
    return merge(phase, (born = born, last_born = batch, last_opening = st.time))
end

@inline function _mes_photo_direction(slot::UInt32, key)
    attempt = UInt32(0)
    while true
        words = _MES._philox4x32_10((slot, 0x00000000, attempt, 0x5245434f), key)
        axis = words[1] & 0x00000003
        axis < 0x00000003 && return (Int(axis) + 1, isodd(words[2]) ? -1 : 1)
        attempt == typemax(UInt32) && return 0, 0
        attempt += one(UInt32)
    end
end

@inline function _mes_photo_recoil(slot, key, speeds)
    zero_velocity = (0.0f0, 0.0f0, 0.0f0)
    iszero(speeds[1]) && return zero_velocity, zero_velocity, true
    axis, sign = _mes_photo_direction(slot, key)
    axis == 0 && return zero_velocity, zero_velocity, false
    vn = sign > 0 ? speeds[1] : -speeds[1]
    vp = sign > 0 ? -speeds[2] : speeds[2]
    left = ntuple(d -> d == axis ? vn : 0.0f0, Val(3))
    right = ntuple(d -> d == axis ? vp : 0.0f0, Val(3))
    return left, right, true
end

function _mes_photo_births!(
    flag,
    count,
    left,
    right,
    previous,
    opening,
    records,
    offset,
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
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds slot = _mes_photo_slot(records[offset+p])
        id = _mes_pair_id(origin, slot, 1)
        x, resolved = _mes_pair_position(UInt64(slot), key, L)
        vn, vp, direction = _mes_photo_recoil(slot, key, speeds)
        if !(resolved && 0.0f0 <= x < L && _mes_pair_located(shape, x, dx, n) && direction)
            _mes_mark!(flag)
            return nothing
        end
        ok1 = _mes_pair_birth_row!(left, previous[1], opening[1] + p, x, vn, weight, id, tag, mode)
        ok2 = _mes_pair_birth_row!(
            right,
            previous[2],
            opening[2] + p,
            x,
            vp,
            weight,
            id + one(UInt64),
            tag,
            mode,
        )
        ok1 && ok2 || _mes_mark!(flag)
    end
    return nothing
end

function _mes_photo_apply!(st, binding, previous, phase, opening, stock, mode)
    iszero(phase.last_born) && return nothing
    cfg, policy = st.configuration, _mes_photo_config(st.configuration)
    _mes_launch!(
        st,
        _mes_photo_births!,
        phase.last_born,
        binding[1],
        binding[2],
        Tuple(previous),
        opening,
        stock.lifetimes,
        phase.born - phase.last_born,
        phase.initial_max_id,
        _mes_photo_key(policy),
        policy.weight,
        policy.speeds,
        policy.tag,
        only(cfg.L),
        only(cfg.dx),
        only(cfg.n),
        st.shape,
        mode,
    )
    return nothing
end

function _mes_photo_check_lifetimes!(flag, count, actual, saved)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds actual[p] == saved[p] || _mes_mark!(flag)
    end
    return nothing
end

function _mes_restore_photo_stock(st, s, photo)
    cfg = _mes_photo_config(st.configuration)
    stock = _mes_photo_stock(st, cfg)
    witness = _mes_upload(photo.lifetimes)
    _mes_launch!(st, _mes_photo_check_lifetimes!, cfg.capacity, stock.lifetimes, witness)
    _mes_ready!(st, "photoionization optical lifetime replay")
    old, born = _mes_photo_counts(st, stock, cfg, photo.phase.last_opening, s.time)
    born == photo.phase.born && born - old == photo.phase.last_born ||
        throw(ArgumentError("Metal photoionization checkpoint clock differs from lifetime replay"))
    return stock
end

function _mes_photo_transfer(cfg, species, lifetimes, rows)
    Q = _MES._exact_rational
    count = length(rows)
    weight = Q(cfg.weight)
    number = weight * count
    masses = (Q(species[1].m), Q(species[2].m))
    speeds = map(Q, cfg.speeds)
    kinetic = number * sum(i -> masses[i] * speeds[i]^2, 1:2) / 2
    imbalance = weight * (masses[1] * speeds[1] - masses[2] * speeds[2])
    directions = zeros(Int, 3)
    if !iszero(imbalance)
        key = _mes_photo_key(cfg)
        for i in rows
            axis, sign = _mes_photo_direction(_mes_photo_slot(lifetimes[i]), key)
            axis > 0 || throw(ArgumentError("Metal photoionization recoil counter exhausted"))
            directions[axis] += sign
        end
    end
    photon = number * Q(cfg.photon_energy)
    binding = number * Q(cfg.binding_energy)
    return (
        neutral_number_removed = number,
        neutral_mass_removed = number * sum(masses),
        neutral_kinetic_removed = zero(kinetic),
        photons_absorbed = number,
        photon_energy_absorbed = photon,
        binding_energy = binding,
        kinetic_energy = kinetic,
        recoil_energy_rounding = photon - binding - kinetic,
        recoil_momentum_rounding = ntuple(i -> imbalance * directions[i], 3),
    )
end
