# Dedicated family word "CUDAESOU". The counter's cell slot is a resident row
# ordinal, separate from the physical-cell streams used by Coulomb scattering.
const _CES_BATH_FAMILY = 0x4355444145534f55
const _CESBathTransfer = NTuple{4,Float64}
const _CESBathBuffer = CUDA.CuArray{_CESBathTransfer,1,CUDA.DeviceMemory}
const _CESBathPhase = @NamedTuple{
    epoch::UInt64,
    previous_work::Float64,
    last_work::Float64,
    total_work::Float64,
    previous_momentum::NTuple{3,Float64},
    last_momentum::NTuple{3,Float64},
    total_momentum::NTuple{3,Float64},
}

_ch_leaf(a::_CESBathBuffer, n, ctx, dev) = _ch_vector_binding(a, n, ctx, dev)

struct _CUDAESBathMotion
    transverse::NTuple{2,_CHF}
    transfer::_CESBathBuffer
end

_ces_bath(configuration) = get(configuration, :velocity_bath, nothing)
_ces_bath_active(bath, s) = bath !== nothing && !_ch_zero(bath.frequency[s])
_ces_bath_identity(c) = isone(c.attenuation) && iszero(c.noise)
function _ces_zero_bath(epoch::UInt64)
    z = (0.0, 0.0, 0.0)
    return (
        epoch = epoch,
        previous_work = 0.0,
        last_work = 0.0,
        total_work = 0.0,
        previous_momentum = z,
        last_momentum = z,
        total_momentum = z,
    )
end

function _ces_bath_nonnegative(value, name)
    value isa Real || throw(ArgumentError("CUDA electrostatic bath $name must be real"))
    result = _ces_signed(value, "bath $name")
    result >= 0 || throw(ArgumentError("CUDA electrostatic bath $name must be nonnegative"))
    return result
end

function _ces_bath_coefficients(frequency, temperature, mass, dt)
    _ch_zero(frequency) && return (attenuation = 1.0, noise = 0.0)
    interval = frequency * dt
    isfinite(interval) && interval > 0 ||
        throw(ArgumentError("CUDA electrostatic bath frequency times dt must resolve positively"))
    attenuation = exp(-interval)
    _ch_supported(attenuation) && attenuation > 0 ||
        throw(ArgumentError("CUDA electrostatic bath attenuation must be positive normal Float64"))
    _ch_zero(temperature) && return (; attenuation, noise = 0.0)
    # A subnormal exposure can lose an order-one fraction before the
    # square root, even when the final noise is normal. Here the relative
    # correction to 2νh from expm1 is below floatmin(Float64). Use the
    # original factors and round only their square root.
    noise = if issubnormal(interval)
        Q = _CH._exact_rational
        _CH._sqrt_from_exact(Float64, 2 * Q(frequency) * Q(dt) * Q(temperature) / Q(mass))
    else
        sqrt(-expm1(-2 * interval)) * (sqrt(temperature) / sqrt(mass))
    end
    _ch_supported(noise) && noise > 0 ||
        throw(ArgumentError("CUDA electrostatic bath noise scale must be positive normal Float64"))
    return (; attenuation, noise)
end

function _ces_bath_configuration(settings, dt, species)
    settings === nothing && return nothing
    required = (:frequency, :temperature, :seed)
    settings isa NamedTuple &&
        length(settings) == length(required) &&
        all(name -> haskey(settings, name), required) ||
        throw(ArgumentError("velocity_bath requires frequency, temperature and seed"))
    count = length(species)
    count <= _CH._COUNTER_CELL_MAX_SPECIES ||
        throw(ArgumentError("CUDA electrostatic bath supports up to 65535 species"))
    settings.seed isa Integer ||
        throw(ArgumentError("CUDA electrostatic bath seed must be an integer"))
    seed = _CH._nonnegative_uint64("CUDA electrostatic bath seed", settings.seed)
    temperature = _ces_bath_nonnegative(settings.temperature, "temperature")
    frequencies = settings.frequency
    if frequencies isa Real
        frequency = _ces_bath_nonnegative(frequencies, "frequency")
        frequencies = ntuple(_ -> frequency, count)
    else
        frequencies isa Tuple && length(frequencies) == count ||
            throw(ArgumentError("CUDA electrostatic bath needs one frequency per species"))
        frequencies = map(f -> _ces_bath_nonnegative(f, "frequency"), frequencies)
    end
    coefficients = ntuple(count) do s
        _ces_bath_coefficients(frequencies[s], temperature, Float64(species[s].m), Float64(dt))
    end
    return (;
        policy = :homogeneous_ornstein_uhlenbeck_philox_row_v1,
        work_policy = :scaled_energy_momentum_difference_fixed_tree_v1,
        frequency = frequencies,
        temperature,
        seed,
        coefficients,
    )
end

function _ces_bath_phase(st, phase, step)
    settings = _ces_bath(st.configuration)
    if settings === nothing
        phase === nothing || throw(ArgumentError("unexpected CUDA electrostatic bath phase"))
        return nothing
    end
    _CH._counter_cell_word("CUDA electrostatic bath step", step, 0)
    phase isa _CESBathPhase || throw(ArgumentError("invalid CUDA electrostatic bath phase storage"))
    (; previous_work, last_work, total_work) = phase
    all(isfinite, (previous_work, last_work, total_work)) &&
        isequal(previous_work + last_work, total_work) ||
        throw(ArgumentError("CUDA electrostatic bath work history differs"))
    (; previous_momentum, last_momentum, total_momentum) = phase
    all(isfinite, (previous_momentum..., last_momentum..., total_momentum...)) &&
        isequal(map(+, previous_momentum, last_momentum), total_momentum) ||
        throw(ArgumentError("CUDA electrostatic bath momentum history differs"))
    if iszero(step) || all(_ces_bath_identity, settings.coefficients)
        isequal(phase, _ces_zero_bath(phase.epoch)) || throw(
            ArgumentError("CUDA electrostatic bath requires a zero initial or inactive ledger"),
        )
    elseif step == 1
        isequal(previous_work, 0.0) && isequal(previous_momentum, (0.0, 0.0, 0.0)) ||
            throw(ArgumentError("CUDA electrostatic bath requires a zero first opening ledger"))
    end
    if _ch_zero(settings.temperature)
        all(<=(0.0), (previous_work, last_work, total_work)) ||
            throw(ArgumentError("a zero-temperature CUDA bath cannot heat particles"))
    end
    return nothing
end

# A new draw retires the old witness. Reinitialization also carries
# its epoch forward. Both require the last published receipt.
function _ces_bound_bath(st)
    st.bath === st.bath_binding ||
        throw(ArgumentError("CUDA electrostatic bath receipt changed after publication"))
    return nothing
end

function _ces_bath_reinitialize(st)
    previous = st.bath
    previous === nothing && return nothing
    epoch = st.initialized ? Base.checked_add(previous.epoch, one(UInt64)) : previous.epoch
    return _ces_zero_bath(epoch)
end

# Split a positive normal Float64 into fraction and exponent. The scaled work
# needs the combined exponent of mass, weight and squared speed, without an
# intermediate mass*weight or speed^2 that can overflow.
@inline function _ces_bath_fraction(x)
    bits = reinterpret(UInt64, x)
    fraction = reinterpret(Float64, (bits & 0x000fffffffffffff) | 0x3fe0000000000000)
    power = ((bits >> 52) % Int32) - Int32(1022)
    return fraction, power
end

@inline function _ces_bath_energy_change(before, after, factor, mass_power)
    # Equal magnitudes cancel exactly. Letting an unchanged component
    # set the scale can underflow the entire work in the other axes.
    vmax = 0.0
    for c = 1:3
        a, b = abs(before[c]), abs(after[c])
        a == b || (vmax = max(vmax, a, b))
    end
    _ch_zero(vmax) && return 0.0
    _, power = _ces_bath_fraction(vmax)
    scaled = 0.0
    for c = 1:3
        a, b = abs(before[c]), abs(after[c])
        a == b && continue
        a, b = ldexp(a, -power), ldexp(b, -power)
        delta = CUDA.sub_rn(b, a)
        mean = CUDA.mul_rn(0.5, CUDA.add_rn(b, a))
        scaled = CUDA.add_rn(scaled, CUDA.mul_rn(delta, mean))
    end
    return ldexp(CUDA.mul_rn(scaled, factor), power + power + mass_power)
end

@inline function _ces_bath_momentum_change(before, after, factor, mass_power)
    magnitude = max(abs(before), abs(after))
    _ch_zero(magnitude) && return 0.0
    _, power = _ces_bath_fraction(magnitude)
    change = CUDA.sub_rn(ldexp(after, -power), ldexp(before, -power))
    return ldexp(CUDA.mul_rn(change, factor), power + mass_power)
end

@inline function _ces_bath_particle_transfer(before, after, mass, weight)
    fm, em = _ces_bath_fraction(mass)
    fw, ew = _ces_bath_fraction(weight)
    factor, mass_power = CUDA.mul_rn(fm, fw), em + ew
    work = _ces_bath_energy_change(before, after, factor, mass_power)
    momentum = ntuple(Val(3)) do c
        _ces_bath_momentum_change(before[c], after[c], factor, mass_power)
    end
    return (work, momentum...)
end

@inline function _ces_bath_velocity(old, sample, attenuation, noise)
    damped = CUDA.mul_rn(attenuation, old)
    kick = CUDA.mul_rn(noise, sample)
    value = CUDA.add_rn(damped, kick)
    valid =
        _ch_supported(damped) &&
        _ch_supported(kick) &&
        _ch_supported(value) &&
        !_CH._deposition_product_lost(attenuation, old, damped) &&
        !_CH._deposition_product_lost(noise, sample, kick)
    return value, valid
end

@inline function _ces_bath_axis(old, stream, cursor, attenuation, noise)
    sample = 0.0
    if !_ch_zero(noise)
        sample, cursor = _CH._counter_normal(stream, cursor, Float64)
    end
    value, valid = _ces_bath_velocity(old, sample, attenuation, noise)
    return value, valid, cursor
end

function _ces_bath_kick!(
    status,
    vx,
    transverse,
    old_transverse,
    transfer,
    weight,
    mass,
    attenuation,
    noise,
    key,
    channel,
    step,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            before = (vx[p], old_transverse[1][p], old_transverse[2][p])
            if _ch_zero(weight[p])
                transverse[1][p], transverse[2][p] = before[2], before[3]
                transfer[p] = (0.0, 0.0, 0.0, 0.0)
                return nothing
            end
            stream = _CH._CounterCellStream(key, channel, p % UInt32, step)
            cursor = _CH._counter_cursor()
            v1, ok1, cursor = _ces_bath_axis(before[1], stream, cursor, attenuation, noise)
            v2, ok2, cursor = _ces_bath_axis(before[2], stream, cursor, attenuation, noise)
            v3, ok3, cursor = _ces_bath_axis(before[3], stream, cursor, attenuation, noise)
            if cursor.exhausted || !(ok1 && ok2 && ok3)
                _ch_flag!(status, 4, p, 0)
                return nothing
            end
            values = (v1, v2, v3)
            delta = _ces_bath_particle_transfer(before, values, mass, weight[p])
            if !all(isfinite, delta)
                _ch_flag!(status, 4, p, 4)
                return nothing
            end
            vx[p], transverse[1][p], transverse[2][p] = values
            transfer[p] = delta
        end
    end
    return nothing
end

# Each block reduces up to eight consecutive levels of the adjacent-row
# tree. Missing right children pass their left siblings through unchanged,
# including a lone negative zero. The global roots are disjoint.
const _CES_TRANSFER_TILE = 256

function _ces_bath_tile!(status, transfer, stride, count)
    lane = Int(CUDA.threadIdx().x)
    origin = (Int(CUDA.blockIdx().x) - 1) * _CES_TRANSFER_TILE
    row = (origin + lane - 1) * stride + 1
    tile = CUDA.CuStaticSharedArray(Float64, (_CES_TRANSFER_TILE, 4))
    @inbounds begin
        if row <= count
            value = transfer[row]
            for d = 1:4
                tile[lane, d] = value[d]
            end
        end
        width = 1
        while width < _CES_TRANSFER_TILE
            CUDA.sync_threads()
            left = 2 * (lane - 1) * width + 1
            right = left + width
            if right <= _CES_TRANSFER_TILE && (origin + right - 1) * stride < count
                for d = 1:4
                    value = CUDA.add_rn(tile[left, d], tile[right, d])
                    isfinite(value) || _ch_flag!(status, 4, (origin + left - 1) * stride + 1, 4)
                    tile[left, d] = value
                end
            end
            width *= 2
        end
        if lane == 1
            transfer[row] = ntuple(d -> tile[1, d], 4)
        end
    end
    return nothing
end

function _ces_bath_sum!(st, transfer, receipt)
    count = length(transfer)
    fill!(st.status, Int64(0))
    stride = 1
    while stride < count
        tiles = cld(count, _CES_TRANSFER_TILE * stride)
        CUDA.@cuda fastmath = false threads = _CES_TRANSFER_TILE blocks = tiles _ces_bath_tile!(
            st.status,
            transfer,
            stride,
            count,
        )
        stride *= _CES_TRANSFER_TILE
    end
    _ch_status!(st.status, st.stream, "electrostatic bath energy and momentum reduction")
    copyto!(receipt, 1, transfer, 1, 1)
    return only(receipt)
end

_ces_apply_bath!(st, species, ::Nothing) = nothing

function _ces_apply_bath!(st, species, counter_step::UInt32)
    settings = _ces_bath(st.configuration)
    key = _CH._counter_cell_key(settings.seed, _CES_BATH_FAMILY, st.bath.epoch)
    receipt = Vector{_CESBathTransfer}(undef, 1)
    total = (0.0, 0.0, 0.0, 0.0)
    for (s, (ps, motion)) in enumerate(zip(species, st.motion))
        motion.bath === nothing && continue
        count = length(ps.weight)
        iszero(count) && continue
        (; attenuation, noise) = settings.coefficients[s]
        channel = (UInt32(s) << 16) | UInt32(s)
        _ch_launch!(
            st,
            "electrostatic velocity bath",
            _ces_bath_kick!,
            count,
            motion.vx,
            motion.bath.transverse,
            (ps.v[2], ps.v[3]),
            motion.bath.transfer,
            ps.weight,
            ps.m,
            attenuation,
            noise,
            key,
            channel,
            counter_step,
        )
        total = map(+, total, _ces_bath_sum!(st, motion.bath.transfer, receipt))
    end
    return _ces_bath_update(st, total, counter_step)
end

function _ces_bath_update(st, total, counter_step)
    last_work, last_momentum = first(total), Base.tail(total)
    previous_work, previous_momentum = st.bath.total_work, st.bath.total_momentum
    total_work = previous_work + last_work
    total_momentum = map(+, previous_momentum, last_momentum)
    phase = (;
        epoch = st.bath.epoch,
        previous_work,
        last_work,
        total_work,
        previous_momentum,
        last_momentum,
        total_momentum,
    )
    _ces_bath_phase(st, phase, Int(counter_step))
    return phase
end
