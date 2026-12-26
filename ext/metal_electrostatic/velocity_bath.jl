# Dedicated family word "METALESO". The counter cell is a bound particle row.
const _MES_BATH_FAMILY = 0x4d4554414c45534f
const _MESBathPhase = @NamedTuple{
    epoch::UInt64,
    previous_work::Float64,
    last_work::Float64,
    total_work::Float64,
    previous_momentum::NTuple{3,Float64},
    last_momentum::NTuple{3,Float64},
    total_momentum::NTuple{3,Float64},
}

struct _MetalESBathPopulation
    previous_transverse::NTuple{2,_MESF}
    pre_vx::_MESF
    candidate::NTuple{3,_MESF}
    transfer::NTuple{4,_MESF}
end

struct _MetalESBath
    phase::_MESBathPhase
    populations::Vector{Union{Nothing,_MetalESBathPopulation}}
    receipt::_MESSharedF
end

_mes_bath_config(cfg) = get(cfg, :velocity_bath, nothing)
_mes_bath_active(cfg, i) = !_mes_zero(cfg.frequency[i])
_mes_bath_identity(c) = isone(c.attenuation) && iszero(c.noise)

function _mes_bath_phase(epoch, previous_work, previous_momentum, last_work, last_momentum)
    return (;
        epoch,
        previous_work,
        last_work,
        total_work = previous_work + last_work,
        previous_momentum,
        last_momentum,
        total_momentum = map(+, previous_momentum, last_momentum),
    )
end
_mes_zero_bath(epoch = zero(UInt64)) =
    _mes_bath_phase(epoch, 0.0, (0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0))

function _mes_validate_bath_phase(cfg, phase, step)
    if cfg === nothing
        phase === nothing || throw(ArgumentError("unexpected Metal electrostatic bath phase"))
        return nothing
    end
    _MES._counter_cell_word("Metal electrostatic bath step", step, 0)
    phase isa _MESBathPhase &&
        all(isfinite, (phase.previous_work, phase.last_work, phase.total_work)) &&
        all(
            isfinite,
            (phase.previous_momentum..., phase.last_momentum..., phase.total_momentum...),
        ) &&
        isequal(phase.previous_work + phase.last_work, phase.total_work) &&
        isequal(map(+, phase.previous_momentum, phase.last_momentum), phase.total_momentum) ||
        throw(ArgumentError("Metal electrostatic bath energy or momentum history differs"))
    if iszero(step) || all(_mes_bath_identity, cfg.coefficients)
        isequal(phase, _mes_zero_bath(phase.epoch)) ||
            throw(ArgumentError("Metal electrostatic bath initial or inactive ledger must be zero"))
    elseif step == 1
        isequal(phase.previous_work, 0.0) && isequal(phase.previous_momentum, (0.0, 0.0, 0.0)) ||
            throw(ArgumentError("Metal electrostatic bath first opening ledger must be zero"))
    end
    if _mes_zero(cfg.temperature)
        all(<=(0.0), (phase.previous_work, phase.last_work, phase.total_work)) ||
            throw(ArgumentError("zero-temperature Metal electrostatic bath cannot heat particles"))
    end
    return nothing
end

function _mes_bath_nonnegative(value, name)
    value isa Real && value >= 0 ||
        throw(ArgumentError("Metal electrostatic bath $name must be nonnegative and real"))
    return _mes_scalar(value, "bath $name")
end

function _mes_bath_coefficients(frequency, temperature, mass, h)
    _mes_zero(frequency) && return (attenuation = 1.0f0, noise = 0.0f0)
    # Setup uses host Float64 to resolve small frequencies without cancellation.
    interval = Float64(frequency) * Float64(h)
    attenuation = _mes_scalar(exp(-interval), "bath attenuation")
    attenuation > 0.0f0 ||
        throw(ArgumentError("Metal electrostatic bath attenuation must stay positive"))
    thermal_speed = sqrt(Float64(temperature) / Float64(mass))
    noise = _mes_scalar(sqrt(-expm1(-2 * interval)) * thermal_speed, "bath noise scale")
    _mes_zero(temperature) ||
        noise > 0.0f0 ||
        throw(ArgumentError("Metal electrostatic bath noise scale must stay positive"))
    return (; attenuation, noise)
end

function _mes_bath_configuration(settings, h, species)
    settings === nothing && return nothing
    required = (:frequency, :temperature, :seed)
    settings isa NamedTuple &&
        length(settings) == length(required) &&
        all(name -> haskey(settings, name), required) ||
        throw(ArgumentError("velocity_bath requires frequency, temperature and seed"))
    count = length(species)
    count <= _MES._COUNTER_CELL_MAX_SPECIES ||
        throw(ArgumentError("Metal electrostatic bath supports up to 65535 species"))
    settings.seed isa Integer && !(settings.seed isa Bool) ||
        throw(ArgumentError("Metal electrostatic bath seed must be an integer"))
    seed = _MES._nonnegative_uint64("Metal electrostatic bath seed", settings.seed)
    temperature = _mes_bath_nonnegative(settings.temperature, "temperature")
    frequencies = settings.frequency
    if frequencies isa Real
        frequency = _mes_bath_nonnegative(frequencies, "frequency")
        frequencies = ntuple(_ -> frequency, count)
    else
        frequencies isa Tuple && length(frequencies) == count ||
            throw(ArgumentError("Metal electrostatic bath needs one frequency per species"))
        frequencies = map(f -> _mes_bath_nonnegative(f, "frequency"), frequencies)
    end
    coefficients = ntuple(count) do s
        _mes_bath_coefficients(frequencies[s], temperature, species[s].m, h)
    end
    return (;
        policy = :homogeneous_ou_philox4x32_float32_box_muller_row_v1,
        work_policy = :float32_scaled_transfer_tree_float64_host_ledger_v1,
        frequency = frequencies,
        temperature,
        seed,
        coefficients,
    )
end

_mes_new_bath(::Nothing, counts, phase = nothing) = nothing
function _mes_new_bath(cfg, counts, phase = _mes_zero_bath())
    populations = Union{Nothing,_MetalESBathPopulation}[
        _mes_bath_active(cfg, i) ?
        _MetalESBathPopulation(
            ntuple(_ -> _mes_float(n), 2),
            _mes_float(n),
            ntuple(_ -> _mes_float(n), 3),
            ntuple(_ -> _mes_float(n), 4),
        ) : nothing for (i, n) in enumerate(counts)
    ]
    return _MetalESBath(phase, populations, _MESSharedF(undef, 4 * length(counts)))
end

_mes_bath_arrays(pop::_MetalESBathPopulation) =
    (pop.previous_transverse..., pop.pre_vx, pop.candidate..., pop.transfer...)
_mes_bath_arrays!(arrays, ::Nothing) = arrays
function _mes_bath_arrays!(arrays, bath::_MetalESBath)
    push!(arrays, bath.receipt)
    for pop in bath.populations
        pop === nothing || append!(arrays, _mes_bath_arrays(pop))
    end
    return arrays
end

function _mes_bath_storage(st, counts, bound)
    bath, cfg = st.bath, _mes_bath_config(st.configuration)
    (bath === nothing) == (cfg === nothing) ||
        throw(ArgumentError("Metal electrostatic bath storage differs from its mode"))
    bath === nothing && return nothing
    n = length(counts)
    length(bath.populations) == n ||
        throw(ArgumentError("Metal electrostatic bath population count differs"))
    _mes_storage_leaf(bath.receipt, 4 * n, st.device)
    for (i, pop) in enumerate(bath.populations)
        (pop !== nothing) == _mes_bath_active(cfg, i) ||
            throw(ArgumentError("Metal electrostatic bath active population differs"))
        pop === nothing && continue
        for a in _mes_bath_arrays(pop)
            _mes_storage_leaf(a, bound ? counts[i] : length(a), st.device)
        end
    end
    return nothing
end

function _mes_bath_seed!(bath, species)
    bath === nothing && return nothing
    for (pop, ps) in zip(bath.populations, species)
        pop === nothing && continue
        copyto!(pop.pre_vx, ps.v[1])
        copyto!(pop.previous_transverse[1], ps.v[2])
        copyto!(pop.previous_transverse[2], ps.v[3])
    end
    return nothing
end

# The 23 high bits plus a half unit are exact Float32 midpoint uniforms.
# Their range excludes both zero and one, including at the two endpoint words.
@inline _mes_bath_uniform(word::UInt32) = (Float32(word >> 9) + 0.5f0) * (1.0f0 / 8388608.0f0)

@inline function _mes_bath_normal3(key, channel, row, step)
    words = _MES._philox4x32_10((zero(UInt32), channel, row, step), key)
    radius = sqrt(-2.0f0 * log(_mes_bath_uniform(words[1])))
    angle = 2.0f0 * _mes_bath_uniform(words[2])
    radial = sqrt(-2.0f0 * log(_mes_bath_uniform(words[3])))
    phase = 2.0f0 * _mes_bath_uniform(words[4])
    return (radius * cospi(angle), radius * sinpi(angle), radial * cospi(phase))
end

@inline function _mes_bath_fraction(x::Float32)
    bits = _mes_bits(x)
    fraction = reinterpret(Float32, (bits & 0x007fffff) | 0x3f000000)
    return fraction, ((bits >> 23) % Int32) - Int32(126)
end

# x*2^power for a normal number with a normal result, which then only changes the exponent bits.
@inline function _mes_bath_scale(x::Float32, power::Int32)
    _mes_zero(x) && return x, true
    exponent = (_mes_bits(x) >> 23) % Int32
    shifted = exponent + power
    valid = (Int32(0) < exponent < Int32(255)) & (Int32(0) < shifted < Int32(255))
    bits = (reinterpret(UInt32, x) & 0x807fffff) | ((shifted % UInt32) << 23)
    return ifelse(valid, reinterpret(Float32, bits), x), valid
end

# The factor is a product of two fractions, so it is between 1/4 and 1. `_mes_mul` would also ask
# whether it is zero. LLVM writes this question about a number without a sign as
# `llvm.is.fpclass`, which GPUCompiler 2.32 leaves in the kernel and the Metal compiler refuses.
@inline function _mes_bath_weighted(x::Float32, factor::Float32)
    value = x * factor
    return value, _mes_supported(value) && (!_mes_zero(value) || _mes_zero(x))
end

@inline function _mes_bath_energy(before, after, factor, mass_power)
    speed = 0.0f0
    for d = 1:3
        a, b = abs(before[d]), abs(after[d])
        a == b || (speed = max(speed, a, b))
    end
    _mes_zero(speed) && return 0.0f0, true
    _, power = _mes_bath_fraction(speed)
    scaled, valid = 0.0f0, true
    for d = 1:3
        a, b = abs(before[d]), abs(after[d])
        a == b && continue
        a, oka = _mes_bath_scale(a, -power)
        b, okb = _mes_bath_scale(b, -power)
        difference, okd = _mes_add(b, -a)
        average, okm = _mes_mul((a + b), 0.5f0)
        part, okp = _mes_mul(difference, average)
        scaled, oks = _mes_add(scaled, part)
        valid &= oka && okb && okd && okm && okp && oks
    end
    weighted, okw = _mes_bath_weighted(scaled, factor)
    work, ok = _mes_bath_scale(weighted, power + power + mass_power)
    return work, valid && okw && ok
end

@inline function _mes_bath_momentum(before, after, factor, mass_power)
    before == after && return 0.0f0, true
    _, power = _mes_bath_fraction(max(abs(before), abs(after)))
    a, oka = _mes_bath_scale(before, -power)
    b, okb = _mes_bath_scale(after, -power)
    delta, okd = _mes_add(b, -a)
    weighted, okw = _mes_bath_weighted(delta, factor)
    value, ok = _mes_bath_scale(weighted, power + mass_power)
    return value, oka && okb && okd && okw && ok
end

@inline function _mes_bath_velocity(old, sample, attenuation, noise)
    damped, okd = _mes_mul(attenuation, old)
    thermal, okt = _mes_mul(noise, sample)
    value, ok = _mes_add(damped, thermal)
    return value, okd && okt && ok
end

function _mes_bath_kick!(
    flag,
    count,
    out,
    transfer,
    pre_vx,
    transverse,
    weight,
    mass,
    attenuation,
    noise,
    key,
    channel,
    step,
)
    p = _mes_index()
    if p <= count && !_mes_failed(flag)
        @inbounds begin
            before = (pre_vx[p], transverse[1][p], transverse[2][p])
            if _mes_zero(weight[p])
                for d = 1:3
                    out[d][p] = before[d]
                end
                for d = 1:4
                    transfer[d][p] = 0.0f0
                end
                return nothing
            end
            sample =
                _mes_zero(noise) ? (0.0f0, 0.0f0, 0.0f0) :
                _mes_bath_normal3(key, channel, p % UInt32, step)
            v1, ok1 = _mes_bath_velocity(before[1], sample[1], attenuation, noise)
            v2, ok2 = _mes_bath_velocity(before[2], sample[2], attenuation, noise)
            v3, ok3 = _mes_bath_velocity(before[3], sample[3], attenuation, noise)
            if !(ok1 && ok2 && ok3)
                _mes_mark!(flag)
                return nothing
            end
            after = (v1, v2, v3)
            fm, em = _mes_bath_fraction(mass)
            fw, ew = _mes_bath_fraction(weight[p])
            factor, power = fm * fw, em + ew
            work, okw = _mes_bath_energy(before, after, factor, power)
            p1, okx = _mes_bath_momentum(before[1], v1, factor, power)
            p2, oky = _mes_bath_momentum(before[2], v2, factor, power)
            p3, okz = _mes_bath_momentum(before[3], v3, factor, power)
            if !(okw && okx && oky && okz)
                _mes_mark!(flag)
                return nothing
            end
            out[1][p], out[2][p], out[3][p] = after
            transfer[1][p], transfer[2][p], transfer[3][p], transfer[4][p] = (work, p1, p2, p3)
        end
    end
    return nothing
end

function _mes_bath_pairs!(flag, pairs, transfer, stride, rows)
    i = _mes_index()
    if i <= pairs && !_mes_failed(flag)
        left = 2 * (i - 1) * stride + 1
        right = left + stride
        if right <= rows
            @inbounds for component in transfer
                value, valid = _mes_add(component[left], component[right])
                valid || _mes_mark!(flag)
                component[left] = value
            end
        end
    end
    return nothing
end

function _mes_bath_receipt!(flag, count, receipt, offset, transfer)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds receipt[offset+i] = transfer[i][1]
    end
    return nothing
end

function _mes_bath_kernels!(st, bath, species, counter_step, pre_vx, replay::Bool)
    cfg = _mes_bath_config(st.configuration)
    key = _MES._counter_cell_key(cfg.seed, _MES_BATH_FAMILY, bath.phase.epoch)
    fill!(bath.receipt, 0.0f0)
    for (i, (pop, ps, vx)) in enumerate(zip(bath.populations, species, pre_vx))
        pop === nothing && continue
        count = length(ps.weight)
        count == 0 && continue
        transverse = replay ? pop.previous_transverse : (ps.v[2], ps.v[3])
        (; attenuation, noise) = cfg.coefficients[i]
        channel = (UInt32(i) << 16) | UInt32(i)
        _mes_launch!(
            st,
            _mes_bath_kick!,
            count,
            pop.candidate,
            pop.transfer,
            vx,
            transverse,
            ps.weight,
            ps.m,
            attenuation,
            noise,
            key,
            channel,
            counter_step,
        )
        if replay
            for (stored, result) in zip(ps.v, pop.candidate)
                _mes_launch!(st, _mes_check_field_phase!, count, stored, result)
            end
        end
        stride = 1
        while stride < count
            _mes_launch!(st, _mes_bath_pairs!, cld(count, 2 * stride), pop.transfer, stride, count)
            stride *= 2
        end
        _mes_launch!(st, _mes_bath_receipt!, 4, bath.receipt, 4 * (i - 1), pop.transfer)
    end
    _mes_ready!(st, replay ? "velocity bath replay" : "field, motion or velocity bath update")
    receipt = Array(bath.receipt)
    totals = ntuple(Val(4)) do k
        total = 0.0
        for i in eachindex(species)
            total += Float64(receipt[4*(i-1)+k])
        end
        return total
    end
    return first(totals), Base.tail(totals)
end

_mes_advance_bath(st, species, step, ::Nothing) = nothing
function _mes_advance_bath(st, species, step, bath::_MetalESBath)
    counter_step = _MES._counter_cell_word("Metal electrostatic bath step", step, 1)
    pre_vx = [w.vx for w in st.motion]
    work, momentum = _mes_bath_kernels!(st, bath, species, counter_step, pre_vx, false)
    old = bath.phase
    phase = _mes_bath_phase(old.epoch, old.total_work, old.total_momentum, work, momentum)
    _mes_validate_bath_phase(_mes_bath_config(st.configuration), phase, step)
    populations = Union{Nothing,_MetalESBathPopulation}[
        pop === nothing ? nothing :
        _MetalESBathPopulation(
            (ps.v[2], ps.v[3]),
            vx,
            (pop.pre_vx, pop.previous_transverse...),
            pop.transfer,
        ) for (pop, ps, vx) in zip(bath.populations, species, pre_vx)
    ]
    return _MetalESBath(phase, populations, bath.receipt)
end

function _mes_finish_velocity(ps, w, ::Nothing, i)
    return (w.vx, ps.v[2], ps.v[3])
end
function _mes_finish_velocity(ps, w, bath::_MetalESBath, i)
    population = bath.populations[i]
    return population === nothing ? _mes_finish_velocity(ps, w, nothing, i) : population.candidate
end
