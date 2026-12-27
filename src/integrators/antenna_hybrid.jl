const _AntennaWorkQ = Rational{BigInt}
const _AntennaHybridWork = @NamedTuple{
    energy_before::_AntennaWorkQ,
    energy_after::_AntennaWorkQ,
    previous::_AntennaWorkQ,
    total::_AntennaWorkQ,
}

function _empty_antenna_work()
    z = zero(_AntennaWorkQ)
    return (energy_before = z, energy_after = z, previous = z, total = z)
end

struct _AntennaLinearEnvelope{T}
    times::Vector{T}
    gains::Vector{T}
    prefix::Vector{_AntennaWorkQ}
    # Restarts carry the knots. Keep an independent record of the three
    # live arrays so a damaged cached integral cannot change the work.
    bound::Tuple{Vector{T},Vector{T},Vector{_AntennaWorkQ}}

    function _AntennaLinearEnvelope(
        times::Vector{T},
        gains::Vector{T},
        prefix::Vector{_AntennaWorkQ},
    ) where {T}
        return new{T}(times, gains, prefix, deepcopy((times, gains, prefix)))
    end
end

const _AntennaPowerSchedule = _AntennaLinearEnvelope{_AntennaWorkQ}
const _AntennaSupplyPower = Union{_AntennaWorkQ,_AntennaPowerSchedule}

function _linear_envelope_values(values, name, ::Type{T}, owner) where {T}
    result = Vector{T}(undef, length(values))
    for (i, value) in enumerate(values)
        value isa Real || throw(ArgumentError("$owner $name must be real"))
        converted = _require_finite_real(name, value, T)
        !_particle_stored_zero(value) &&
            _particle_stored_zero(converted) &&
            throw(ArgumentError("nonzero $owner $name must survive grid conversion"))
        result[i] = converted
    end
    return result
end

_antenna_linear_envelope(::Nothing, ::Type) = nothing
_antenna_linear_envelope(envelope, ::Type{T}) where {T} =
    _linear_envelope(envelope, T, "antenna envelope")

function _linear_envelope(envelope, ::Type{T}, owner) where {T}
    envelope isa NamedTuple &&
        length(envelope) == 2 &&
        haskey(envelope, :times) &&
        haskey(envelope, :gains) || throw(ArgumentError("$owner requires times and gains"))
    times, gains = envelope.times, envelope.gains
    times isa Union{Tuple,AbstractVector} &&
        gains isa Union{Tuple,AbstractVector} &&
        length(times) == length(gains) >= 2 ||
        throw(ArgumentError("$owner requires equal time and gain lists with at least two knots"))
    all(t -> t isa Real && t >= 0, times) ||
        throw(ArgumentError("$owner times must be nonnegative"))
    times = _linear_envelope_values(times, "times", T, owner)
    gains = _linear_envelope_values(gains, "gains", T, owner)
    return _prepared_linear_envelope(times, gains, owner)
end

function _prepared_linear_envelope(times::Vector{T}, gains::Vector{T}, owner) where {T}
    prefix = zeros(_AntennaWorkQ, length(times))
    Q = _exact_rational
    for i = 2:length(times)
        if times[i] <= times[i-1]
            qualifier = T <: AbstractFloat ? " at grid precision" : ""
            throw(ArgumentError("$owner times must increase strictly$qualifier"))
        end
        width = Q(times[i]) - Q(times[i-1])
        prefix[i] = prefix[i-1] + width * (Q(gains[i-1]) + Q(gains[i])) / 2
    end
    return _AntennaLinearEnvelope(times, gains, prefix)
end

function _antenna_integral(e::_AntennaLinearEnvelope, t)
    i = searchsortedlast(e.times, t)
    i == 0 && return zero(_AntennaWorkQ)
    i == length(e.times) && return e.prefix[i]
    Q = _exact_rational
    width = Q(e.times[i+1]) - Q(e.times[i])
    elapsed = Q(t) - Q(e.times[i])
    start = Q(e.gains[i])
    return e.prefix[i] + elapsed * (start + elapsed * (Q(e.gains[i+1]) - start) / (2 * width))
end

_antenna_scale(::Nothing, time, dt) = dt
_antenna_scale(e::_AntennaLinearEnvelope, time, dt) =
    _antenna_integral(e, time + dt) - _antenna_integral(e, time)

# At step two the entire previous coupling was a single integral. Later,
# cancellation over several steps cannot tell us that each did zero work.
function _antenna_prior_idle(envelope, start, step)
    envelope === nothing && return false
    step == 2 && return iszero(_antenna_integral(envelope, start))
    for i = 2:length(envelope.times)
        start <= envelope.times[i-1] && return true
        iszero(envelope.gains[i-1]) && iszero(envelope.gains[i]) || return false
    end
    return true
end

_antenna_envelope_arrays(::Nothing) = ()
_antenna_envelope_arrays(e::_AntennaLinearEnvelope) = (e.times, e.gains, e.prefix)

_linear_envelope_storage(::Nothing) = ()
_linear_envelope_storage(e::_AntennaLinearEnvelope) = (_antenna_envelope_arrays(e)..., e.bound...)

_validate_linear_envelope(::Union{Nothing,_AntennaWorkQ}) = nothing
function _validate_linear_envelope(e::_AntennaLinearEnvelope)
    isequal(_antenna_envelope_arrays(e), e.bound) ||
        throw(ArgumentError("linear schedule knots or exposure prefix changed"))
    return nothing
end

const _AntennaReservoirReceipt = @NamedTuple{
    polarity_before::Int8,
    polarity_after::Int8,
    impulse::_AntennaWorkQ,
    ideal_work::_AntennaWorkQ,
    bounded_rounding::Bool,
}

mutable struct _AntennaReservoir{D,T}
    const initial_energy::_AntennaWorkQ
    const initial_polarity::Int8
    const supply_power::_AntennaSupplyPower
    const curl::NTuple{3,Array{T,D}}
    const volume::_AntennaWorkQ
    const norm_squared::_AntennaWorkQ
    before::NTuple{3,Array{T,D}}
    staged_before::NTuple{3,Array{T,D}}
    last::Union{Nothing,_AntennaReservoirReceipt}
    pending::Union{Nothing,_AntennaReservoirReceipt}
end

function _antenna_reservoir_check_arithmetic(::Type{T}) where {T}
    Base.rounding(T) === RoundNearest && !Base.get_zero_subnormals() ||
        throw(ArgumentError("antenna reservoir requires nearest rounding and gradual underflow"))
    return nothing
end

function _antenna_reservoir_quantity(value, name)
    value isa Union{Integer,Rational,Float16,Float32,Float64} &&
        isfinite(value) &&
        _stored_nonnegative(value) || throw(ArgumentError("$name must be finite and nonnegative"))
    return _exact_rational(value)
end

_antenna_reservoir_power(::Nothing) = zero(_AntennaWorkQ)
_antenna_reservoir_power(power) = _antenna_reservoir_quantity(power, "antenna reservoir power")

function _antenna_power_knots(knots, name)
    values = Vector{_AntennaWorkQ}(undef, length(knots))
    for (i, value) in enumerate(knots)
        values[i] = _antenna_reservoir_quantity(value, name)
    end
    return values
end

function _antenna_reservoir_power(profile::NamedTuple)
    length(profile) == 2 && haskey(profile, :times) && haskey(profile, :powers) ||
        throw(ArgumentError("antenna reservoir power schedule requires times and powers"))
    times, powers = profile.times, profile.powers
    times isa Union{Tuple,AbstractVector} &&
        powers isa Union{Tuple,AbstractVector} &&
        length(times) == length(powers) >= 2 || throw(
        ArgumentError("antenna reservoir power schedule requires at least two matching knots"),
    )
    exact_times = _antenna_power_knots(times, "antenna reservoir power schedule times")
    exact_powers = _antenna_power_knots(powers, "antenna reservoir power schedule powers")
    return _prepared_linear_envelope(exact_times, exact_powers, "antenna reservoir power schedule")
end

_antenna_powered(power::_AntennaWorkQ) = !iszero(power)
_antenna_powered(::_AntennaPowerSchedule) = true

_antenna_power_record(power::_AntennaWorkQ) = power
_antenna_power_record(power::_AntennaPowerSchedule) = (times = power.times, powers = power.gains)

_antenna_power_arrays(::_AntennaWorkQ) = ()
_antenna_power_arrays(power::_AntennaPowerSchedule) = _linear_envelope_storage(power)

_antenna_power_supplied(power::_AntennaWorkQ, time) =
    iszero(power) ? power : power * _exact_rational(time)
_antenna_power_supplied(power::_AntennaPowerSchedule, time) =
    _antenna_integral(power, _exact_rational(time))

function _antenna_reservoir_configuration(config, ::Type{T}) where {T}
    config === nothing && return nothing
    config isa NamedTuple &&
        length(config) == 2 &&
        haskey(config, :energy) &&
        haskey(config, :polarity) ||
        throw(ArgumentError("antenna reservoir requires energy and polarity"))
    energy = _antenna_reservoir_quantity(config.energy, "initial antenna reservoir energy")
    polarity = config.polarity
    polarity isa Integer && (polarity == 1 || polarity == -1) ||
        throw(ArgumentError("antenna reservoir polarity must be 1 or -1"))
    _antenna_reservoir_check_arithmetic(T)
    return (energy = energy, polarity = Int8(polarity))
end

function _antenna_reservoir(config, profile, g::FourierGrid{D,T}, power) where {D,T}
    supply = _antenna_reservoir_power(power)
    initial = _antenna_reservoir_configuration(config, T)
    if initial === nothing
        _antenna_powered(supply) &&
            throw(ArgumentError("antenna reservoir power requires a finite reservoir"))
        return nothing
    end
    mode = map(similar, profile)
    curl!(mode, profile, g)
    all(component -> all(isfinite, component), mode) ||
        throw(ArgumentError("antenna reservoir requires a finite materialized curl"))
    volume = prod(_exact_rational, g.dx)
    return _AntennaReservoir(
        initial.energy,
        initial.polarity,
        supply,
        mode,
        volume,
        volume * _field_square_sum_exact(mode),
        map(similar, profile),
        map(similar, profile),
        nothing,
        nothing,
    )
end

_antenna_reservoir_arrays(::Nothing) = ()
_antenna_reservoir_arrays(r::_AntennaReservoir) =
    (r.curl..., r.before..., r.staged_before..., _antenna_power_arrays(r.supply_power)...)

_antenna_reservoir_supplied(r::_AntennaReservoir, time) =
    _antenna_power_supplied(r.supply_power, time)
function _antenna_reservoir_polarity(r::_AntennaReservoir)
    last = r.last
    return last === nothing ? r.initial_polarity : last.polarity_after
end

_antenna_overlap(B, mode, volume) = volume * _exact_array_dot(B, mode)

function _antenna_reservoir_field!(out, before, curl, impulse, toward_zero)
    for (candidate, field, mode) in zip(out, before, curl)
        T = eltype(candidate)
        for i in eachindex(candidate, field, mode)
            if iszero(mode[i])
                candidate[i] = field[i]
            else
                exact = _exact_rational(field[i]) - impulse * _exact_rational(mode[i])
                rounded = _from_exact(T, exact)
                isfinite(rounded) ||
                    throw(ArgumentError("antenna reservoir magnetic field is not finite in $T"))
                if toward_zero && abs(_exact_rational(rounded)) > abs(exact)
                    rounded = copysign(prevfloat(abs(rounded)), rounded)
                end
                candidate[i] = rounded
            end
        end
    end
    return nothing
end

function _antenna_reservoir_midpoint(
    ::Type{T},
    interval,
    energy,
    polarity,
    overlap,
    norm_squared,
) where {T}
    amplitude =
        iszero(energy) ? zero(energy) :
        polarity * _scaled_positive_rational_root(T, 2 * energy, RoundDown)
    impulse = interval * (amplitude + interval * overlap / 2) / (1 + interval^2 * norm_squared / 4)
    midpoint_overlap = overlap - impulse * norm_squared / 2
    amplitude_after = amplitude + interval * midpoint_overlap
    polarity_after = iszero(amplitude_after) ? polarity : (amplitude_after < 0 ? Int8(-1) : Int8(1))
    ideal_work = -impulse * midpoint_overlap
    return impulse, polarity_after, ideal_work
end

function _antenna_reservoir_map!(
    out,
    before,
    reservoir::_AntennaReservoir{D,T},
    factor,
    energy,
    polarity,
    magnetic_before,
) where {D,T}
    energy >= 0 || throw(ArgumentError("antenna reservoir energy cannot be negative"))
    if iszero(factor)
        foreach(copyto!, out, before)
        z = zero(_AntennaWorkQ)
        return magnetic_before, _AntennaReservoirReceipt((polarity, polarity, z, z, false))
    end

    interval = _exact_rational(factor)
    overlap = _antenna_overlap(before, reservoir.curl, reservoir.volume)
    impulse, polarity_after, ideal_work =
        _antenna_reservoir_midpoint(T, interval, energy, polarity, overlap, reservoir.norm_squared)

    if iszero(impulse)
        foreach(copyto!, out, before)
        return magnetic_before,
        _AntennaReservoirReceipt((polarity, polarity_after, impulse, ideal_work, false))
    end
    _antenna_reservoir_field!(out, before, reservoir.curl, impulse, false)
    magnetic_after = reservoir.volume * _field_square_sum_exact(out) / 2
    bounded_rounding = magnetic_after - magnetic_before > energy
    if bounded_rounding
        # The exact midpoint conserves magnetic energy plus amplitude²/2.
        # Rounding each magnitude down can only reduce its magnetic energy.
        _antenna_reservoir_field!(out, before, reservoir.curl, impulse, true)
        magnetic_after = reservoir.volume * _field_square_sum_exact(out) / 2
    end
    magnetic_after - magnetic_before <= energy ||
        throw(ArgumentError("antenna reservoir field update exceeds its available energy"))
    receipt =
        _AntennaReservoirReceipt((polarity, polarity_after, impulse, ideal_work, bounded_rounding))
    return magnetic_after, receipt
end

# While the plasma advances, only scratch may change. A prescribed drive
# leaves its opening B there for the wrapper to publish after the final
# electric field and force succeed. A reciprocal drive keeps its own history.
mutable struct _AntennaFieldBuffers{D,T}
    scratch::NTuple{3,Array{T,D}}
    prescribed_before::Union{Nothing,NTuple{3,Array{T,D}}}
end

"""
    AntennaHybridStepper(g, model, E_ant; shape=CIC(), envelope=nothing,
                         reservoir=nothing, reservoir_power=nothing)

Drive a periodic `HybridStepper` with a fixed spatial electric antenna profile.
The profile is an owned copy of three finite grid arrays. Supports CPU Float32
and Float64 grids with ideal `EvolvingElectrons` and the compatible periodic
scalar transport closures. Load the physical seed fields through
`state.inner.fields`, then call `init!(state, ions)`.

The prescribed drive applies `B -= dt * curl(E_ant)` once per positive
step, after the magnetic and pressure advance and before refreshing the
carried field and ion force. An envelope `(times=..., gains=...)` replaces the constant
multiplier with the exact signed integral of a piecewise-linear gain
over the stored time interval. The gain is zero outside the knots. The
field/source split is first order. It changes the
magnetic field directly and acts on particles through the self-consistent
subsequent evolution. The signed work is the magnetic energy change of just
that source operation, in normalized hybrid units. Set
`reservoir=(energy=..., polarity=1)` for a finite, reciprocal magnetic source.
Its signed amplitude couples to the magnetic mode through implicit midpoint,
and the represented field work debits its nonnegative energy. The optional
envelope then sets the signed coupling interval. Optional nonnegative
`reservoir_power` supplies energy at the start of each source operation using
the represented source interval. Supply a constant or `(times=..., powers=...)`
for an exact nonnegative piecewise-linear power schedule with zero exterior.
The power schedule is independent of the signed coupling envelope.
See [`antenna_work`](@ref).
"""
struct AntennaHybridStepper{D,T,S<:HybridStepper{D,T}}
    inner::S
    _profile::NTuple{3,Array{T,D}}
    _buffers::_AntennaFieldBuffers{D,T}
    _envelope::Union{Nothing,_AntennaLinearEnvelope{T}}
    _reservoir::Union{Nothing,_AntennaReservoir{D,T}}
    _active::Bool
    _work::Base.RefValue{Union{Nothing,_AntennaHybridWork}}
    _source_clock::Base.RefValue{Tuple{T,Int,T}}
    _source_time_before::Base.RefValue{T}
    _pending::Base.RefValue{_AntennaHybridWork}
    _busy::Threads.Atomic{Bool}
end

function AntennaHybridStepper(
    g::FourierGrid{D,T},
    model::_HybridModels,
    E_ant::NTuple{3,Array{T,D}};
    shape::ShapeFunction = CIC(),
    envelope = nothing,
    reservoir = nothing,
    reservoir_power = nothing,
) where {D,T}
    T in (Float32, Float64) || throw(ArgumentError("antenna hybrid requires Float32 or Float64"))
    model.closure isa Union{EvolvingElectrons,_ScalarTransportClosure} ||
        throw(ArgumentError("antenna hybrid requires ideal evolving or scalar transport electrons"))
    shape isa Union{NGP,CIC,TSC,PCS} ||
        throw(ArgumentError("unsupported antenna hybrid particle shape"))
    for a in E_ant
        size(a) == g.n || throw(DimensionMismatch("antenna profile must match the Fourier grid"))
        all(isfinite, a) || throw(ArgumentError("antenna profile must be finite"))
    end
    pulse = _antenna_linear_envelope(envelope, T)
    inner = HybridStepper(g, model, shape, 0)
    profile = map(copy, E_ant)
    reserve = _antenna_reservoir(reservoir, profile, g, reservoir_power)
    active =
        reserve === nothing ? any(a -> any(!iszero, a), profile) : !iszero(reserve.norm_squared)
    return AntennaHybridStepper(
        inner,
        profile,
        _AntennaFieldBuffers(map(similar, profile), nothing),
        pulse,
        reserve,
        active && (pulse === nothing || any(!iszero, pulse.gains)),
        Ref{Union{Nothing,_AntennaHybridWork}}(nothing),
        Ref((zero(T), 0, zero(T))),
        Ref(zero(T)),
        Ref(_empty_antenna_work()),
        Threads.Atomic{Bool}(false),
    )
end

_antenna_hybrid_transport(st::AntennaHybridStepper) = _transports_electrons(st.inner.model.closure)

"""
    recommended_dt(st::AntennaHybridStepper; kwargs...)

Use the wrapped hybrid field and electron transport recommendation. The
result applies to the hybrid subcycles. The source can still make the
magnetic state inadmissible at that timestep.
"""
function recommended_dt(st::AntennaHybridStepper; kwargs...)
    _acquire_antenna_hybrid!(st)
    try
        return recommended_dt(st.inner; kwargs...)
    finally
        st._busy[] = false
    end
end

function _acquire_antenna_hybrid!(st::AntennaHybridStepper)
    Threads.atomic_cas!(st._busy, false, true) &&
        throw(ArgumentError("antenna hybrid already has an active operation"))
    try
        _validate_linear_envelope(st._envelope)
        st._reservoir === nothing || _validate_linear_envelope(st._reservoir.supply_power)
    catch
        st._busy[] = false
        rethrow()
    end
    return nothing
end

_antenna_hybrid_clock(inner) = (inner.time[], inner.step[], inner.last_dt[])

function _validate_antenna_interval(clock, start)
    time, step, dt = clock
    T = typeof(time)
    # Supply is integrated from zero. A nonzero initial clock would grant
    # unearned energy before the first accepted field step.
    start isa T && (
        step == 0 ? isequal(start, zero(T)) && isequal(time, zero(T)) && iszero(dt) :
        step > 0 &&
        isfinite(time) &&
        dt >= 2 * floatmin(T) &&
        0 <= start < time &&
        isequal(start + dt, time) &&
        (step == 1 ? iszero(start) : start >= _resolved_clock_lower_bound(T, step - 1))
    ) || throw(ArgumentError("antenna interval differs from its source clock"))
    return nothing
end

function _antenna_hybrid_work(st::AntennaHybridStepper)
    work = st._work[]
    work === nothing && throw(ArgumentError("initialize the antenna hybrid state first"))
    isequal(st._source_clock[], _antenna_hybrid_clock(st.inner)) ||
        throw(ArgumentError("antenna source clock differs from its hybrid phase"))
    if st._envelope !== nothing || st._reservoir !== nothing
        _validate_antenna_interval(st._source_clock[], st._source_time_before[])
    end
    return work
end

function _antenna_hybrid_storage(st::AntennaHybridStepper, particles)
    fields = _hybrid_field_state(st.inner.fields)
    field_arrays = Tuple(a for v in values(fields) for a in (v isa Tuple ? v : (v,)))
    force = _antenna_hybrid_transport(st) ? st.inner.pressure_work.Eforce : ()
    arrays = (field_arrays..., force...)
    g = st.inner.g
    fft = (g.cbuf, g.tbuf, g.abuf, g.sbuf, g.midx..., g.kfull..., g.ik..., g.kvec...)
    before = st._buffers.prescribed_before
    private = (
        st._profile...,
        st._buffers.scratch...,
        (before === nothing ? () : before)...,
        _linear_envelope_storage(st._envelope)...,
        _antenna_reservoir_arrays(st._reservoir)...,
    )
    for (i, a) in enumerate(arrays), j = 1:(i-1)
        _particle_arrays_mightalias(a, arrays[j]) &&
            throw(ArgumentError("antenna hybrid field storage must be independent"))
    end
    for a in arrays, b in (private..., fft...)
        _particle_arrays_mightalias(a, b) &&
            throw(ArgumentError("antenna hybrid fields must not alias source or Fourier storage"))
    end
    for ps in _pressure_populations(particles)
        _require_particle_ordinary_stores(ps, "antenna hybrid")
        for a in (arrays..., private..., fft...)
            _mightalias_particle_storage(a, ps) &&
                throw(ArgumentError("antenna hybrid particles must not alias fields or workspaces"))
        end
    end
    return nothing
end

function init!(st::AntennaHybridStepper{D,T}, particles::_HybridPopulations{D,T}) where {D,T}
    _acquire_antenna_hybrid!(st)
    try
        _antenna_hybrid_storage(st, particles)
        work = _empty_antenna_work()
        init!(st.inner, particles)
        st._work[] = work
        st._source_clock[] = _antenna_hybrid_clock(st.inner)
        st._source_time_before[] = zero(T)
        st._buffers.prescribed_before = nothing
        reservoir = st._reservoir
        reservoir === nothing || (reservoir.last = nothing)
        return st
    finally
        st._busy[] = false
    end
end

_antenna_magnetic_energy(B, g) = _field_square_sum_exact(B) * prod(_exact_rational, g.dx) / 2

function _apply_hybrid_source!(st::AntennaHybridStepper{D,T}, particles, dt) where {D,T}
    inner = st.inner
    B = inner.fields.B
    old = st._work[]::_AntennaHybridWork
    before = _antenna_magnetic_energy(B, inner.g)
    opening_time = st._source_clock[][1]
    factor = _antenna_scale(st._envelope, opening_time, dt)
    reservoir = st._reservoir
    scratch = st._buffers.scratch
    after = if reservoir !== nothing
        foreach(copyto!, reservoir.staged_before, B)
        energy = reservoir.initial_energy - old.total
        if _antenna_powered(reservoir.supply_power)
            opening = energy + _antenna_reservoir_supplied(reservoir, opening_time)
            opening >= 0 ||
                throw(ArgumentError("antenna reservoir opening energy cannot be negative"))
            energy += _antenna_reservoir_supplied(reservoir, opening_time + dt)
        end
        magnetic_after, receipt = _antenna_reservoir_map!(
            scratch,
            reservoir.staged_before,
            reservoir,
            factor,
            energy,
            _antenna_reservoir_polarity(reservoir),
            before,
        )
        if !iszero(receipt.impulse)
            _validate_field_aligned_direction(inner.model.closure, scratch, T)
            foreach(copyto!, B, scratch)
        end
        reservoir.pending = receipt
        magnetic_after
    elseif _particle_stored_zero(factor)
        foreach(copyto!, scratch, B)
        before
    else
        _apply_antenna_factor!(B, st._profile, factor, inner.g, scratch, true)
        # A magnetic drive can cancel a direction even when the source-free
        # pressure stages all had admissible fields. Reject inside their common
        # transaction, before new carried electric fields or work are visible.
        _validate_field_aligned_direction(inner.model.closure, B, T)
        _antenna_magnetic_energy(B, inner.g)
    end
    st._pending[] = (
        energy_before = before,
        energy_after = after,
        previous = old.total,
        total = old.total + (after - before),
    )
    return nothing
end

function step!(
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T},
    dt::Real;
    NB::Integer = 1,
) where {D,T}
    h = _validated_step_dt(T, dt, NB; min_NB = 1, name = "antenna hybrid step!")
    iszero(h) &&
        !iszero(dt) &&
        throw(ArgumentError("nonzero antenna hybrid dt must survive conversion"))
    _acquire_antenna_hybrid!(st)
    try
        iszero(h) && return st
        _antenna_hybrid_work(st)
        _antenna_hybrid_storage(st, particles)
        time_before = st._source_clock[][1]
        reservoir = st._reservoir
        reservoir === nothing || _antenna_reservoir_check_arithmetic(T)
        if st._envelope !== nothing || reservoir !== nothing
            time_after = time_before + h
            isfinite(time_after) && time_after > time_before ||
                throw(ArgumentError("antenna source requires a finite advancing clock"))
        end
        source = st._active ? st : nothing
        # Allocate the second buffer before the first active step, including
        # after loading an older checkpoint without a pre-source field.
        buffers = st._buffers
        next_scratch = buffers.scratch
        if st._active && reservoir === nothing
            before = buffers.prescribed_before
            next_scratch = before === nothing ? map(similar, buffers.scratch) : before
        end
        _step_hybrid!(st.inner, particles, h, Int(NB), source)
        if st._active
            st._work[] = st._pending[]
            if reservoir === nothing
                buffers.prescribed_before = buffers.scratch
                buffers.scratch = next_scratch
            else
                reservoir.before, reservoir.staged_before =
                    reservoir.staged_before, reservoir.before
                reservoir.last = reservoir.pending
            end
        end
        st._source_time_before[] = time_before
        st._source_clock[] = _antenna_hybrid_clock(st.inner)
        return st
    finally
        st._busy[] = false
    end
end

"""
    antenna_work(st::AntennaHybridStepper)

Return the last and cumulative signed antenna work delivered to the magnetic
field, the cumulative external reservoir change, and the source time and step
count. Energy values are exact rationals of stored fields and cell widths.
Positive work adds magnetic energy and debits the external reservoir.
With a time envelope, `last_envelope_integral` gives the signed integrated gain
over the completed source interval. With a finite reservoir, the result also
gives the remaining energy, polarity, last magnetic impulse, represented
rounding work, and whether that step used directed rounding to satisfy the
energy bound.
"""
function antenna_work(st::AntennaHybridStepper)
    _acquire_antenna_hybrid!(st)
    try
        work = _antenna_hybrid_work(st)
        time, step, dt = st._source_clock[]
        work_receipt = (
            last = work.energy_after - work.energy_before,
            total = deepcopy(work.total),
            reservoir_change = -work.total,
            time = time,
            steps = step,
        )
        reservoir = st._reservoir
        if reservoir !== nothing
            receipt = reservoir.last
            z = zero(_AntennaWorkQ)
            supplied = _antenna_reservoir_supplied(reservoir, time)
            work_receipt = merge(
                work_receipt,
                (
                    reservoir_energy = reservoir.initial_energy + supplied - work.total,
                    reservoir_polarity = _antenna_reservoir_polarity(reservoir),
                    last_magnetic_impulse = receipt === nothing ? z : deepcopy(receipt.impulse),
                    last_rounding_work = receipt === nothing ? z :
                                         work_receipt.last - receipt.ideal_work,
                    bounded_rounding = receipt !== nothing && receipt.bounded_rounding,
                ),
            )
            if _antenna_powered(reservoir.supply_power)
                last_supply =
                    supplied - _antenna_reservoir_supplied(reservoir, st._source_time_before[])
                work_receipt = merge(
                    work_receipt,
                    (
                        reservoir_change = supplied - work.total,
                        last_reservoir_supply = last_supply,
                        cumulative_reservoir_supply = supplied,
                    ),
                )
            end
        end
        pulse = st._envelope
        pulse === nothing && return work_receipt
        return merge(
            work_receipt,
            (last_envelope_integral = _antenna_scale(pulse, st._source_time_before[], dt),),
        )
    finally
        st._busy[] = false
    end
end
