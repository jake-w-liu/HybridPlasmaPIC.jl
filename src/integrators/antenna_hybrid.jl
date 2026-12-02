const _AntennaWorkQ = Rational{BigInt}
const _AntennaHybridWork =
    @NamedTuple{energy_before::_AntennaWorkQ, energy_after::_AntennaWorkQ,
                previous::_AntennaWorkQ, total::_AntennaWorkQ}

function _empty_antenna_work()
    z = zero(_AntennaWorkQ)
    return (energy_before = z, energy_after = z, previous = z, total = z)
end

struct _AntennaLinearEnvelope{T}
    times::Vector{T}
    gains::Vector{T}
    prefix::Vector{_AntennaWorkQ}
end

function _antenna_envelope_values(values, name, ::Type{T}) where {T}
    result = Vector{T}(undef, length(values))
    for (i, value) in enumerate(values)
        value isa Real || throw(ArgumentError("antenna envelope $name must be real"))
        converted = _require_finite_real(name, value, T)
        !_particle_stored_zero(value) && _particle_stored_zero(converted) &&
            throw(ArgumentError("nonzero antenna envelope $name must survive grid conversion"))
        result[i] = converted
    end
    return result
end

_antenna_linear_envelope(::Nothing, ::Type) = nothing

function _antenna_linear_envelope(envelope, ::Type{T}) where {T}
    envelope isa NamedTuple && length(envelope) == 2 &&
        haskey(envelope, :times) && haskey(envelope, :gains) ||
        throw(ArgumentError("antenna envelope requires times and gains"))
    times, gains = envelope.times, envelope.gains
    times isa Union{Tuple,AbstractVector} && gains isa Union{Tuple,AbstractVector} &&
        length(times) == length(gains) >= 2 ||
        throw(ArgumentError("antenna envelope requires equal time and gain lists with at least two knots"))
    all(t -> t isa Real && t >= 0, times) ||
        throw(ArgumentError("antenna envelope times must be nonnegative"))
    times = _antenna_envelope_values(times, "times", T)
    gains = _antenna_envelope_values(gains, "gains", T)
    prefix = zeros(_AntennaWorkQ, length(times))
    Q = _exact_rational
    for i = 2:length(times)
        times[i] > times[i-1] ||
            throw(ArgumentError("antenna envelope times must increase strictly at grid precision"))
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

_antenna_envelope_arrays(::Nothing) = ()
_antenna_envelope_arrays(e::_AntennaLinearEnvelope) = (e.times, e.gains, e.prefix)

"""
    AntennaHybridStepper(g, model, E_ant; shape=CIC(), envelope=nothing)

Drive a periodic `HybridStepper` with a fixed spatial electric antenna profile.
The profile is an owned copy of three finite grid arrays. Supports CPU Float32
and Float64 grids with ideal `EvolvingElectrons` and the compatible periodic
scalar transport closures. Load the physical seed fields through
`state.inner.fields`, then call `init!(state, ions)`.

Each positive step applies `B -= dt * curl(E_ant)` once, after the canonical
magnetic and pressure advance and before refreshing the carried field and
ion force. An envelope `(times=..., gains=...)` replaces the constant
multiplier with the exact signed integral of a piecewise-linear gain
over the stored time interval. The gain is zero outside the knots. The
field/source split is first order. It changes the
magnetic field directly and acts on particles through the self-consistent
subsequent evolution. The signed work is the magnetic energy change of just
that source operation, in normalized hybrid units. The external reservoir has
an equal opposite change. See [`antenna_work`](@ref).
"""
struct AntennaHybridStepper{D,T,S<:HybridStepper{D,T}}
    inner::S
    _profile::NTuple{3,Array{T,D}}
    _scratch::NTuple{3,Array{T,D}}
    _envelope::Union{Nothing,_AntennaLinearEnvelope{T}}
    _active::Bool
    _work::Base.RefValue{Union{Nothing,_AntennaHybridWork}}
    _source_clock::Base.RefValue{Tuple{T,Int,T}}
    _source_time_before::Base.RefValue{T}
    _pending::Base.RefValue{_AntennaHybridWork}
    _busy::Threads.Atomic{Bool}
end

function AntennaHybridStepper(
    g::FourierGrid{D,T},
    model::HybridModel,
    E_ant::NTuple{3,Array{T,D}};
    shape::ShapeFunction = CIC(),
    envelope = nothing,
) where {D,T}
    T in (Float32, Float64) || throw(ArgumentError("antenna hybrid requires Float32 or Float64"))
    model.closure isa Union{EvolvingElectrons,_ScalarTransportClosure} ||
        throw(ArgumentError("antenna hybrid requires ideal evolving or scalar transport electrons"))
    shape isa Union{NGP,CIC,TSC} ||
        throw(ArgumentError("unsupported antenna hybrid particle shape"))
    for a in E_ant
        size(a) == g.n || throw(DimensionMismatch("antenna profile must match the Fourier grid"))
        all(isfinite, a) || throw(ArgumentError("antenna profile must be finite"))
    end
    pulse = _antenna_linear_envelope(envelope, T)
    inner = HybridStepper(g, model, shape, 0)
    profile = map(copy, E_ant)
    return AntennaHybridStepper(
        inner,
        profile,
        map(similar, profile),
        pulse,
        any(a -> any(!iszero, a), profile) && (pulse === nothing || any(!iszero, pulse.gains)),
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
result applies to the hybrid subcycles and supplies no bound on the magnitude
or magnetic direction of the prescribed antenna update.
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
    return nothing
end

_antenna_hybrid_clock(inner) = (inner.time[], inner.step[], inner.last_dt[])

function _antenna_hybrid_work(st::AntennaHybridStepper)
    work = st._work[]
    work === nothing && throw(ArgumentError("initialize the antenna hybrid state first"))
    isequal(st._source_clock[], _antenna_hybrid_clock(st.inner)) ||
        throw(ArgumentError("antenna source clock differs from its hybrid phase"))
    return work
end

function _antenna_hybrid_storage(st::AntennaHybridStepper, particles)
    fields = _hybrid_field_state(st.inner.fields)
    field_arrays = Tuple(a for v in values(fields) for a in (v isa Tuple ? v : (v,)))
    force = _antenna_hybrid_transport(st) ? st.inner.pressure_work.Eforce : ()
    arrays = (field_arrays..., force...)
    g = st.inner.g
    fft = (g.cbuf, g.tbuf, g.abuf, g.sbuf, g.midx..., g.kfull..., g.ik..., g.kvec...)
    private = (st._profile..., st._scratch..., _antenna_envelope_arrays(st._envelope)...)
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
    factor = _antenna_scale(st._envelope, st._source_clock[][1], dt)
    after = if _particle_stored_zero(factor)
        before
    else
        _apply_antenna_factor!(B, st._profile, factor, inner.g, st._scratch)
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
    iszero(h) && !iszero(dt) &&
        throw(ArgumentError("nonzero antenna hybrid dt must survive conversion"))
    iszero(h) && return st
    _acquire_antenna_hybrid!(st)
    try
        _antenna_hybrid_work(st)
        _antenna_hybrid_storage(st, particles)
        time_before = st._source_clock[][1]
        if st._envelope !== nothing
            time_after = time_before + h
            isfinite(time_after) && time_after > time_before ||
                throw(ArgumentError("antenna envelope requires a finite advancing source clock"))
        end
        source = st._active ? st : nothing
        _step_hybrid!(st.inner, particles, h, NB, source)
        st._active && (st._work[] = st._pending[])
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
With a time envelope, `last_envelope_integral` gives the signed multiplier
of the stored antenna curl over the completed source interval.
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
        pulse = st._envelope
        pulse === nothing && return work_receipt
        return merge(work_receipt, (
            last_envelope_integral = _antenna_scale(pulse, st._source_time_before[], dt),
        ))
    finally
        st._busy[] = false
    end
end
