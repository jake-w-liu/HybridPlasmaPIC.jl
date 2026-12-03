const _PencilAntennaQ = Rational{BigInt}
const _PencilAntennaPhase{T} = NamedTuple{
    (:time_before, :integral, :work),
    Tuple{T,_PencilAntennaQ,HybridPlasmaPIC._AntennaHybridWork},
}

struct _PencilHybridAntenna{T,C,E,P,R}
    configuration::C
    envelope::E
    prefix::P
    curl::NTuple{3,R}
    history::Base.RefValue{_PencilAntennaPhase{T}}
end

_pencil_empty_antenna_phase(::Type{T}) where {T} = (
    time_before = zero(T),
    integral = zero(_PencilAntennaQ),
    work = HybridPlasmaPIC._empty_antenna_work(),
)

_pencil_antenna_input(::Nothing, ::DistributedFourierGrid) = nothing
function _pencil_antenna_input(antenna, g::DistributedFourierGrid{T}) where {T}
    antenna isa NamedTuple &&
        all(k -> haskey(antenna, k), (:mode, :cosine, :sine)) &&
        all(k -> k in (:mode, :cosine, :sine, :envelope), keys(antenna)) || throw(
        ArgumentError(
            "distributed hybrid antenna needs mode, cosine and sine with optional envelope",
        ),
    )
    mode = antenna.mode
    mode isa NTuple{3,Integer} ||
        throw(ArgumentError("distributed hybrid antenna mode must contain three integers"))
    for d = 1:3
        maxmode = (g.n[d] - 1) ÷ 2
        -maxmode <= mode[d] <= maxmode || throw(
            ArgumentError(
                "distributed hybrid antenna mode exceeds the odd-derivative band on axis $d",
            ),
        )
    end
    for a in (antenna.cosine, antenna.sine)
        a isa NTuple{3,T} && all(isfinite, a) || throw(
            ArgumentError(
                "distributed hybrid antenna amplitudes must be finite grid-precision triples",
            ),
        )
    end
    pulse = HybridPlasmaPIC._antenna_linear_envelope(get(antenna, :envelope, nothing), T)
    envelope = pulse === nothing ? nothing : (times = pulse.times, gains = pulse.gains)
    return (
        mode = map(Int, mode),
        cosine = antenna.cosine,
        sine = antenna.sine,
        envelope = envelope,
    )
end

_pencil_hybrid_antenna(::Nothing, ::DistributedFourierGrid) = nothing
function _pencil_hybrid_antenna(configuration, g::DistributedFourierGrid{T}) where {T}
    pulse = HybridPlasmaPIC._antenna_linear_envelope(configuration.envelope, T)
    prefix = pulse === nothing ? nothing : copy(pulse.prefix)
    fields = ntuple(_ -> HybridPlasmaPIC.distributed_field(g), 3)
    return _PencilHybridAntenna(
        configuration,
        pulse,
        prefix,
        fields,
        Ref(_pencil_empty_antenna_phase(T)),
    )
end

_pencil_antenna_arrays(::Nothing) = ()
_pencil_antenna_arrays(source::_PencilHybridAntenna) = source.curl
_pencil_antenna_metadata(::Nothing) = ()
function _pencil_antenna_metadata(source::_PencilHybridAntenna)
    source.envelope === nothing && return ()
    return (
        HybridPlasmaPIC._antenna_envelope_arrays(source.envelope)...,
        source.configuration.envelope.times,
        source.configuration.envelope.gains,
        source.prefix,
    )
end
_pencil_antenna_history(::Nothing) = nothing
_pencil_antenna_history(source::_PencilHybridAntenna) = source.history[]

function _pencil_antenna_configuration(source::_PencilHybridAntenna)
    c, pulse = source.configuration, source.envelope
    if pulse !== nothing
        isequal(pulse.times, c.envelope.times) &&
            isequal(pulse.gains, c.envelope.gains) &&
            isequal(pulse.prefix, source.prefix) ||
            throw(ArgumentError("distributed hybrid antenna envelope cache changed"))
    end
    return c
end

_pencil_antenna_active(c) = any(!iszero, c.mode) && any(!iszero, (c.cosine..., c.sine...))

function _pencil_antenna_check_curl(source::_PencilHybridAntenna, stored)
    all(a -> all(isfinite, a), stored) ||
        throw(ArgumentError("distributed hybrid antenna needs a finite stored curl"))
    (_pencil_antenna_active(source.configuration) || all(a -> all(iszero, a), stored)) ||
        throw(ArgumentError("distributed hybrid inactive antenna must have zero curl"))
    return nothing
end

function _pencil_prepare_antenna!(model::DistributedHybrid{T}, context) where {T}
    source = model._antenna
    source === nothing && return nothing
    c, g = source.configuration, model.g
    _pencil_antenna_active(c) || return nothing
    # The pressure/Ohm staging code clears these arrays before using them.
    profile = model._lapJ
    comm = g.fft.comm
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "owned antenna mode") do
        views = map(PencilArrays.global_view, profile)
        owned = PencilArrays.range_local(profile[1], PencilArrays.LogicalOrder())
        period = Int128(g.count)
        denominator = BigInt(period)
        # Modular numerators use the common integer cell count. The largest
        # term is below count*n[d]/2, which leaves room for three Int128 terms.
        stride = ntuple(d -> Int128(c.mode[d]) * (period ÷ g.n[d]), 3)
        exact = HybridPlasmaPIC._exact_rational
        cosine, sine = map(exact, c.cosine), map(exact, c.sine)
        for I in CartesianIndices(owned)
            turn = mod(sum(stride[d] * (I[d] - 1) for d = 1:3), period)
            centered = turn > period ÷ 2 ? turn - period : turn
            argument = HybridPlasmaPIC._from_exact(T, BigInt(2 * centered) // denominator)
            s, a = sincospi(argument)
            qs, qa = exact(s), exact(a)
            for d = 1:3
                value = HybridPlasmaPIC._from_exact(T, cosine[d] * qa + sine[d] * qs)
                isfinite(value) ||
                    throw(ArgumentError("distributed hybrid antenna profile exceeds grid range"))
                views[d][I] = value
            end
        end
    end
    SpectralOperators.curl!(source.curl, profile, g)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "owned antenna curl") do
        _pencil_antenna_check_curl(source, map(parent, source.curl))
    end
end

function _pencil_antenna_factor(source::_PencilHybridAntenna, start, finish, dt)
    pulse = source.envelope
    return pulse === nothing ? dt :
           HybridPlasmaPIC._antenna_integral(pulse, finish) -
           HybridPlasmaPIC._antenna_integral(pulse, start)
end

_pencil_exact_antenna_factor(value::_PencilAntennaQ) = value
_pencil_exact_antenna_factor(value) = HybridPlasmaPIC._exact_rational(value)

function _pencil_check_antenna_history(source::_PencilHybridAntenna{T}, h, time, step, dt) where {T}
    h isa _PencilAntennaPhase{T} &&
        denominator(h.integral) > 0 &&
        all(v -> denominator(v) > 0, values(h.work)) ||
        throw(ArgumentError("invalid distributed hybrid antenna source history"))
    if step == 0
        isequal(h, _pencil_empty_antenna_phase(T)) ||
            throw(ArgumentError("initial distributed hybrid antenna history must be empty"))
        return nothing
    end
    start, work = h.time_before, h.work
    isfinite(start) &&
        zero(T) <= start < time &&
        isequal(start + dt, time) &&
        (step == 1 ? isequal(start, zero(T)) : start > zero(T)) ||
        throw(ArgumentError("distributed hybrid antenna interval differs from the main clock"))
    factor = _pencil_antenna_factor(source, start, time, dt)
    h.integral == _pencil_exact_antenna_factor(factor) &&
        work.energy_before >= 0 &&
        work.energy_after >= 0 &&
        work.total == work.previous + (work.energy_after - work.energy_before) &&
        (step > 1 || iszero(work.previous)) &&
        (
            (!iszero(factor) && _pencil_antenna_active(source.configuration)) ||
            work.energy_after == work.energy_before
        ) || throw(
        ArgumentError("distributed hybrid antenna work does not close on its source interval"),
    )
    return nothing
end

function _pencil_hybrid_validate_antenna(model)
    source = model._antenna
    source === nothing && return nothing
    _pencil_antenna_check_curl(source, map(parent, source.curl))
    return _pencil_check_antenna_history(
        source,
        source.history[],
        model.time[],
        model.step[],
        model.last_dt[],
    )
end

_pencil_initial_antenna_history(::Nothing) = nothing
_pencil_initial_antenna_history(::_PencilHybridAntenna{T}) where {T} =
    _pencil_empty_antenna_phase(T)
_pencil_publish_antenna!(::Nothing, ::Nothing) = nothing
_pencil_publish_antenna!(source::_PencilHybridAntenna{T}, h::_PencilAntennaPhase{T}) where {T} =
    (source.history[] = h; nothing)

function _pencil_step_antenna!(model, dt, clock, context)
    source = model._antenna
    source === nothing && return nothing
    comm = model.g.fft.comm
    start, finish = model.time[], clock[1]
    factor = _pencil_antenna_factor(source, start, finish, dt)
    active = _pencil_antenna_active(source.configuration) && !iszero(factor)
    sums = _pencil_exact_sum(
        comm,
        context,
        "antenna magnetic field and work",
        "global antenna work",
        (zero(_PencilAntennaQ), zero(_PencilAntennaQ)),
        (a, b) -> map(+, a, b),
    ) do
        fields = map(parent, model._candidate.B)
        before = HybridPlasmaPIC._antenna_magnetic_energy(fields, model.g)
        if active
            curl = map(parent, source.curl)
            for c = 1:3, i in eachindex(fields[c], curl[c])
                fields[c][i] =
                    HybridPlasmaPIC._antenna_update_value(fields[c][i], curl[c][i], factor)
            end
        end
        after = active ? HybridPlasmaPIC._antenna_magnetic_energy(fields, model.g) : before
        (before, after)
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "completed antenna history") do
        before, after = sums
        previous = source.history[].work.total
        work = (
            energy_before = before,
            energy_after = after,
            previous = previous,
            total = previous + (after - before),
        )
        h = (time_before = start, integral = _pencil_exact_antenna_factor(factor), work = work)
        _pencil_check_antenna_history(source, h, finish, clock[2], dt)
        h
    end
end

function _pencil_validate_saved_antenna(model, magnetic, h, time, step, dt, context)
    source = model._antenna
    source === nothing && return nothing
    comm = model.g.fft.comm
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "carried antenna history") do
        _pencil_check_antenna_history(source, h, time, step, dt)
    end
    step == 0 && return nothing
    energy = _pencil_exact_scalar_sum(
        comm,
        context,
        "owned antenna endpoint energy",
        "global antenna endpoint energy",
    ) do
        HybridPlasmaPIC._antenna_magnetic_energy(magnetic, model.g)
    end
    energy == h.work.energy_after || throw(
        ArgumentError("distributed hybrid antenna work disagrees with the carried magnetic field"),
    )
    return nothing
end

"""
    antenna_work(model::DistributedHybrid)

Collectively return exact signed work from the configured antenna into the
magnetic field and its opposite external reservoir change. The last nominal
clock interval and signed envelope integral are retained across restart.
"""
function HybridPlasmaPIC.antenna_work(model::DistributedHybrid)
    context = "Distributed hybrid antenna diagnostic"
    _pencil_hybrid_agreement(model, model.owners, context)
    source = model._antenna
    source === nothing && throw(ArgumentError("distributed hybrid has no configured antenna"))
    history = source.history[]
    work = history.work
    _pencil_validate_saved_antenna(
        model,
        map(parent, model.fields.B),
        history,
        model.time[],
        model.step[],
        model.last_dt[],
        context,
    )
    return (
        last = work.energy_after - work.energy_before,
        total = deepcopy(work.total),
        reservoir_change = -work.total,
        time = model.time[],
        steps = model.step[],
        time_before = history.time_before,
        last_envelope_integral = deepcopy(history.integral),
    )
end
