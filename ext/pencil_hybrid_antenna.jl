const _PencilAntennaQ = Rational{BigInt}
const _PencilAntennaPhase{T} = NamedTuple{
    (:time_before, :integral, :work),
    Tuple{T,_PencilAntennaQ,HybridPlasmaPIC._AntennaHybridWork},
}
const _PencilReservoirAntennaPhase{T} = NamedTuple{
    (:time_before, :integral, :work, :reservoir),
    Tuple{
        T,
        _PencilAntennaQ,
        HybridPlasmaPIC._AntennaHybridWork,
        HybridPlasmaPIC._AntennaReservoirReceipt,
    },
}

mutable struct _PencilAntennaReservoirFields{R}
    const before::NTuple{3,R}
    const staged_before::NTuple{3,R}
end

mutable struct _PencilHybridAntenna{T,R} <: _PencilAntenna
    const configuration::NamedTuple
    const envelope::Union{Nothing,HybridPlasmaPIC._AntennaLinearEnvelope{T}}
    const curl::NTuple{3,R}
    const history::Base.RefValue{Union{_PencilAntennaPhase{T},_PencilReservoirAntennaPhase{T}}}
    const reservoir::Union{Nothing,_PencilAntennaReservoirFields{R}}
    const supply_power::HybridPlasmaPIC._AntennaSupplyPower
end

_pencil_empty_antenna_phase(::Type{T}) where {T} = (
    time_before = zero(T),
    integral = zero(_PencilAntennaQ),
    work = HybridPlasmaPIC._empty_antenna_work(),
)

function _pencil_empty_antenna_phase(::Type{T}, config) where {T}
    phase = _pencil_empty_antenna_phase(T)
    config === nothing && return phase
    z = zero(_PencilAntennaQ)
    receipt =
        HybridPlasmaPIC._AntennaReservoirReceipt((config.polarity, config.polarity, z, z, false))
    return merge(phase, (reservoir = receipt,))
end

_pencil_antenna_input(::Nothing, ::DistributedFourierGrid) = nothing
function _pencil_antenna_input(antenna, g::DistributedFourierGrid{T}) where {T}
    antenna isa NamedTuple &&
        all(k -> haskey(antenna, k), (:mode, :cosine, :sine)) &&
        all(
            k -> k in (:mode, :cosine, :sine, :envelope, :reservoir, :reservoir_power),
            keys(antenna),
        ) || throw(
        ArgumentError(
            "distributed hybrid antenna needs mode, cosine and sine with optional envelope, reservoir and reservoir_power",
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
    base =
        (mode = map(Int, mode), cosine = antenna.cosine, sine = antenna.sine, envelope = envelope)
    reservoir =
        HybridPlasmaPIC._antenna_reservoir_configuration(get(antenna, :reservoir, nothing), T)
    power = HybridPlasmaPIC._antenna_reservoir_power(get(antenna, :reservoir_power, nothing))
    powered = HybridPlasmaPIC._antenna_powered(power)
    if reservoir === nothing
        powered && throw(ArgumentError("antenna reservoir power requires a finite reservoir"))
        return base
    end
    config = merge(base, (reservoir = reservoir,))
    return powered ?
           merge(config, (reservoir_power = HybridPlasmaPIC._antenna_power_record(power),)) : config
end

_pencil_hybrid_antenna(::Nothing, ::DistributedFourierGrid) = nothing
function _pencil_hybrid_antenna(configuration, g::DistributedFourierGrid{T}) where {T}
    pulse = HybridPlasmaPIC._antenna_linear_envelope(configuration.envelope, T)
    fields = ntuple(_ -> HybridPlasmaPIC.distributed_field(g), 3)
    config = get(configuration, :reservoir, nothing)
    reservoir =
        config === nothing ? nothing :
        _PencilAntennaReservoirFields(
            ntuple(_ -> HybridPlasmaPIC.distributed_field(g), 3),
            ntuple(_ -> HybridPlasmaPIC.distributed_field(g), 3),
        )
    power = HybridPlasmaPIC._antenna_reservoir_power(get(configuration, :reservoir_power, nothing))
    history = _pencil_empty_antenna_phase(T, config)
    return _PencilHybridAntenna{T,eltype(fields)}(
        configuration,
        pulse,
        fields,
        Ref{Union{_PencilAntennaPhase{T},_PencilReservoirAntennaPhase{T}}}(history),
        reservoir,
        power,
    )
end

_pencil_antenna_owned_operands(::Nothing) = nothing
function _pencil_antenna_owned_operands(source::_PencilHybridAntenna)
    reservoir = source.reservoir
    curl = map(parent, source.curl)
    return reservoir === nothing ? (; curl) : (; curl, before = map(parent, reservoir.before))
end
_pencil_antenna_history(::Nothing) = nothing
_pencil_antenna_history(source::_PencilHybridAntenna) = source.history[]

# Validate during collective configuration agreement, before the ranks can
# choose different field or reservoir branches from unequal cached integrals.
function _pencil_bound_antenna(source::_PencilHybridAntenna)
    pulse, power = source.envelope, source.supply_power
    HybridPlasmaPIC._validate_linear_envelope(pulse)
    HybridPlasmaPIC._validate_linear_envelope(power)
    config = source.configuration
    knots = pulse === nothing ? nothing : (times = pulse.times, gains = pulse.gains)
    isequal(config.envelope, knots) ||
        throw(ArgumentError("distributed antenna envelope differs from its knots"))
    if HybridPlasmaPIC._antenna_powered(power)
        isequal(config.reservoir_power, HybridPlasmaPIC._antenna_power_record(power)) ||
            throw(ArgumentError("distributed antenna supply differs from its schedule"))
    end
    return config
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
    g = model.g
    _pencil_antenna_active(source.configuration) || return nothing
    (; mode, cosine, sine) = source.configuration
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
        stride = ntuple(d -> Int128(mode[d]) * (period ÷ g.n[d]), 3)
        exact = HybridPlasmaPIC._exact_rational
        even, odd = map(exact, cosine), map(exact, sine)
        for I in CartesianIndices(owned)
            turn = mod(sum(stride[d] * (I[d] - 1) for d = 1:3), period)
            centered = turn > period ÷ 2 ? turn - period : turn
            argument = HybridPlasmaPIC._from_exact(T, BigInt(2 * centered) // denominator)
            s, a = sincospi(argument)
            qs, qa = exact(s), exact(a)
            for d = 1:3
                value = HybridPlasmaPIC._from_exact(T, even[d] * qa + odd[d] * qs)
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

_pencil_antenna_powered(config) = haskey(config, :reservoir_power)

_pencil_antenna_supplied(source::_PencilHybridAntenna, time) =
    HybridPlasmaPIC._antenna_power_supplied(source.supply_power, time)

function _pencil_antenna_reservoir_energy(source::_PencilHybridAntenna, time, work)
    config = source.configuration
    balance = config.reservoir.energy - work
    return _pencil_antenna_powered(config) ? balance + _pencil_antenna_supplied(source, time) :
           balance
end

function _pencil_check_antenna_history(source::_PencilHybridAntenna, h, time, step, dt)
    T = eltype(source.curl[1])
    config = get(source.configuration, :reservoir, nothing)
    phase = config === nothing ? _PencilAntennaPhase{T} : _PencilReservoirAntennaPhase{T}
    h isa phase && denominator(h.integral) > 0 && all(v -> denominator(v) > 0, values(h.work)) ||
        throw(ArgumentError("invalid distributed hybrid antenna source history"))
    if step == 0
        isequal(h, _pencil_empty_antenna_phase(T, config)) ||
            throw(ArgumentError("initial distributed hybrid antenna history must be empty"))
        return nothing
    end
    start, work = h.time_before, h.work
    minimum_start = HybridPlasmaPIC._resolved_clock_lower_bound(T, step - 1)
    isfinite(start) &&
        zero(T) <= start < time &&
        isequal(start + dt, time) &&
        (step == 1 ? isequal(start, zero(T)) : start >= minimum_start) ||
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
    if h isa _PencilReservoirAntennaPhase{T}
        r = h.reservoir
        valid_polarity = (Int8(-1), Int8(1))
        _pencil_antenna_reservoir_energy(source, start, work.previous) >= 0 &&
            _pencil_antenna_reservoir_energy(source, time, work.total) >= 0 &&
            r.polarity_before in valid_polarity &&
            r.polarity_after in valid_polarity &&
            denominator(r.impulse) > 0 &&
            denominator(r.ideal_work) > 0 &&
            (step > 1 || r.polarity_before == config.polarity) ||
            throw(ArgumentError("invalid distributed antenna reservoir energy or polarity history"))
    end
    if step > 1 && (
        !_pencil_antenna_active(source.configuration) ||
        HybridPlasmaPIC._antenna_prior_idle(source.envelope, start, step)
    )
        iszero(work.previous) ||
            throw(ArgumentError("idle distributed antenna has prior magnetic work"))
        config === nothing ||
            h.reservoir.polarity_before == config.polarity ||
            throw(ArgumentError("idle distributed antenna changed the reservoir polarity"))
    end
    return nothing
end

# The previous work determines the available amplitude and hence which
# collective rounding branch runs. Local energy identities alone allow two
# ranks to carry different, individually consistent histories.
function _pencil_agree_antenna_history(model, h, time, step, dt, context)
    return _agree_configuration(model.g.fft.comm, context) do
        _pencil_check_antenna_history(model._antenna, h, time, step, dt)
        h
    end
end

_pencil_initial_antenna_history(::Nothing) = nothing
function _pencil_initial_antenna_history(source::_PencilHybridAntenna)
    return _pencil_empty_antenna_phase(
        eltype(source.curl[1]),
        get(source.configuration, :reservoir, nothing),
    )
end

_pencil_publish_antenna!(::Nothing, ::Nothing) = nothing
function _pencil_publish_antenna!(source::_PencilHybridAntenna, h)
    source.history[] = h
    return nothing
end

_pencil_publish_antenna_step!(::Nothing, ::Nothing, reset) = nothing
function _pencil_publish_antenna_step!(source::_PencilHybridAntenna, h, reset)
    reservoir = source.reservoir
    if reservoir !== nothing
        before = map(parent, reservoir.before)
        if reset
            foreach(a -> fill!(a, zero(eltype(a))), before)
        else
            foreach(copyto!, before, map(parent, reservoir.staged_before))
        end
    end
    return _pencil_publish_antenna!(source, h)
end

function _pencil_step_antenna!(model, dt, clock, context)
    source = model._antenna
    source === nothing && return nothing
    comm = model.g.fft.comm
    start, finish = model.time[], clock[1]
    _pencil_agree_antenna_history(
        model,
        source.history[],
        start,
        model.step[],
        model.last_dt[],
        context,
    )
    factor = _pencil_antenna_factor(source, start, finish, dt)
    if source.reservoir !== nothing
        return _pencil_step_antenna_reservoir!(model, source, factor, start, clock, dt, context)
    end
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

# The midpoint pair uses the opening B. Prescribed drive validation uses
# the endpoint B. Only the three exact global scalars cross MPI.
function _pencil_antenna_measures(model, B, curl, factor, context)
    return _pencil_exact_sum(
        model.g.fft.comm,
        context,
        "owned antenna operands",
        "global antenna operands",
        ntuple(_ -> zero(_PencilAntennaQ), 3),
        (a, b) -> map(+, a, b),
    ) do
        Q = HybridPlasmaPIC._exact_rational
        volume = prod(Q, model.g.dx)
        magnetic = volume * HybridPlasmaPIC._field_square_sum_exact(B) / 2
        iszero(factor) && return (magnetic, zero(_PencilAntennaQ), zero(_PencilAntennaQ))
        overlap = HybridPlasmaPIC._antenna_overlap(B, curl, volume)
        norm_squared = volume * HybridPlasmaPIC._field_square_sum_exact(curl)
        return (magnetic, overlap, norm_squared)
    end
end

function _pencil_antenna_reservoir_materialize!(
    model,
    out,
    before,
    curl,
    impulse,
    toward_zero,
    context,
)
    return _pencil_exact_scalar_sum(
        model.g.fft.comm,
        context,
        "owned antenna field and rounded energy",
        "global rounded antenna energy",
    ) do
        HybridPlasmaPIC._antenna_reservoir_field!(out, before, curl, impulse, toward_zero)
        HybridPlasmaPIC._antenna_magnetic_energy(out, model.g)
    end
end

function _pencil_antenna_reservoir_map!(
    model::DistributedHybrid{T},
    out,
    operands,
    factor,
    energy,
    polarity,
    context,
) where {T}
    comm = model.g.fft.comm
    before, curl = operands.before, operands.curl
    magnetic, overlap, norm_squared = _pencil_antenna_measures(model, before, curl, factor, context)
    impulse, polarity_after, ideal_work =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "antenna midpoint") do
            if iszero(factor)
                z = zero(_PencilAntennaQ)
                return z, polarity, z
            end
            HybridPlasmaPIC._antenna_reservoir_midpoint(
                T,
                factor,
                energy,
                polarity,
                overlap,
                norm_squared,
            )
        end
    if iszero(impulse)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "zero antenna impulse") do
            foreach(copyto!, out, before)
        end
        receipt = HybridPlasmaPIC._AntennaReservoirReceipt((
            polarity,
            polarity_after,
            impulse,
            ideal_work,
            false,
        ),)
        return magnetic, magnetic, receipt
    end
    after =
        _pencil_antenna_reservoir_materialize!(model, out, before, curl, impulse, false, context)
    # Nearest rounding can spend more than the available energy. This branch
    # is global, and rounding every changed magnitude down bounds the exact
    # midpoint solution's magnetic energy without clipping the reservoir.
    bounded = after - magnetic > energy
    if bounded
        after =
            _pencil_antenna_reservoir_materialize!(model, out, before, curl, impulse, true, context)
    end
    after - magnetic <= energy ||
        throw(ArgumentError("distributed antenna update exceeds its available reservoir energy"))
    receipt = HybridPlasmaPIC._AntennaReservoirReceipt((
        polarity,
        polarity_after,
        impulse,
        ideal_work,
        bounded,
    ),)
    return magnetic, after, receipt
end

function _pencil_step_antenna_reservoir!(model, source, factor, start, clock, dt, context)
    previous = source.history[]
    fields = map(parent, model._candidate.B)
    before = map(parent, source.reservoir.staged_before)
    operands = (; curl = map(parent, source.curl), before)
    comm = model.g.fft.comm
    energy, integral =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "antenna reservoir staging") do
            foreach(copyto!, before, fields)
            available = _pencil_antenna_reservoir_energy(source, clock[1], previous.work.total)
            return available, _pencil_exact_antenna_factor(factor)
        end
    energy_before, energy_after, receipt = _pencil_antenna_reservoir_map!(
        model,
        fields,
        operands,
        integral,
        energy,
        previous.reservoir.polarity_after,
        context,
    )
    return HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "completed antenna reservoir history",
    ) do
        work = (;
            energy_before,
            energy_after,
            previous = previous.work.total,
            total = previous.work.total + (energy_after - energy_before),
        )
        h = (time_before = start, integral = integral, work = work, reservoir = receipt)
        _pencil_check_antenna_history(source, h, clock[1], clock[2], dt)
        h
    end
end

function _pencil_validate_saved_antenna(model, magnetic, h, time, step, dt, context, operands)
    source = model._antenna
    source === nothing && return nothing
    history = _pencil_agree_antenna_history(model, h, time, step, dt, context)
    if source.reservoir !== nothing
        return _pencil_validate_saved_antenna_reservoir(
            model,
            source,
            magnetic,
            history,
            time,
            step,
            context,
            operands,
        )
    end
    step == 0 && return nothing
    factor = history.integral
    energy, overlap, norm_squared =
        _pencil_antenna_measures(model, magnetic, operands.curl, factor, context)
    energy == history.work.energy_after || throw(
        ArgumentError("distributed hybrid antenna work disagrees with the carried magnetic field"),
    )
    HybridPlasmaPIC._antenna_opening_energy_possible(
        model.g,
        history.work,
        factor,
        overlap,
        norm_squared,
    ) || throw(ArgumentError("distributed antenna opening energy disagrees with the drive"))
    HybridPlasmaPIC._validate_antenna_magnetic_grid(model.g, history.work)
    return nothing
end

function _pencil_validate_saved_antenna_reservoir(
    model,
    source,
    magnetic,
    h::_PencilReservoirAntennaPhase,
    time,
    step,
    context,
    operands,
)
    comm = model.g.fft.comm
    energy =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "saved antenna reservoir operands") do
            if step == 0
                all(a -> all(x -> isequal(x, zero(eltype(a))), a), operands.before) || throw(
                    ArgumentError("initial antenna reservoir pre-source fields must be empty"),
                )
            end
            return _pencil_antenna_reservoir_energy(source, time, h.work.previous)
        end
    step == 0 && return nothing
    # RK4 overwrites these detached pencils before it next reads them.
    out = map(parent, model._Btmp)
    before, after, receipt = _pencil_antenna_reservoir_map!(
        model,
        out,
        operands,
        h.integral,
        energy,
        h.reservoir.polarity_before,
        context,
    )
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "saved antenna reservoir replay") do
        before == h.work.energy_before &&
            after == h.work.energy_after &&
            isequal(receipt, h.reservoir) &&
            all(isequal(a, b) for (a, b) in zip(out, magnetic)) || throw(
            ArgumentError("saved antenna reservoir disagrees with its represented field update"),
        )
        HybridPlasmaPIC._validate_antenna_magnetic_grid(model.g, h.work)
        nothing
    end
end

"""
    antenna_work(model::DistributedHybrid)

Collectively return exact signed work from the configured antenna into the
magnetic field and its opposite external reservoir change. The last nominal
clock interval and signed envelope integral are retained across restart.
A finite reservoir also reports remaining energy, polarity, the last magnetic
impulse and rounding work, and whether the global energy guard used directed rounding.
With constant or scheduled reservoir power, the receipt includes the last
and cumulative energy supplied on the represented source clock.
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
        _pencil_antenna_owned_operands(source),
    )
    result = (
        last = work.energy_after - work.energy_before,
        total = deepcopy(work.total),
        reservoir_change = -work.total,
        time = model.time[],
        steps = model.step[],
        time_before = history.time_before,
        last_envelope_integral = deepcopy(history.integral),
    )
    source.reservoir === nothing && return result
    r = history.reservoir
    config = source.configuration
    time = model.time[]
    result = merge(
        result,
        (
            reservoir_energy = _pencil_antenna_reservoir_energy(source, time, work.total),
            reservoir_polarity = r.polarity_after,
            last_magnetic_impulse = deepcopy(r.impulse),
            last_rounding_work = result.last - r.ideal_work,
            bounded_rounding = r.bounded_rounding,
        ),
    )
    _pencil_antenna_powered(config) || return result
    supplied = _pencil_antenna_supplied(source, time)
    return merge(
        result,
        (
            reservoir_change = supplied - work.total,
            last_reservoir_supply = supplied -
                                    _pencil_antenna_supplied(source, history.time_before),
            cumulative_reservoir_supply = supplied,
        ),
    )
end
