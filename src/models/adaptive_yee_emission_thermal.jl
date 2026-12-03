function _aep_thermal_inflow_configuration(::Type{T}, input, boundary, topology) where {T}
    input === nothing && return nothing
    boundary === :open || throw(ArgumentError("thermal_inflow requires particle_boundary=:open"))
    input isa NamedTuple &&
        haskey(input, :seed) &&
        haskey(input, :sources) &&
        all(k -> k in (:seed, :sources, :max_births), keys(input)) ||
        throw(ArgumentError("thermal_inflow requires seed and sources, with optional max_births"))
    input.seed isa Integer || throw(ArgumentError("thermal inflow seed must be an integer"))
    seed = _nonnegative_uint64("thermal inflow seed", input.seed)
    max_births =
        _require_positive_intlike("thermal inflow max_births", get(input, :max_births, 4096))
    input.sources isa Union{Tuple,AbstractVector} && !isempty(input.sources) ||
        throw(ArgumentError("thermal inflow requires an ordered nonempty list of sources"))
    input.sources isa AbstractVector && Base.require_one_based_indexing(input.sources)
    sources = map(Tuple(input.sources)) do source
        required = (:population, :axis, :side, :flux, :weight, :temperature)
        source isa NamedTuple &&
            all(k -> haskey(source, k), required) &&
            all(k -> k in (required..., :drift, :tag), keys(source)) || throw(
            ArgumentError(
                "thermal inflow source requires population, axis, side, flux, weight and temperature",
            ),
        )
        source.population isa Integer && 1 <= source.population <= typemax(Int) ||
            throw(ArgumentError("thermal inflow population must be a positive Int index"))
        source.axis isa Integer && 1 <= source.axis <= 3 ||
            throw(ArgumentError("thermal inflow axis must be 1, 2 or 3"))
        axis = Int(source.axis)
        topology.periodic_axes[axis] &&
            throw(ArgumentError("thermal inflow requires a PEC face on the source axis"))
        side = source.side === :lower ? 1 : source.side === :upper ? 2 : 0
        side != 0 || throw(ArgumentError("thermal inflow side must be :lower or :upper"))
        source.flux isa _YeeThermalFlux && isfinite(source.flux) && _stored_positive(source.flux) ||
            throw(ArgumentError("thermal face weight flux must be finite and positive"))
        weight = _require_finite_positive_real("thermal marker weight", source.weight, T)
        source.temperature isa NTuple{3,Real} ||
            throw(ArgumentError("thermal inflow requires three Cartesian thermal energies"))
        temperature = map(
            x -> _require_finite_positive_real("thermal inflow temperature", x, T),
            source.temperature,
        )
        drift = get(source, :drift, (zero(T), zero(T)))
        drift isa NTuple{2,Real} ||
            throw(ArgumentError("thermal inflow drift requires two tangential velocities"))
        drift = map(x -> _require_finite_real("thermal inflow drift", x, T), drift)
        tag = get(source, :tag, UInt32(0))
        tag isa Integer && 0 <= tag <= typemax(UInt32) ||
            throw(ArgumentError("thermal inflow tag must fit in UInt32"))
        all(d -> nextfloat(zero(T)) < topology.L[d], _aep_inflow_tangents(axis)) ||
            throw(ArgumentError("thermal inflow face has no representable tangential interior"))
        return _AdaptiveYeeThermalSource{T}((
            Int(source.population),
            axis,
            side,
            _exact_rational(source.flux),
            weight,
            temperature,
            drift,
            UInt32(tag),
        ))
    end
    return _AdaptiveYeeThermalInflow{T}(seed, max_births, sources)
end

_aep_inflow_tangents(axis) = axis == 1 ? (2, 3) : axis == 2 ? (1, 3) : (1, 2)

_aep_thermal_inflow_populations(::Nothing, species) = nothing
function _aep_thermal_inflow_populations(inflow, species)
    all(source -> source.population <= length(species), inflow.sources) ||
        throw(ArgumentError("thermal inflow source names a missing population"))
    return nothing
end

function _aep_thermal_schedule(inflow, topology, step, h)
    lengths = map(_exact_rational, topology.L)
    return map(inflow.sources) do source
        a, b = _aep_inflow_tangents(source.axis)
        weight = _exact_rational(source.weight)
        per_step = h * lengths[a] * lengths[b] * source.flux / weight
        requested = step * per_step
        count = floor(BigInt, requested)
        previous = step == 0 ? BigInt(0) : floor(BigInt, requested - per_step)
        (; count, previous, carry = (requested - count) * weight)
    end
end

# Separate the adaptive velocity and position streams from each other and
# from 1D Yee inflow. The channel and birth ordinal survive grouping/regrid.
const _AEP_THERMAL_VELOCITY_SEED = 0x6165705f76656c31
const _AEP_THERMAL_POSITION_SEED = 0x6165705f706f7331

function _aep_thermal_face_position(::Type{T}, rng, length) where {T}
    u = (Float64(rand(rng, UInt64) >> 12) + 0.5) * 0x1p-52
    point = _from_exact(T, _exact_rational(u) * _exact_rational(length))
    # Interior rounding keeps a full-face sample on its chosen face even
    # when the closest grid value would lie on a tangent wall or seam.
    return clamp(point, nextfloat(zero(T)), prevfloat(length))
end

function _aep_thermal_birth(::Type{T}, seed, source, channel, draw, mass, topology) where {T}
    n = source.axis
    a, b = _aep_inflow_tangents(n)
    frame = (
        side = source.side,
        temperature = (source.temperature[n], source.temperature[a], source.temperature[b]),
        drift = source.drift,
    )
    normal, tangent_a, tangent_b = _ye_thermal_velocity(
        T,
        _combine_seed(seed, _AEP_THERMAL_VELOCITY_SEED),
        frame,
        channel,
        draw,
        mass,
    )
    velocity = ntuple(d -> d == n ? normal : d == a ? tangent_a : tangent_b, 3)
    stream = _combine_seed(_combine_seed(seed, _AEP_THERMAL_POSITION_SEED), UInt64(channel))
    rng = Random.Xoshiro(_combine_seed(stream, UInt64(draw)))
    lengths = topology.L
    wall = source.side == 1 ? zero(T) : lengths[n]
    position_a = _aep_thermal_face_position(T, rng, lengths[a])
    position_b = _aep_thermal_face_position(T, rng, lengths[b])
    position = ntuple(d -> d == n ? wall : d == a ? position_a : position_b, 3)
    return (
        population = source.population,
        position = position,
        velocity = velocity,
        weight = source.weight,
        tag = source.tag,
    )
end

function _aep_thermal_birth_count(schedule)
    return sum(phase -> phase.count - phase.previous, schedule; init = BigInt(0))
end

function _aep_thermal_birth_rows(model::AdaptiveYeeEMPIC{T}, species, schedule) where {T}
    inflow, topology = model._thermal_inflow, model.coupling.topology
    channels = Iterators.map(enumerate(zip(inflow.sources, schedule))) do (channel, entry)
        source, phase = entry
        mass = _exact_rational(species[source.population].m)
        return (
            _aep_thermal_birth(T, inflow.seed, source, channel, draw, mass, topology) for
            draw = (phase.previous+1):phase.count
        )
    end
    return Iterators.flatten(channels)
end

function _aep_new_opening_trace(model::AdaptiveYeeEMPIC{T}, first, count) where {T}
    model._thermal_inflow === nothing && return nothing
    return _AdaptiveYeeOpeningTrace(first, Vector{_AdaptiveYeeOpeningBatch{T}}(undef, count))
end

function _aep_trace_rows(trace, step)
    1 <= trace.first_step <= step || return ()
    i = step - trace.first_step + 1
    return i <= length(trace.batches) ? trace.batches[i].rows : ()
end

function _aep_recent_opening_rows(emission, trace)
    return trace === nothing ? emission.opening :
           Iterators.flatten(batch.rows for batch in trace.batches)
end

function _aep_recent_emission_count(emission, trace)
    return trace === nothing ? length(emission.opening) :
           sum(batch -> BigInt(length(batch.rows)), trace.batches; init = BigInt(0))
end

function _aep_inflow_schedule_receipt(model, step, dt)
    schedule = _aep_thermal_schedule(
        model._thermal_inflow,
        model.coupling.topology,
        step,
        _exact_rational(dt),
    )
    return map(phase -> (; phase.count, phase.carry), schedule)
end

function _aep_same_emission(a, b)
    return typeof(a) === typeof(b) &&
           all(name -> isequal(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
end

function _aep_validate_thermal_openings(
    model::AdaptiveYeeEMPIC{T},
    state,
    species,
    trace,
    report,
    step,
    dt;
    replay,
) where {T}
    inflow = model._thermal_inflow
    if inflow === nothing || step == 0
        trace === nothing ||
            throw(ArgumentError("adaptive EMPIC has thermal openings outside its active phase"))
        return nothing
    end
    _aep_thermal_inflow_populations(inflow, species)
    first_step = report === nothing ? step : report.field.start_step + 1
    n = report === nothing ? 1 : report.field.substeps
    trace isa _AdaptiveYeeOpeningTrace{T} &&
        trace.first_step == first_step &&
        length(trace.batches) == n &&
        Base.checked_add(first_step - 1, n) == step ||
        throw(ArgumentError("adaptive EMPIC thermal openings differ from the accepted phase"))
    last_rows = last(trace.batches).rows
    state.opening_step == (isempty(last_rows) ? 0 : step) &&
        length(state.opening) == length(last_rows) &&
        all(pair -> _aep_same_emission(pair...), zip(state.opening, last_rows)) ||
        throw(ArgumentError("adaptive EMPIC last opening differs from its thermal trace"))

    h = _exact_rational(dt)
    schedule = _aep_thermal_schedule(inflow, model.coupling.topology, step, h)
    scheduled_counts = zeros(BigInt, length(species))
    scheduled_charge = zeros(_CompositeQ, length(species))
    for (source, phase) in zip(inflow.sources, schedule)
        s = source.population
        scheduled_counts[s] += phase.count
        scheduled_charge[s] +=
            phase.count * _exact_rational(source.weight) * _exact_rational(species[s].q)
    end
    for (s, ps) in enumerate(species)
        excess_count = BigInt(state.counts[s]) - scheduled_counts[s]
        excess_charge = state.charge[s] - scheduled_charge[s]
        expected_sign = iszero(excess_count) ? zero(ps.q) : sign(ps.q)
        excess_count >= 0 && sign(excess_charge) == expected_sign || throw(
            ArgumentError("adaptive EMPIC emission inventory omits its scheduled thermal inflow"),
        )
    end
    for (i, batch) in enumerate(trace.batches)
        0 <= batch.prescribed <= length(batch.rows) && (i == 1 || batch.prescribed == 0) || throw(
            ArgumentError("adaptive EMPIC prescribed openings are outside their first inner phase"),
        )
        phase = _aep_thermal_schedule(inflow, model.coupling.topology, first_step + (i - 1), h)
        count = _aep_thermal_birth_count(phase)
        count <= inflow.max_births && count == length(batch.rows) - batch.prescribed || throw(
            ArgumentError("adaptive EMPIC thermal birth count differs from the accepted schedule"),
        )
        if replay && count > 0
            draws = _aep_thermal_birth_rows(model, species, phase)
            for (birth, saved) in zip(draws, @view(batch.rows[(batch.prescribed+1):end]))
                birth.population == saved.population &&
                    birth.tag == saved.tag &&
                    isequal(birth.weight, saved.weight) &&
                    isequal(birth.position, saved.point) &&
                    isequal(birth.velocity, saved.velocity) || throw(
                    ArgumentError(
                        "adaptive EMPIC thermal birth differs from its deterministic sample",
                    ),
                )
            end
        end
    end
    return nothing
end

function _aep_thermal_inflow_diagnostics(model, trace, step, dt)
    inflow = model._thermal_inflow
    inflow === nothing && return nothing
    return (
        schedule = _aep_inflow_schedule_receipt(model, step, dt),
        first_step = trace === nothing ? 0 : trace.first_step,
        openings = trace === nothing ? () :
                   Tuple(
            (prescribed = batch.prescribed, events = deepcopy(batch.rows)) for
            batch in trace.batches
        ),
    )
end
