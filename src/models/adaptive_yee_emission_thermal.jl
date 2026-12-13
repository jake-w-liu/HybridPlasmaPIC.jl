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
    entries = Tuple(input.sources)
    sources = map(entries) do source
        required = (:population, :axis, :side, :flux, :weight, :temperature)
        source isa NamedTuple &&
            all(k -> haskey(source, k), required) &&
            all(k -> k in (required..., :drift, :tag, :patch, :capacity), keys(source)) ||
            throw(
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
        flux = _ye_thermal_flux(source.flux)
        weight = _require_finite_positive_real("thermal marker weight", source.weight, T)
        temperature = _aep_thermal_temperature(T, source.temperature)
        drift = _aep_thermal_drift(T, get(source, :drift, (zero(T), zero(T))))
        tag = get(source, :tag, UInt32(0))
        tag isa Integer && 0 <= tag <= typemax(UInt32) ||
            throw(ArgumentError("thermal inflow tag must fit in UInt32"))
        a, b = _aep_inflow_tangents(axis)
        lengths = (topology.L[a], topology.L[b])
        all(length -> nextfloat(zero(T)) < length, lengths) ||
            throw(ArgumentError("thermal inflow face has no representable tangential interior"))
        patch = _aep_thermal_patch(T, get(source, :patch, nothing), lengths)
        row = (;
            population = Int(source.population),
            axis,
            side,
            flux,
            weight,
            temperature,
            drift,
            tag = UInt32(tag),
        )
        return patch === nothing ? row : merge(row, (; patch))
    end
    capacities = map(entries) do entry
        value = get(entry, :capacity, nothing)
        value === nothing && return nothing
        value isa Integer && !(value isa Bool) && 0 <= value <= typemax(Int) || throw(
            ArgumentError("thermal inflow capacity must be a nonnegative Int marker count"),
        )
        return Int(value)
    end
    return _AdaptiveYeeThermalInflow{T}(
        seed,
        max_births,
        sources,
        all(isnothing, capacities) ? nothing : capacities,
    )
end

function _aep_thermal_temperature(::Type{T}, value) where {T}
    value isa NTuple{3,Real} ||
        throw(ArgumentError("thermal inflow requires three Cartesian thermal energies"))
    return map(x -> _require_finite_positive_real("thermal inflow temperature", x, T), value)
end

function _aep_thermal_drift(::Type{T}, value) where {T}
    value isa NTuple{2,Real} ||
        throw(ArgumentError("thermal inflow drift requires two tangential velocities"))
    return map(x -> _require_finite_real("thermal inflow drift", x, T), value)
end

_aep_thermal_temperature(::Type{T}, profile::NamedTuple) where {T} =
    _ye_thermal_opening_profile(T, Val(3), profile, "temperature", _aep_thermal_temperature)
_aep_thermal_drift(::Type{T}, profile::NamedTuple) where {T} =
    _ye_thermal_opening_profile(T, Val(2), profile, "drift", _aep_thermal_drift)

_aep_temperature_profiled_thermal(::Nothing) = false
_aep_temperature_profiled_thermal(inflow) =
    any(source -> source.temperature isa _YeeThermalOpeningProfile, inflow.sources)
_aep_finite_thermal(::Nothing) = false
_aep_finite_thermal(inflow::_AdaptiveYeeThermalInflow) = inflow.capacities !== nothing

_aep_drift_profiled_thermal(::Nothing) = false
_aep_drift_profiled_thermal(inflow) =
    any(source -> source.drift isa _YeeThermalOpeningProfile, inflow.sources)

_aep_inflow_tangents(axis) = axis == 1 ? (2, 3) : axis == 2 ? (1, 3) : (1, 2)

_aep_patched_thermal(::Nothing) = false
_aep_patched_thermal(inflow) = any(source -> haskey(source, :patch), inflow.sources)

_aep_thermal_patch(::Type{T}, ::Nothing, lengths) where {T} = nothing
function _aep_thermal_patch(::Type{T}, patch, lengths) where {T}
    patch isa NTuple{2,NTuple{2,_AycScalar}} ||
        throw(ArgumentError("thermal inflow patch requires ((a_lo,a_hi),(b_lo,b_hi))"))
    Q = _exact_rational
    limits = map(Q, lengths)
    bounds = map(patch, limits) do interval, limit
        all(isfinite, interval) ||
            throw(ArgumentError("thermal inflow patch bounds must be finite"))
        lo, hi = map(Q, interval)
        0 <= lo < hi <= limit || throw(
            ArgumentError("thermal inflow patch bounds must be strictly ordered within the face"),
        )
        return (lo, hi)
    end
    full_face = map(limit -> (zero(limit), limit), limits)
    bounds == full_face && return nothing
    # Nearest rounding either supplies the first allowed coordinate itself or
    # leaves exactly one adjacent IEEE value to reach the strict interior.
    interior = map(bounds) do (lo, hi)
        nearest_lo = _from_exact(T, lo)
        nearest_hi = _from_exact(T, hi)
        lo_stored = Q(nearest_lo) > lo ? nearest_lo : nextfloat(nearest_lo)
        hi_stored = Q(nearest_hi) < hi ? nearest_hi : prevfloat(nearest_hi)
        Q(lo_stored) <= Q(hi_stored) || throw(
            ArgumentError("thermal inflow patch has no strictly interior grid coordinate"),
        )
        return (lo_stored, hi_stored)
    end
    widths = map(interval -> interval[2] - interval[1], bounds)
    return _AdaptiveYeeThermalPatch{T}(bounds, widths, interior, widths[1] * widths[2])
end

_aep_thermal_inflow_populations(::Nothing, species) = nothing
function _aep_thermal_inflow_populations(inflow, species)
    all(source -> source.population <= length(species), inflow.sources) ||
        throw(ArgumentError("thermal inflow source names a missing population"))
    return nothing
end

function _aep_thermal_schedule(inflow, topology, step, h)
    lengths = map(_exact_rational, topology.L)
    capacities = inflow.capacities
    return ntuple(length(inflow.sources)) do i
        source = inflow.sources[i]
        weight = _exact_rational(source.weight)
        patch = get(source, :patch, nothing)
        area = if patch === nothing
            a, b = _aep_inflow_tangents(source.axis)
            lengths[a] * lengths[b]
        else
            patch.area
        end
        phase = _ye_thermal_channel_schedule(source.flux, weight, step, h, area)
        return capacities === nothing ? phase : _aep_thermal_stock_limit(phase, capacities[i])
    end
end

_aep_thermal_stock_limit(phase, ::Nothing) = phase
function _aep_thermal_stock_limit(phase, capacity::Int)
    phase.count < capacity && return phase
    count = BigInt(capacity)
    return (count = count, previous = min(phase.previous, count), carry = zero(_CompositeQ))
end

function _aep_thermal_stock_receipt(inflow, schedule)
    return map(inflow.sources, schedule, inflow.capacities) do source, phase, capacity
        weight = _exact_rational(source.weight)
        remaining = capacity === nothing ? nothing : BigInt(capacity) - phase.count
        return (
            population = source.population,
            face = (source.axis, source.side === 1 ? :lower : :upper),
            capacity = capacity,
            used = phase.count,
            last_births = phase.count - phase.previous,
            remaining = remaining,
            emitted_weight = weight * phase.count,
            remaining_weight = remaining === nothing ? nothing : weight * remaining,
        )
    end
end

# Separate the adaptive velocity and position streams from each other and
# from 1D Yee inflow. The channel and birth ordinal survive grouping/regrid.
const _AEP_THERMAL_VELOCITY_SEED = 0x6165705f76656c31
const _AEP_THERMAL_POSITION_SEED = 0x6165705f706f7331

_aep_thermal_position_uniform(rng) = (Float64(rand(rng, UInt64) >> 12) + 0.5) * 0x1p-52

function _aep_thermal_face_position(::Type{T}, rng, length) where {T}
    u = _aep_thermal_position_uniform(rng)
    point = _from_exact(T, _exact_rational(u) * _exact_rational(length))
    # Interior rounding keeps a full-face sample on its chosen face even
    # when the closest grid value would lie on a tangent wall or seam.
    return clamp(point, nextfloat(zero(T)), prevfloat(length))
end

function _aep_thermal_patch_position(::Type{T}, rng, origin, width, interior) where {T}
    u = _aep_thermal_position_uniform(rng)
    point = _from_exact(T, origin + _exact_rational(u) * width)
    return clamp(point, first(interior), last(interior))
end

function _aep_thermal_birth(::Type{T}, seed, source, channel, draw, mass, topology, frame) where {T}
    n = source.axis
    a, b = _aep_inflow_tangents(n)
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
    patch = get(source, :patch, nothing)
    position_a, position_b = if patch === nothing
        (_aep_thermal_face_position(T, rng, lengths[a]), _aep_thermal_face_position(T, rng, lengths[b]))
    else
        (
            _aep_thermal_patch_position(
                T,
                rng,
                patch.bounds[1][1],
                patch.widths[1],
                patch.interior[1],
            ),
            _aep_thermal_patch_position(
                T,
                rng,
                patch.bounds[2][1],
                patch.widths[2],
                patch.interior[2],
            ),
        )
    end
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

function _aep_thermal_birth_rows(
    model::AdaptiveYeeEMPIC{T},
    species,
    schedule,
    step,
    h::_CompositeQ,
) where {T}
    inflow, topology = model._thermal_inflow, model.coupling.topology
    opening, _ = _ye_thermal_opening_window(step, h)
    channels = Iterators.map(enumerate(zip(inflow.sources, schedule))) do (channel, entry)
        source, phase = entry
        phase.count == phase.previous && return ()
        mass = _exact_rational(species[source.population].m)
        temperature = _ye_thermal_at_opening(source.temperature, opening)
        n = source.axis
        a, b = _aep_inflow_tangents(n)
        frame = (
            side = source.side,
            temperature = (temperature[n], temperature[a], temperature[b]),
            drift = _ye_thermal_at_opening(source.drift, opening),
        )
        return (
            _aep_thermal_birth(T, inflow.seed, source, channel, draw, mass, topology, frame) for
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

function _aep_inflow_schedule_receipt(model, step, dt; opening_phase = false)
    inflow = model._thermal_inflow
    h = _exact_rational(dt)
    schedule = _aep_thermal_schedule(inflow, model.coupling.topology, step, h)
    temperature_profiled = _aep_temperature_profiled_thermal(inflow)
    drift_profiled = _aep_drift_profiled_thermal(inflow)
    if opening_phase && (
        temperature_profiled ||
        drift_profiled ||
        _aep_finite_thermal(inflow) ||
        _ye_profiled_thermal(inflow) ||
        _aep_patched_thermal(inflow)
    )
        opening, closing = _ye_thermal_opening_window(step, h)
        receipt = (
            step = step,
            phase = :opening,
            opening_time = opening,
            closing_time = closing,
            channels = schedule,
        )
        if temperature_profiled
            temperatures =
                map(source -> _ye_thermal_at_opening(source.temperature, opening), inflow.sources)
            receipt = (; receipt..., temperatures)
        end
        if drift_profiled
            drifts = map(source -> _ye_thermal_at_opening(source.drift, opening), inflow.sources)
            receipt = (; receipt..., drifts)
        end
        if _aep_finite_thermal(inflow)
            receipt = merge(receipt, (stock = _aep_thermal_stock_receipt(inflow, schedule),))
        end
        return receipt
    end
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
    finite = _aep_finite_thermal(inflow)
    scheduled_counts = zeros(BigInt, length(species))
    scheduled_charge = zeros(_CompositeQ, length(species))
    faces = finite ? (counts = zeros(BigInt, 2, 3), charge = zeros(_CompositeQ, 2, 3)) : nothing
    for (source, phase) in zip(inflow.sources, schedule)
        s = source.population
        charge = phase.count * _exact_rational(source.weight) * _exact_rational(species[s].q)
        scheduled_counts[s] += phase.count
        scheduled_charge[s] += charge
        if faces !== nothing
            faces.counts[source.side, source.axis] += phase.count
            faces.charge[source.side, source.axis] += charge
        end
    end
    for (s, ps) in enumerate(species)
        excess_count = BigInt(state.counts[s]) - scheduled_counts[s]
        excess_charge = state.charge[s] - scheduled_charge[s]
        if finite
            iszero(excess_count) && iszero(excess_charge) || throw(
                ArgumentError("adaptive EMPIC emission differs from its finite thermal stock"),
            )
        else
            expected_sign = iszero(excess_count) ? zero(ps.q) : sign(ps.q)
            excess_count >= 0 && sign(excess_charge) == expected_sign || throw(
                ArgumentError(
                    "adaptive EMPIC emission inventory omits its scheduled thermal inflow",
                ),
            )
        end
    end
    if faces !== nothing
        for (amount, count, charge) in zip(state.faces, faces.counts, faces.charge)
            amount.charge == charge &&
                (!iszero(count) || (all(iszero, amount.momentum) && iszero(amount.energy))) ||
                throw(
                    ArgumentError(
                        "adaptive EMPIC finite source face transfer differs from its stock",
                    ),
                )
        end
    end
    for (i, batch) in enumerate(trace.batches)
        0 <= batch.prescribed <= length(batch.rows) &&
            ((i == 1 && !finite) || batch.prescribed == 0) || throw(
            ArgumentError("adaptive EMPIC prescribed openings are outside their first inner phase"),
        )
        opening_step = first_step + (i - 1)
        phase = _aep_thermal_schedule(inflow, model.coupling.topology, opening_step, h)
        count = _aep_thermal_birth_count(phase)
        count <= inflow.max_births && count == length(batch.rows) - batch.prescribed || throw(
            ArgumentError("adaptive EMPIC thermal birth count differs from the accepted schedule"),
        )
        if replay && count > 0
            draws = _aep_thermal_birth_rows(model, species, phase, opening_step, h)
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
    schedule = _aep_thermal_schedule(inflow, model.coupling.topology, step, _exact_rational(dt))
    report = (
        schedule = map(phase -> (; phase.count, phase.carry), schedule),
        first_step = trace === nothing ? 0 : trace.first_step,
        openings = trace === nothing ? () :
                   Tuple(
            (prescribed = batch.prescribed, events = deepcopy(batch.rows)) for
            batch in trace.batches
        ),
    )
    _aep_finite_thermal(inflow) || return report
    return merge(report, (stock = _aep_thermal_stock_receipt(inflow, schedule),))
end
