const _YeeThermalFlux = Union{Integer,Rational,Float32,Float64}

struct _YeeLinearThermalFlux
    times::Vector{_YeeLayerQ}
    values::Vector{_YeeLayerQ}
    prefix::Vector{_YeeLayerQ}
end

function _ye_thermal_flux(value)
    value isa _YeeThermalFlux && isfinite(value) && _stored_positive(value) ||
        throw(ArgumentError("thermal particle weight flux must be finite and positive"))
    return _exact_rational(value)
end

function _ye_thermal_profile_values(knots, name)
    knots isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("thermal flux profile $name must be an ordered list"))
    knots isa AbstractVector && Base.require_one_based_indexing(knots)
    values = Vector{_YeeLayerQ}(undef, length(knots))
    for (i, value) in enumerate(knots)
        value isa _YeeThermalFlux && isfinite(value) && _stored_nonnegative(value) ||
            throw(ArgumentError("thermal flux profile $name must be finite and nonnegative"))
        values[i] = _exact_rational(value)
    end
    return values
end

function _ye_thermal_flux(spec::NamedTuple)
    length(spec) == 2 && haskey(spec, :times) && haskey(spec, :values) ||
        throw(ArgumentError("thermal flux profile requires times and values"))
    times = _ye_thermal_profile_values(spec.times, "times")
    values = _ye_thermal_profile_values(spec.values, "values")
    length(times) == length(values) >= 2 ||
        throw(ArgumentError("thermal flux profile needs at least two matching times and values"))
    prefix = zeros(_YeeLayerQ, length(times))
    for i in 2:length(times)
        width = times[i] - times[i-1]
        width > 0 || throw(ArgumentError("thermal flux profile times must strictly increase"))
        prefix[i] = prefix[i-1] + width * (values[i-1] + values[i]) / 2
    end
    return _YeeLinearThermalFlux(times, values, prefix)
end

_ye_profiled_thermal(::Nothing) = false
_ye_profiled_thermal(thermal) = any(source -> source.flux isa _YeeLinearThermalFlux, thermal.sources)

function _ye_thermal_configuration(::Type{T}, input, boundary) where {T}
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
        required = (:population, :side, :flux, :weight, :temperature)
        source isa NamedTuple &&
            all(k -> haskey(source, k), required) &&
            all(k -> k in (required..., :drift, :tag), keys(source)) || throw(
            ArgumentError(
                "thermal inflow source requires population, side, flux, weight and temperature",
            ),
        )
        source.population isa Integer && 1 <= source.population <= typemax(Int) ||
            throw(ArgumentError("thermal inflow population must be a positive Int index"))
        side = source.side === :left ? 1 : source.side === :right ? 2 : 0
        side != 0 || throw(ArgumentError("thermal inflow side must be :left or :right"))
        flux = _ye_thermal_flux(source.flux)
        source.weight isa Real && isfinite(source.weight) && _stored_positive(source.weight) ||
            throw(ArgumentError("thermal marker weight must be finite and positive"))
        weight = _require_finite_positive_real("thermal marker weight", source.weight, T)
        source.temperature isa NTuple{3,Real} &&
            all(x -> isfinite(x) && _stored_positive(x), source.temperature) || throw(
            ArgumentError("thermal inflow requires three finite positive thermal energies"),
        )
        temperature = map(
            x -> _require_finite_positive_real("thermal inflow temperature", x, T),
            source.temperature,
        )
        drift = get(source, :drift, (zero(T), zero(T)))
        drift isa NTuple{2,Real} && all(isfinite, drift) || throw(
            ArgumentError("thermal inflow drift requires finite tangential y and z velocities"),
        )
        drift = map(x -> _require_finite_real("thermal inflow drift", x, T), drift)
        tag = get(source, :tag, UInt32(0))
        tag isa Integer && 0 <= tag <= typemax(UInt32) ||
            throw(ArgumentError("thermal inflow tag must fit in UInt32"))
        return (
            population = Int(source.population),
            side,
            flux,
            weight,
            temperature,
            drift,
            tag = UInt32(tag),
        )
    end
    return (; seed, max_births, sources)
end

_ye_thermal_populations(::Nothing, species) = nothing
function _ye_thermal_populations(thermal, species)
    all(source -> source.population <= length(species), thermal.sources) ||
        throw(ArgumentError("thermal inflow source names a missing population"))
    return nothing
end

# The total supplied weight freezes after the last knot. Within a segment,
# add the exact integral of the partial linear piece to its trapezoid prefix.
function _ye_thermal_flux_integral(flux::_YeeLinearThermalFlux, time)
    i = searchsortedlast(flux.times, time)
    i == 0 && return zero(_YeeLayerQ)
    i == length(flux.times) && return flux.prefix[i]
    elapsed = time - flux.times[i]
    width = flux.times[i+1] - flux.times[i]
    left, right = flux.values[i], flux.values[i+1]
    return flux.prefix[i] + elapsed * (left + elapsed * (right - left) / (2width))
end

function _ye_thermal_channel_schedule(flux::_YeeLayerQ, weight, step, duration)
    per_step = duration * flux / weight
    requested = step * per_step
    count = floor(BigInt, requested)
    previous = step == 0 ? BigInt(0) : floor(BigInt, requested - per_step)
    return (; count, previous, carry = (requested - count) * weight)
end

function _ye_thermal_opening_window(step, duration)
    return (max(0, step - 1) * duration, step * duration)
end

function _ye_thermal_channel_schedule(flux::_YeeLinearThermalFlux, weight, step, duration)
    opening, closing = _ye_thermal_opening_window(step, duration)
    supplied = _ye_thermal_flux_integral(flux, closing)
    count = floor(BigInt, supplied / weight)
    previous = iszero(step) ? BigInt(0) :
               floor(BigInt, _ye_thermal_flux_integral(flux, opening) / weight)
    return (; count, previous, carry = supplied - count * weight)
end

function _ye_thermal_schedule(thermal, step, duration)
    return map(thermal.sources) do source
        _ye_thermal_channel_schedule(source.flux, _exact_rational(source.weight), step, duration)
    end
end

_ye_thermal_ever_emits(flux::_YeeLayerQ, weight) = true
_ye_thermal_ever_emits(flux::_YeeLinearThermalFlux, weight) = last(flux.prefix) >= _exact_rational(weight)

function _ye_thermal_normal(::Type{T}, u, temperature, mass) where {T}
    speed = _sqrt_from_exact(T, _exact_rational(-2 * log(u)) * temperature / mass)
    isfinite(speed) && _stored_positive(speed) ||
        throw(ArgumentError("thermal inflow normal speed must be finite and representably inward"))
    return speed
end

function _ye_thermal_velocity_support(st::YeeElectromagneticPIC{T}, species, duration) where {T}
    Q = _exact_rational
    limit = Q(st.g.L[1])
    for source in st._thermal_inflow.sources
        _ye_thermal_ever_emits(source.flux, source.weight) || continue
        theta = Q(source.temperature[1])
        mass = Q(species[source.population].m)
        start, orientation = source.side == 1 ? (zero(limit), 1) : (limit, -1)
        # These are the extreme uniforms on the 52-bit open midpoint grid.
        for u in (0x1p-53, prevfloat(1.0))
            speed = _ye_thermal_normal(T, u, theta, mass)
            _ye_drift_endpoint(T, start + (orientation * duration) * Q(speed), limit)
        end
    end
    return nothing
end

function _ye_thermal_velocity(::Type{T}, seed, source, channel, draw, mass) where {T}
    Q = _exact_rational
    stream = _combine_seed(_combine_seed(seed, 0x7965655f74686572), UInt64(channel))
    rng = Random.Xoshiro(_combine_seed(stream, UInt64(draw)))
    temperature = map(Q, source.temperature)
    u = (Float64(rand(rng, UInt64) >> 12) + 0.5) * 0x1p-52
    speed = _ye_thermal_normal(T, u, temperature[1], mass)
    normal = source.side == 1 ? speed : -speed
    tangent = ntuple(2) do d
        unit = Random.randn(rng, Float64)
        magnitude = _sqrt_from_exact(T, Q(unit)^2 * temperature[d+1] / mass)
        isfinite(magnitude) ||
            throw(ArgumentError("thermal inflow tangential sample is unrepresentable"))
        centered = signbit(unit) ? -magnitude : magnitude
        iszero(source.drift[d]) && return centered
        velocity = _from_exact(T, Q(centered) + Q(source.drift[d]))
        isfinite(velocity) ||
            throw(ArgumentError("thermal inflow drifted sample is unrepresentable"))
        return velocity
    end
    return (normal, tangent...)
end

function _ye_thermal_opening_rows(
    st::YeeElectromagneticPIC{T},
    schedule,
    species,
    duration,
    previous_id,
) where {T}
    thermal = st._thermal_inflow
    count = sum(channel -> channel.count - channel.previous, schedule)
    iszero(count) && return nothing
    count <= thermal.max_births ||
        throw(ArgumentError("thermal inflow exceeds the configured per-step birth limit"))
    BigInt(previous_id) + count <= typemax(UInt64) ||
        throw(ArgumentError("thermal inflow exhausted particle IDs"))
    rows = _YeeEMOpeningParticle{T}[]
    sizehint!(rows, Int(count))
    for (channel, (source, phase)) in enumerate(zip(thermal.sources, schedule))
        mass = _exact_rational(species[source.population].m)
        for draw = (phase.previous+1):phase.count
            previous_id += one(UInt64)
            velocity = _ye_thermal_velocity(T, thermal.seed, source, channel, draw, mass)
            row = _YeeEMOpeningParticle{T}(
                source.population,
                source.side,
                previous_id,
                source.tag,
                source.weight,
                velocity,
            )
            _ye_opening_endpoint(st, row, duration)
            push!(rows, row)
        end
    end
    return rows
end

function _ye_validate_thermal_ledger(
    st::YeeElectromagneticPIC{T},
    ledger,
    species,
    step,
    dt;
    replay,
) where {T}
    thermal = st._thermal_inflow
    thermal === nothing && return nothing
    _ye_thermal_populations(thermal, species)
    Q = _exact_rational
    duration = Q(dt)
    schedule = _ye_thermal_schedule(thermal, step, duration)
    counts, charges = zeros(BigInt, length(species)), zeros(_YeeLayerQ, length(species))
    face_counts, face_charges = zeros(BigInt, 2), zeros(_YeeLayerQ, 2)
    for (source, phase) in zip(thermal.sources, schedule)
        p, side = source.population, source.side
        charge = phase.count * Q(source.weight) * Q(species[p].q)
        counts[p] += phase.count
        charges[p] += charge
        face_counts[side] += phase.count
        face_charges[side] += charge
    end
    counts == ledger.population_counts &&
        charges == ledger.population_charges &&
        Tuple(face_counts) == ledger.total.count &&
        Tuple(face_charges) == ledger.total.charge ||
        throw(ArgumentError("thermal inflow inventory differs from its source schedule"))
    recent = sum(channel -> channel.count - channel.previous, schedule)
    latest = ledger.last
    actual = latest === nothing ? 0 : length(latest.particles)
    actual == recent && actual <= thermal.max_births || throw(
        ArgumentError("thermal inflow latest birth count differs from its source schedule"),
    )
    replay && step > 0 && _ye_thermal_velocity_support(st, species, duration)
    if replay && latest !== nothing && actual > 0
        prior_id = ledger.last_id - UInt64(actual)
        expected = _ye_thermal_opening_rows(st, schedule, species, duration, prior_id)
        expected === nothing &&
            throw(ArgumentError("thermal inflow opening sample count differs from replay"))
        rows = expected::Vector{_YeeEMOpeningParticle{T}}
        length(rows) == actual ||
            throw(ArgumentError("thermal inflow opening sample count differs from replay"))
        for (saved, row) in zip(latest.particles, rows)
            all(
                name -> isequal(getfield(saved, name), getfield(row, name)),
                fieldnames(typeof(row)),
            ) || throw(
                ArgumentError("thermal inflow opening sample differs from deterministic replay"),
            )
        end
    end
    return nothing
end
