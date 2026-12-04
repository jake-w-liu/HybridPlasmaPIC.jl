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
        temperature = _ye_thermal_source_temperature(T, source.temperature)
        drift = _ye_thermal_source_drift(T, get(source, :drift, (zero(T), zero(T))))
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

function _ye_thermal_source_temperature(::Type{T}, value) where {T}
    value isa NTuple{3,Real} && all(x -> isfinite(x) && _stored_positive(x), value) ||
        throw(ArgumentError("thermal inflow requires three finite positive thermal energies"))
    return map(x -> _require_finite_positive_real("thermal inflow temperature", x, T), value)
end

function _ye_thermal_source_drift(::Type{T}, value) where {T}
    value isa NTuple{2,Real} && all(isfinite, value) ||
        throw(ArgumentError("thermal inflow drift requires finite tangential y and z velocities"))
    return map(x -> _require_finite_real("thermal inflow drift", x, T), value)
end

_ye_thermal_source_temperature(::Type{T}, spec::NamedTuple) where {T} =
    _ye_thermal_opening_profile(T, Val(3), spec, "temperature", _ye_thermal_source_temperature)
_ye_thermal_source_drift(::Type{T}, spec::NamedTuple) where {T} =
    _ye_thermal_opening_profile(T, Val(2), spec, "drift", _ye_thermal_source_drift)

_ye_profiled_thermal_state(::Nothing) = false
_ye_profiled_thermal_state(thermal) = any(
    source ->
        source.temperature isa _YeeThermalOpeningProfile ||
            source.drift isa _YeeThermalOpeningProfile,
    thermal.sources,
)
_ye_thermal_opening_evidence(thermal) =
    _ye_profiled_thermal(thermal) || _ye_profiled_thermal_state(thermal)

_ye_thermal_populations(::Nothing, species) = nothing
function _ye_thermal_populations(thermal, species)
    all(source -> source.population <= length(species), thermal.sources) ||
        throw(ArgumentError("thermal inflow source names a missing population"))
    return nothing
end

function _ye_thermal_schedule(thermal, step, duration)
    return map(thermal.sources) do source
        _ye_thermal_channel_schedule(source.flux, _exact_rational(source.weight), step, duration)
    end
end

_ye_thermal_ever_emits(flux::_YeeLayerQ, weight) = true
_ye_thermal_ever_emits(flux::_YeeLinearThermalFlux, weight) =
    last(flux.prefix) >= _exact_rational(weight)

function _ye_thermal_normal(::Type{T}, u, temperature, mass, owner = "thermal inflow") where {T}
    speed = _sqrt_from_exact(T, _exact_rational(-2 * log(u)) * temperature / mass)
    isfinite(speed) && _stored_positive(speed) ||
        throw(ArgumentError("$owner normal speed must be finite and representably inward"))
    return speed
end

_ye_thermal_open_uniform(rng) = (Float64(rand(rng, UInt64) >> 12) + 0.5) * 0x1p-52

function _ye_thermal_tangent(::Type{T}, rng, temperature, mass, owner = "thermal inflow") where {T}
    unit = Random.randn(rng, Float64)
    magnitude = _sqrt_from_exact(T, _exact_rational(unit)^2 * temperature / mass)
    isfinite(magnitude) || throw(ArgumentError("$owner tangential sample is unrepresentable"))
    return signbit(unit) ? -magnitude : magnitude
end

function _ye_thermal_normal_support(::Type{T}, side, theta, mass, duration, limit) where {T}
    start, orientation = side == 1 ? (zero(limit), 1) : (limit, -1)
    # These are the extreme uniforms on the 52-bit open midpoint grid.
    for u in (0x1p-53, prevfloat(1.0))
        speed = _ye_thermal_normal(T, u, theta, mass)
        _ye_drift_endpoint(T, start + (orientation * duration) * _exact_rational(speed), limit)
    end
    return nothing
end

function _ye_thermal_velocity_support(st::YeeElectromagneticPIC{T}, species, duration) where {T}
    Q = _exact_rational
    limit = Q(st.g.L[1])
    for source in st._thermal_inflow.sources
        source.temperature isa Tuple || continue
        _ye_thermal_ever_emits(source.flux, source.weight) || continue
        theta = Q(source.temperature[1])
        mass = Q(species[source.population].m)
        _ye_thermal_normal_support(T, source.side, theta, mass, duration, limit)
    end
    return nothing
end

function _ye_thermal_velocity(::Type{T}, seed, source, channel, draw, mass) where {T}
    Q = _exact_rational
    stream = _combine_seed(_combine_seed(seed, 0x7965655f74686572), UInt64(channel))
    rng = Random.Xoshiro(_combine_seed(stream, UInt64(draw)))
    temperature = map(Q, source.temperature)
    u = _ye_thermal_open_uniform(rng)
    speed = _ye_thermal_normal(T, u, temperature[1], mass)
    normal = source.side == 1 ? speed : -speed
    tangent = ntuple(2) do d
        centered = _ye_thermal_tangent(T, rng, temperature[d+1], mass)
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
    step,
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
    opening, _ = _ye_thermal_opening_window(step, duration)
    for (channel, (source, phase)) in enumerate(zip(thermal.sources, schedule))
        phase.previous == phase.count && continue
        mass = _exact_rational(species[source.population].m)
        sampled = (;
            side = source.side,
            temperature = _ye_thermal_at_opening(source.temperature, opening),
            drift = _ye_thermal_at_opening(source.drift, opening),
        )
        if source.temperature isa _YeeThermalOpeningProfile
            limit = _exact_rational(st.g.L[1])
            _ye_thermal_normal_support(
                T,
                sampled.side,
                sampled.temperature[1],
                mass,
                duration,
                limit,
            )
        end
        for draw = (phase.previous+1):phase.count
            previous_id += one(UInt64)
            velocity = _ye_thermal_velocity(T, thermal.seed, sampled, channel, draw, mass)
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
    actual == recent && actual <= thermal.max_births ||
        throw(ArgumentError("thermal inflow latest birth count differs from its source schedule"))
    replay && step > 0 && _ye_thermal_velocity_support(st, species, duration)
    if replay && latest !== nothing && actual > 0
        prior_id = ledger.last_id - UInt64(actual)
        expected = _ye_thermal_opening_rows(st, schedule, species, step, duration, prior_id)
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
