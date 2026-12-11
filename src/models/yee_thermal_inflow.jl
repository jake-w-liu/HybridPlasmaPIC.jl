struct _YeeEMScheduledInflow{S}
    max_births::Int
    sources::S
end

function _ye_inflow_channel(::Type{T}, source) where {T}
    source.population isa Integer && 1 <= source.population <= typemax(Int) ||
        throw(ArgumentError("inflow population must be a positive Int index"))
    side = source.side === :left ? 1 : source.side === :right ? 2 : 0
    side != 0 || throw(ArgumentError("inflow side must be :left or :right"))
    flux = _ye_thermal_flux(source.flux)
    source.weight isa Real && isfinite(source.weight) && _stored_positive(source.weight) ||
        throw(ArgumentError("inflow marker weight must be finite and positive"))
    weight = _require_finite_positive_real("inflow marker weight", source.weight, T)
    return (; population = Int(source.population), side, flux, weight)
end

function _ye_inflow_tag(source)
    tag = get(source, :tag, UInt32(0))
    tag isa Integer && 0 <= tag <= typemax(UInt32) ||
        throw(ArgumentError("inflow tag must fit in UInt32"))
    return UInt32(tag)
end

function _ye_inward_velocity(::Type{T}, value, side) where {T}
    value isa NTuple{3,Real} && all(isfinite, value) ||
        throw(ArgumentError("inflow velocity requires three finite Cartesian components"))
    velocity = map(x -> _require_finite_real("inflow velocity", x, T), value)
    (side == 1 ? velocity[1] > 0 : velocity[1] < 0) ||
        throw(ArgumentError("inflow drift velocity must be representably inward"))
    return velocity
end

function _ye_scheduled_configuration(::Type{T}, input, boundary) where {T}
    boundary === :open || throw(ArgumentError("scheduled_inflow requires particle_boundary=:open"))
    input isa NamedTuple &&
        haskey(input, :sources) &&
        all(k -> k in (:sources, :max_births), keys(input)) ||
        throw(ArgumentError("scheduled_inflow requires sources, with optional max_births"))
    max_births =
        _require_positive_intlike("scheduled inflow max_births", get(input, :max_births, 4096))
    input.sources isa Union{Tuple,AbstractVector} && !isempty(input.sources) ||
        throw(ArgumentError("scheduled inflow requires an ordered nonempty list of sources"))
    input.sources isa AbstractVector && Base.require_one_based_indexing(input.sources)
    sources = map(Tuple(input.sources)) do source
        required = (:population, :side, :flux, :weight, :velocity)
        source isa NamedTuple &&
            all(k -> haskey(source, k), required) &&
            all(k -> k in (required..., :tag), keys(source)) || throw(
            ArgumentError(
                "scheduled inflow source requires population, side, flux, weight and velocity",
            ),
        )
        channel = _ye_inflow_channel(T, source)
        velocity = _ye_inward_velocity(T, source.velocity, channel.side)
        return (; channel..., velocity, tag = _ye_inflow_tag(source))
    end
    return _YeeEMScheduledInflow(max_births, sources)
end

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
        channel = _ye_inflow_channel(T, source)
        temperature = _ye_thermal_source_temperature(T, source.temperature)
        drift = _ye_thermal_source_drift(T, get(source, :drift, (zero(T), zero(T))))
        return (; channel..., temperature, drift, tag = _ye_inflow_tag(source))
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

_ye_inflow_populations(::Nothing, species) = nothing
function _ye_inflow_populations(inflow, species)
    all(source -> source.population <= length(species), inflow.sources) ||
        throw(ArgumentError("inflow source names a missing population"))
    return nothing
end

function _ye_inflow_schedule(inflow, step, duration)
    return map(inflow.sources) do source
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

function _ye_thermal_drifted_tangent(::Type{T}, centered, drift, owner) where {T}
    iszero(drift) && return centered
    velocity = _from_exact(T, _exact_rational(centered) + _exact_rational(drift))
    isfinite(velocity) || throw(ArgumentError("$owner drifted sample is unrepresentable"))
    return velocity
end

function _ye_thermal_normal_support(
    st::YeeElectromagneticPIC{T},
    side,
    theta,
    mass,
    duration,
) where {T}
    limit = _exact_rational(st.g.L[1])
    # These are the extreme uniforms on the 52-bit open midpoint grid.
    for u in (0x1p-53, prevfloat(1.0))
        speed = _ye_thermal_normal(T, u, theta, mass)
        normal = side == 1 ? speed : -speed
        _ye_opening_path(T, side, normal, duration, limit, st.capture_newborns)
    end
    return nothing
end

_ye_inflow_velocity_support(st, ::_YeeEMScheduledInflow, species, duration) = nothing

function _ye_inflow_velocity_support(
    st::YeeElectromagneticPIC{T},
    thermal::NamedTuple,
    species,
    duration,
) where {T}
    Q = _exact_rational
    for source in thermal.sources
        source.temperature isa Tuple || continue
        _ye_thermal_ever_emits(source.flux, source.weight) || continue
        theta = Q(source.temperature[1])
        mass = Q(species[source.population].m)
        _ye_thermal_normal_support(st, source.side, theta, mass, duration)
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
        return _ye_thermal_drifted_tangent(T, centered, source.drift[d], "thermal inflow")
    end
    return (normal, tangent...)
end

function _ye_inflow_sampler(
    st::YeeElectromagneticPIC{T},
    ::_YeeEMScheduledInflow,
    source,
    species,
    opening,
    duration,
    channel,
) where {T}
    limit = _exact_rational(st.g.L[1])
    _ye_opening_path(T, source.side, source.velocity[1], duration, limit, st.capture_newborns)
    return _ -> source.velocity
end

function _ye_inflow_sampler(
    st::YeeElectromagneticPIC{T},
    thermal::NamedTuple,
    source,
    species,
    opening,
    duration,
    channel,
) where {T}
    mass = _exact_rational(species[source.population].m)
    sampled = (;
        side = source.side,
        temperature = _ye_thermal_at_opening(source.temperature, opening),
        drift = _ye_thermal_at_opening(source.drift, opening),
    )
    if source.temperature isa _YeeThermalOpeningProfile
        _ye_thermal_normal_support(st, sampled.side, sampled.temperature[1], mass, duration)
    end
    return draw -> _ye_thermal_velocity(T, thermal.seed, sampled, channel, draw, mass)
end

function _ye_source_opening_rows(
    st::YeeElectromagneticPIC{T},
    schedule,
    species,
    step,
    duration,
    previous_id,
) where {T}
    inflow = st._inflow_source
    count = sum(channel -> channel.count - channel.previous, schedule)
    iszero(count) && return nothing
    count <= inflow.max_births ||
        throw(ArgumentError("inflow exceeds the configured per-step birth limit"))
    BigInt(previous_id) + count <= typemax(UInt64) ||
        throw(ArgumentError("inflow exhausted particle IDs"))
    rows = _YeeEMOpeningParticle{T}[]
    sizehint!(rows, Int(count))
    opening, _ = _ye_thermal_opening_window(step, duration)
    for (channel, (source, phase)) in enumerate(zip(inflow.sources, schedule))
        phase.previous == phase.count && continue
        sample = _ye_inflow_sampler(st, inflow, source, species, opening, duration, channel)
        for draw = (phase.previous+1):phase.count
            previous_id += one(UInt64)
            velocity = sample(draw)
            row = _YeeEMOpeningParticle{T}(
                source.population,
                source.side,
                previous_id,
                source.tag,
                source.weight,
                velocity,
            )
            inflow isa _YeeEMScheduledInflow || _ye_opening_path(st, row, duration)
            push!(rows, row)
        end
    end
    return rows
end

function _ye_validate_inflow_source(
    st::YeeElectromagneticPIC{T},
    ledger,
    species,
    step,
    dt;
    replay,
) where {T}
    inflow = st._inflow_source
    inflow === nothing && return nothing
    _ye_inflow_populations(inflow, species)
    Q = _exact_rational
    duration = Q(dt)
    schedule = _ye_inflow_schedule(inflow, step, duration)
    counts, charges = zeros(BigInt, length(species)), zeros(_YeeLayerQ, length(species))
    face_counts, face_charges = zeros(BigInt, 2), zeros(_YeeLayerQ, 2)
    for (source, phase) in zip(inflow.sources, schedule)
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
        throw(ArgumentError("inflow inventory differs from its source schedule"))
    recent = sum(channel -> channel.count - channel.previous, schedule)
    latest = ledger.last
    actual = latest === nothing ? 0 : length(latest.particles)
    actual == recent && actual <= inflow.max_births ||
        throw(ArgumentError("inflow latest birth count differs from its source schedule"))
    replay && step > 0 && _ye_inflow_velocity_support(st, inflow, species, duration)
    if replay && latest !== nothing && actual > 0
        prior_id = ledger.last_id - UInt64(actual)
        expected = _ye_source_opening_rows(st, schedule, species, step, duration, prior_id)
        expected === nothing &&
            throw(ArgumentError("inflow opening sample count differs from replay"))
        rows = expected::Vector{_YeeEMOpeningParticle{T}}
        length(rows) == actual ||
            throw(ArgumentError("inflow opening sample count differs from replay"))
        for (saved, row) in zip(latest.particles, rows)
            all(
                name -> isequal(getfield(saved, name), getfield(row, name)),
                fieldnames(typeof(row)),
            ) || throw(
                ArgumentError("inflow opening sample differs from deterministic replay"),
            )
        end
    end
    return nothing
end
