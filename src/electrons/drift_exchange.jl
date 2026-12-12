const _ElectronDriftQ = Rational{BigInt}

function _validate_electron_drift_reservoir(mass, velocity, thermal_energy)
    isfinite(mass) && _stored_positive(mass) ||
        throw(ArgumentError("electron bulk mass must be finite and positive"))
    all(isfinite, velocity) || throw(ArgumentError("electron bulk velocity must be finite"))
    isfinite(thermal_energy) && _stored_nonnegative(thermal_energy) ||
        throw(ArgumentError("electron thermal energy must be finite and nonnegative"))
    return nothing
end

"""
    ElectronDriftReservoir(mass::T, velocity::NTuple{3,T}, thermal_energy::T)

Homogeneous electron reservoir with finite positive total mass, 3V bulk
velocity and finite nonnegative total thermal energy. Use Float32 or Float64
throughout and units consistent with the ion marker masses and velocities.
"""
mutable struct ElectronDriftReservoir{T<:Union{Float32,Float64}}
    const mass::T
    velocity::NTuple{3,T}
    thermal_energy::T

    function ElectronDriftReservoir(
        mass::T,
        velocity::NTuple{3,T},
        thermal_energy::T,
    ) where {T<:Union{Float32,Float64}}
        _validate_electron_drift_reservoir(mass, velocity, thermal_energy)
        return new{T}(mass, velocity, thermal_energy)
    end
end

function _electron_drift_nonnegative(name, value::Real, ::Type{T}) where {T}
    isfinite(value) && _stored_nonnegative(value) ||
        throw(ArgumentError("$name must be finite and nonnegative"))
    stored = _require_finite_nonnegative_real(name, value, T)
    !_particle_stored_zero(value) &&
        _particle_stored_zero(stored) &&
        throw(ArgumentError("nonzero $name must survive precision conversion"))
    return stored
end

const _ELECTRON_DRIFT_COEFFICIENT_BITS = 288

function _electron_drift_small_transfer(depth::_ElectronDriftQ, unit::BigInt)
    # (1-exp(-x))/x is the alternating x^j/(j+1)! series. For x <= 1
    # each term shrinks by at least two. Integer flooring accumulates less
    # than two units of error per term and the first omitted term is <2 units.
    term = total = unit
    n, d = numerator(depth), denominator(depth)
    for j = 1:_ELECTRON_DRIFT_COEFFICIENT_BITS
        term = div(term * n, d * (j + 1))
        iszero(term) && break
        total += isodd(j) ? -term : term
    end
    return depth * (total // unit)
end

function _electron_drift_transfer(depth::_ElectronDriftQ)
    # exp(-4096) < 2^-5900, below the weighted IEEE endpoint scales.
    depth >= 4096 && return one(_ElectronDriftQ)
    bits = _ELECTRON_DRIFT_COEFFICIENT_BITS
    unit = BigInt(1) << bits
    depth <= 1 && return _electron_drift_small_transfer(depth, unit)
    # Retain the surviving fraction in stiff cases. Reduce to (1/2,1],
    # then square with a relative dyadic scale at every level. There are
    # at most twelve squarings, leaving over 250 relative accuracy bits.
    squarings = 0
    while depth > 1
        depth /= 2
        squarings += 1
    end
    remaining = 1 - _electron_drift_small_transfer(depth, unit)
    mantissa = div(numerator(remaining) << bits, denominator(remaining))
    exponent = bits
    for _ = 1:squarings
        square = mantissa^2
        trim = max(0, ndigits(square; base = 2) - bits)
        mantissa = square >> trim
        exponent = 2 * exponent - trim
    end
    return 1 - mantissa // (BigInt(1) << exponent)
end

function _electron_drift_pair(ue, ui, me, mi, transfer)
    relative = map(-, ui, ue)
    reduced_mass = me * mi / (me + mi)
    impulse = map(v -> reduced_mass * transfer * v, relative)
    electron = map((v, P) -> v + P / me, ue, impulse)
    ion = map((v, P) -> v - P / mi, ui, impulse)
    heat = reduced_mass * transfer * (2 - transfer) * sum(abs2, relative) / 2
    return electron, ion, heat
end

function _electron_drift_symmetric!(
    means,
    masses,
    ue,
    me,
    active,
    full,
    half,
    heating,
    seed_directions = nothing,
)
    count = length(active)
    for j in Iterators.flatten((eachindex(active), (count-1):-1:1))
        i = active[j]
        transfer = j == count ? full[i] : half[i]
        if seed_directions !== nothing && iszero(heating[i])
            seed_directions[i] = map(-, means[i], ue)
        end
        ue, means[i], heat = _electron_drift_pair(ue, means[i], me, masses[i], transfer)
        heating[i] += heat
    end
    return ue
end

function _electron_drift_store(::Type{T}, value, name) where {T}
    stored = _from_exact(T, value)
    isfinite(stored) || throw(ArgumentError("electron drift $name is outside the stored range"))
    return stored
end

function _electron_drift_ion_velocity(ps::ParticleSet{D,T}, shift) where {D,T}
    return ntuple(3) do c
        old = ps.v[c]
        iszero(shift[c]) && return old
        return map(eachindex(old)) do p
            iszero(ps.weight[p]) && return old[p]
            target = _exact_rational(old[p]) + shift[c]
            return _electron_drift_store(T, target, "ion velocity")
        end
    end
end

function _electron_drift_ion_moments(ps)
    z = zero(_ElectronDriftQ)
    mass = kinetic = z
    px = py = pz = z
    species_mass = _exact_rational(ps.m)
    for p in eachindex(ps.weight)
        iszero(ps.weight[p]) && continue
        marker_mass = species_mass * _exact_rational(ps.weight[p])
        velocity = ntuple(c -> _exact_rational(ps.v[c][p]), 3)
        mass += marker_mass
        kinetic += marker_mass * sum(abs2, velocity) / 2
        px += marker_mass * velocity[1]
        py += marker_mass * velocity[2]
        pz += marker_mass * velocity[3]
    end
    return (; mass, kinetic, momentum = (px, py, pz))
end

function _electron_drift_budget(ions, electron_velocity, mass, thermal)
    z = zero(_ElectronDriftQ)
    ion_kinetic = sum(m -> m.kinetic, ions; init = z)
    ion_momentum = ntuple(c -> sum(m -> m.momentum[c], ions; init = z), 3)
    electron_momentum = map(v -> mass * v, electron_velocity)
    electron_bulk = mass * sum(abs2, electron_velocity) / 2
    return (
        ion_kinetic = ion_kinetic,
        ion_momentum = ion_momentum,
        electron_bulk = electron_bulk,
        electron_momentum = electron_momentum,
        electron_thermal = thermal,
        momentum = map(+, ion_momentum, electron_momentum),
        energy = ion_kinetic + electron_bulk + thermal,
    )
end

"""
    electron_ion_drift_exchange!(electrons, species, dt; relaxation_rates)

Apply a closed homogeneous bulk-drift source to independent CPU ion populations
and an [`ElectronDriftReservoir`](@ref). `relaxation_rates` is a tuple or vector
of nonnegative relative-velocity decay frequencies in inverse time units, one
per population. Each species receives a common velocity shift and the electrons
receive the opposite impulse. All removed drift energy goes into electron heat.
Returns exact represented before/after reservoirs, modeled heating and signed
rounding defects. Prepares all endpoints and the report before publishing any
state. See `docs/ELECTRON_ION_CELL_DRAG.md` for the split and domain.
"""
function electron_ion_drift_exchange!(
    electrons::ElectronDriftReservoir{T},
    species::Vector{<:ParticleSet{D,T}},
    dt::Real;
    relaxation_rates::Union{Tuple,Vector},
) where {D,T}
    Base.rounding(T) === RoundNearest && !Base.get_zero_subnormals() || throw(
        ArgumentError("electron drift exchange requires nearest rounding and gradual underflow"),
    )
    _check_spatial_dimension(D)
    _validate_electron_drift_reservoir(electrons.mass, electrons.velocity, electrons.thermal_energy)
    all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) ||
        throw(ArgumentError("electron drift exchange requires Vector-backed ion storage"))
    _validate_hybrid_species(species)
    h = _electron_drift_nonnegative("electron drift duration", dt, T)
    length(relaxation_rates) == length(species) ||
        throw(DimensionMismatch("electron drift exchange requires one rate per ion population"))
    all(r -> r isa Real, relaxation_rates) ||
        throw(ArgumentError("electron drift relaxation rates must be real"))
    rates = T[
        _electron_drift_nonnegative("electron drift relaxation rate", r, T) for
        r in relaxation_rates
    ]

    Q = _exact_rational
    qzero = zero(_ElectronDriftQ)
    ion_moments = map(_electron_drift_ion_moments, species)
    original_ion_mean = map(ion_moments) do m
        return iszero(m.mass) ? m.momentum : map(p -> p / m.mass, m.momentum)
    end
    ion_mean = copy(original_ion_mean)
    original_electron_velocity = map(Q, electrons.velocity)
    electron_mass = Q(electrons.mass)
    thermal = Q(electrons.thermal_energy)
    heating = fill(qzero, length(species))
    active = findall(eachindex(species)) do i
        return !iszero(h) && !iszero(rates[i]) && !iszero(ion_moments[i].mass)
    end
    electron_velocity = if isempty(active)
        original_electron_velocity
    else
        duration = Q(h)
        full, half = fill(qzero, length(species)), fill(qzero, length(species))
        final = last(active)
        for i in active
            depth = Q(rates[i]) * duration
            if i == final
                full[i] = _electron_drift_transfer(depth)
            else
                half[i] = _electron_drift_transfer(depth / 2)
            end
        end
        _electron_drift_symmetric!(
            ion_mean,
            map(m -> m.mass, ion_moments),
            original_electron_velocity,
            electron_mass,
            active,
            full,
            half,
            heating,
        )
    end
    drift_heat = sum(heating; init = qzero)
    velocity = ntuple(3) do c
        electron_velocity[c] == original_electron_velocity[c] && return electrons.velocity[c]
        return _electron_drift_store(T, electron_velocity[c], "electron velocity")
    end
    energy =
        iszero(drift_heat) ? electrons.thermal_energy :
        _electron_drift_store(T, thermal + drift_heat, "electron thermal energy")
    prepared = map(species, ion_mean, original_ion_mean) do ps, target, old
        v = _electron_drift_ion_velocity(ps, map(-, target, old))
        return (m = ps.m, weight = ps.weight, v = v)
    end
    final_ions = map(species, prepared, ion_moments) do ps, state, original
        return ps.v === state.v ? original : _electron_drift_ion_moments(state)
    end

    before = _electron_drift_budget(ion_moments, original_electron_velocity, electron_mass, thermal)
    after = _electron_drift_budget(final_ions, map(Q, velocity), electron_mass, Q(energy))
    thermal_rounding = after.electron_thermal - before.electron_thermal - drift_heat
    kinetic_rounding =
        (after.ion_kinetic - before.ion_kinetic) +
        (after.electron_bulk - before.electron_bulk) +
        drift_heat
    report = (
        dt = h,
        before = before,
        after = after,
        drift_heating = drift_heat,
        heating_by_species = heating,
        momentum_defect = map(-, after.momentum, before.momentum),
        energy_defect = after.energy - before.energy,
        kinetic_rounding = kinetic_rounding,
        thermal_rounding = thermal_rounding,
    )
    for (ps, state) in zip(species, prepared), c = 1:3
        ps.v[c] === state.v[c] || copyto!(ps.v[c], state.v[c])
    end
    electrons.velocity = velocity
    electrons.thermal_energy = energy
    return report
end
