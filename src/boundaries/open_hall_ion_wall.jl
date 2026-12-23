# Exact post-kick axial drift and material accounting shared by
# the serial and native-pencil open Hall boundary owners.
const _OpenHallIonWall = @NamedTuple{
    contacts::BigInt,
    normal_impulse::Rational{BigInt},
    normal_position_rounding::Rational{BigInt},
    absolute_normal_position_rounding::Rational{BigInt},
}

struct _OpenHallIonWallHistory
    last::Vector{_OpenHallIonWall}
    cumulative::Vector{_OpenHallIonWall}
    opening_momentum::NTuple{3,_OpenHallQ}

    function _OpenHallIonWallHistory(
        last::Vector{_OpenHallIonWall},
        cumulative::Vector{_OpenHallIonWall},
        opening_momentum::NTuple{3,_OpenHallQ},
    )
        return new(last, cumulative, opening_momentum)
    end
end

struct _OpenHallPartialIonBoundary{T}
    fraction::NTuple{2,T}
    geometry::NTuple{2,Symbol}
    max_contacts::Int
end

# Bound per-impact exact arithmetic for partial laws. Pure specular paths
# continue to use the constant-work geometric crossing count.
const _OPEN_HALL_DEFAULT_PARTIAL_CONTACT_LIMIT = 4096

struct _OpenHallPartialIonWall
    reflection::_OpenHallIonWall
    absorbed::_OpenHallExchange
    incident_mass::_OpenHallQ
    absolute_mass_rounding::_OpenHallQ
    depletions::BigInt
end

struct _OpenHallPartialIonWallHistory
    last::Vector{_OpenHallPartialIonWall}
    cumulative::Vector{_OpenHallPartialIonWall}
    opening_momentum::NTuple{3,_OpenHallQ}

    function _OpenHallPartialIonWallHistory(
        last::Vector{_OpenHallPartialIonWall},
        cumulative::Vector{_OpenHallPartialIonWall},
        opening_momentum::NTuple{3,_OpenHallQ},
    )
        return new(last, cumulative, opening_momentum)
    end
end

_open_hall_ion_wall_history_type(::NTuple{2,Symbol}) = _OpenHallIonWallHistory
_open_hall_ion_wall_history_type(::_OpenHallPartialIonBoundary) = _OpenHallPartialIonWallHistory

_open_hall_ion_wall_arrays(::Nothing) = ()
_open_hall_ion_wall_arrays(history::Union{_OpenHallIonWallHistory,_OpenHallPartialIonWallHistory}) =
    (history.last, history.cumulative)

_open_hall_ion_wall_policy(::NTuple{2,Symbol}) = :stationary_axial_specular_exact_drift_v1
_open_hall_ion_wall_policy(::_OpenHallPartialIonBoundary) = :stationary_axial_partial_absorption_v1
_open_hall_ion_face_is_absorbing(walls::NTuple{2,Symbol}, side) = walls[side] === :absorbing
_open_hall_ion_face_is_absorbing(walls::_OpenHallPartialIonBoundary, side) =
    _open_hall_ion_face_is_absorbing(walls.geometry, side)

# Electrons carry their enthalpy through a specular wall only with the current, not with the ions.
const _OPEN_HALL_WALL_ENTHALPY = :current_only_v1

# The faces that no ion crosses.
_open_hall_specular_faces(policy::NTuple{2,Symbol}) = map(==(:specular), policy)
_open_hall_specular_faces(policy::_OpenHallPartialIonBoundary) = map(iszero, policy.fraction)
_open_hall_specular_faces(policy) = (false, false)

function _open_hall_ion_boundary(policy)
    policy isa NTuple{2,Symbol} && all(p -> p in (:absorbing, :specular), policy) || throw(
        ArgumentError(
            "open Hall ion_boundary requires a left/right pair of :absorbing or :specular",
        ),
    )
    return policy == (:absorbing, :absorbing) ? nothing : policy
end

function _open_hall_ion_boundary(
    policy,
    ::Type{T},
    max_contacts;
    sheath_potential = nothing,
) where {T}
    policy isa Tuple && length(policy) == 2 ||
        throw(ArgumentError("open Hall ion_boundary requires one left and one right face law"))
    fractions = map(policy) do entry
        entry === :absorbing && return one(T)
        entry === :specular && return zero(T)
        entry isa Real && isfinite(entry) && 0 <= entry <= 1 || throw(
            ArgumentError(
                "open Hall ion faces require :absorbing, :specular or a fraction in [0, 1]",
            ),
        )
        value = _require_finite_real("open Hall absorption fraction", entry, T)
        iszero(entry) && return zero(T)
        isone(entry) && return one(T)
        0 < value < 1 || throw(
            ArgumentError(
                "partial ion absorption fraction must remain inside (0, 1) at grid precision",
            ),
        )
        return value
    end
    potential = _open_hall_ion_sheath_potential(sheath_potential, T)
    if !all(iszero, potential)
        bound = _open_hall_limit("max_ion_wall_contacts", max_contacts)
        bound > 0 || throw(ArgumentError("open Hall ion sheath requires a positive contact limit"))
        return _OpenHallSheathIonBoundary(fractions, potential, bound)
    end
    if all(value -> iszero(value) || isone(value), fractions)
        return _open_hall_ion_boundary(
            map(value -> isone(value) ? :absorbing : :specular, fractions),
        )
    end
    bound = _open_hall_limit("max_ion_wall_contacts", max_contacts)
    bound > 0 || throw(ArgumentError("partial ion absorption requires a positive contact limit"))
    geometry = map(value -> isone(value) ? :absorbing : :specular, fractions)
    return _OpenHallPartialIonBoundary(fractions, geometry, bound)
end

function _open_hall_ion_path(position, velocity, age, lengths, ::Nothing)
    path = _open_hall_ballistic(position, velocity, age, lengths)
    return (; path..., velocity)
end

function _open_hall_axial_flight(position, velocity, age, lengths)
    Q = _exact_rational
    x, normal, L = Q(position[1]), Q(velocity[1]), Q(lengths[1])
    first_face = normal > 0 ? 2 : 1
    distance = first_face == 1 ? x : L - x
    travel = abs(normal) * age
    return (; x, normal, L, first_face, distance, travel)
end

function _open_hall_ion_path(position, velocity, age, lengths, walls::NTuple{2,Symbol})
    flight = _open_hall_axial_flight(position, velocity, age, lengths)
    return _open_hall_ion_path(position, velocity, age, lengths, walls, flight)
end

function _open_hall_ion_path(position, velocity, age, lengths, walls::NTuple{2,Symbol}, flight)
    Q = _exact_rational
    (; x, normal, L, first_face, distance, travel) = flight
    if iszero(normal) || travel < distance
        normal_end = first_face == 1 ? x - travel : x + travel
        endpoint = _open_hall_ballistic_coordinates(position, velocity, age, lengths, normal_end)
        return (face = 0, position = endpoint, velocity = velocity)
    elseif walls[first_face] === :absorbing
        return (face = first_face, position = nothing, velocity = velocity)
    end

    other = 3 - first_face
    remaining = travel - distance
    if walls[other] === :absorbing && remaining >= L
        return (
            face = other,
            position = nothing,
            velocity = Base.setindex(velocity, -velocity[1], 1),
            contacts = ntuple(i -> BigInt(i == first_face), Val(2)),
            last_face = first_face,
            normal_rounding = zero(L),
        )
    end

    # The first inclusive contact has occurred. Each subsequent full box
    # length adds one contact, including an exact tie at the final instant.
    # With an absorbing opposite face the branch above has removed all
    # such trajectories. The quotient avoids looping over wall crossings.
    crossings = fld(remaining, L)
    remainder = remaining - crossings * L
    last_face = iseven(crossings) ? first_face : other
    first_count = BigInt(1) + fld(crossings, 2)
    other_count = cld(crossings, 2)
    contacts = first_face == 1 ? (first_count, other_count) : (other_count, first_count)
    outgoing = iseven(crossings) ? Base.setindex(velocity, -velocity[1], 1) : velocity
    normal_end = last_face == 1 ? remainder : L - remainder
    endpoint = _open_hall_ballistic_coordinates(position, velocity, age, lengths, normal_end)
    return (
        face = 0,
        position = endpoint,
        velocity = outgoing,
        contacts = contacts,
        last_face = last_face,
        normal_rounding = Q(endpoint[1]) - normal_end,
    )
end

_open_hall_empty_ion_wall(::Nothing, n) = nothing
function _open_hall_empty_ion_wall_row()
    z = zero(_OpenHallQ)
    return _OpenHallIonWall((BigInt(0), z, z, z))
end
function _open_hall_empty_ion_wall(walls::NTuple{2,Symbol}, n)
    return fill(_open_hall_empty_ion_wall_row(), n)
end
function _open_hall_empty_ion_wall(walls::_OpenHallPartialIonBoundary, n)
    z = zero(_OpenHallQ)
    return fill(
        _OpenHallPartialIonWall(
            _open_hall_empty_ion_wall_row(),
            _OpenHallExchange(),
            z,
            z,
            BigInt(0),
        ),
        n,
    )
end

@inline _open_hall_ion_wall_add(::Nothing, ::Nothing) = nothing
@inline function _open_hall_ion_wall_add(a::_OpenHallIonWall, b::_OpenHallIonWall, sign = 1)
    return _OpenHallIonWall((
        a.contacts + sign * b.contacts,
        a.normal_impulse + sign * b.normal_impulse,
        a.normal_position_rounding + sign * b.normal_position_rounding,
        a.absolute_normal_position_rounding + sign * b.absolute_normal_position_rounding,
    ))
end
function _open_hall_ion_wall_add(a::_OpenHallPartialIonWall, b::_OpenHallPartialIonWall, sign = 1)
    return _OpenHallPartialIonWall(
        _open_hall_ion_wall_add(a.reflection, b.reflection, sign),
        _open_hall_exchange_add(a.absorbed, b.absorbed, sign),
        a.incident_mass + sign * b.incident_mass,
        a.absolute_mass_rounding + sign * b.absolute_mass_rounding,
        a.depletions + sign * b.depletions,
    )
end
function _open_hall_ion_wall_add(a::Vector{_OpenHallIonWall}, b::Vector{_OpenHallIonWall})
    axes(a) == axes(b) || throw(DimensionMismatch("open Hall ion wall layouts differ"))
    return map(_open_hall_ion_wall_add, a, b)
end
function _open_hall_ion_wall_add(
    a::Vector{_OpenHallPartialIonWall},
    b::Vector{_OpenHallPartialIonWall},
)
    axes(a) == axes(b) || throw(DimensionMismatch("open Hall partial ion wall layouts differ"))
    return map(_open_hall_ion_wall_add, a, b)
end

function _open_hall_note_ion_wall!(ledger, species, momentum, path)
    haskey(path, :contacts) || return nothing
    for side = 1:2
        count = path.contacts[side]
        iszero(count) && continue
        impulse = (side == 1 ? -2 : 2) * abs(momentum) * count
        rounding = side == path.last_face ? path.normal_rounding : zero(impulse)
        slot = 2 * (species - 1) + side
        event = _OpenHallIonWall((count, impulse, rounding, abs(rounding)))
        ledger[slot] = _open_hall_ion_wall_add(ledger[slot], event)
    end
    return nothing
end

function _open_hall_apply_ion_boundary!(
    ledger,
    s,
    ps,
    position,
    velocity,
    weight,
    age,
    lengths,
    walls,
)
    path = _open_hall_ion_path(position, velocity, age, lengths, walls)
    if ledger !== nothing && haskey(path, :contacts)
        Q = _exact_rational
        _open_hall_note_ion_wall!(ledger, s, Q(ps.m) * Q(weight) * Q(velocity[1]), path)
    end
    return (face = path.face, position = path.position, velocity = path.velocity, weight = weight)
end

# Endpoint of a flight that certainly stays strictly inside the box, or nothing.
# One FMA rounds the exact endpoint once. Rounding is monotone, so a rounded
# endpoint strictly between two stored faces has its exact value there as well,
# and a straight flight from inside the box then never reaches a face.
@inline function _open_hall_interior_flight(
    position::NTuple{D,T},
    velocity::NTuple{3,T},
    h::T,
    lengths::NTuple{D,T},
) where {D,T<:Union{Float32,Float64}}
    _boris_accuracy_mode() || return nothing
    endpoint = ntuple(d -> fma(velocity[d], h, position[d]), Val(D))
    inside = all(ntuple(d -> zero(T) < endpoint[d] < lengths[d], Val(D)))
    return inside & (zero(T) <= position[1] <= lengths[1]) ? endpoint : nothing
end

# Full-step flight of an old particle. `duration` is the exact value of `h`.
# One concrete result type, so no ion's result is boxed: the wall paths return several
# named tuples. An exit keeps its opening position, which no caller reads.
function _open_hall_advance_ion!(
    ledger,
    s,
    ps,
    position,
    velocity,
    weight,
    h,
    duration,
    lengths,
    walls,
)
    endpoint = _open_hall_interior_flight(position, velocity, h, lengths)
    endpoint === nothing || return (; face = 0, position = endpoint, velocity, weight)
    path = _open_hall_apply_ion_boundary!(
        ledger,
        s,
        ps,
        position,
        velocity,
        weight,
        duration,
        lengths,
        walls,
    )
    landing = path.position === nothing ? position : path.position
    return (;
        face = path.face::Int,
        position = landing::typeof(position),
        velocity = path.velocity::typeof(velocity),
        weight = path.weight::typeof(weight),
    )
end

# Exact weighted sums of one population's kicks, before its mass and charge.
struct _OpenHallKickSums
    momentum::NTuple{3,_ExactTripleSum}
    twice_energy::_ExactTripleSum
    twice_work::_ExactTripleSum
end
_OpenHallKickSums() =
    _OpenHallKickSums(ntuple(_ -> _ExactTripleSum(), Val(3)), _ExactTripleSum(), _ExactTripleSum())

@inline function _open_hall_note_kick!(sums::_OpenHallKickSums, weight, before, after, electric)
    unit = one(weight)
    for c = 1:3
        a, b, e = after[c], before[c], electric[c]
        _add_product!(sums.momentum[c], weight, a, unit)
        _add_product!(sums.momentum[c], weight, -b, unit)
        _add_product!(sums.twice_energy, weight, a, a)
        _add_product!(sums.twice_energy, weight, b, -b)
        _add_product!(sums.twice_work, weight, e, a)
        _add_product!(sums.twice_work, weight, e, b)
    end
    return nothing
end

function _open_hall_kick_totals(sums::_OpenHallKickSums, ps, duration)
    Q = _exact_rational
    mass = Q(ps.m)
    energy = mass * Q(sums.twice_energy) / 2
    work = duration * Q(ps.q) * Q(sums.twice_work) / 2
    return energy, work, map(p -> mass * Q(p), sums.momentum)
end

function _open_hall_fractional_ion_split(weight::T, fraction, m, q, incident) where {T}
    Q = _exact_rational
    represented_weight = Q(weight)
    ideal = represented_weight * (1 - fraction)
    remaining = _from_exact(T, ideal)
    if iszero(remaining)
        # When the retained record vanishes, the entire incident record exits.
        z = zero(_OpenHallQ)
        return (remaining, _OpenHallExchange(), z, z)
    end
    represented_remaining = Q(remaining)
    removed = represented_weight - represented_remaining
    absorbed =
        iszero(removed) ? _OpenHallExchange() :
        _open_hall_event_exact(m * removed, q * removed, incident)
    return (remaining, absorbed, m * represented_weight, m * abs(represented_remaining - ideal))
end

function _open_hall_apply_ion_boundary!(
    ledger::Vector{_OpenHallPartialIonWall},
    s,
    ps,
    position,
    velocity,
    weight::T,
    age,
    lengths,
    walls::_OpenHallPartialIonBoundary{T},
) where {T}
    path = _open_hall_ion_path(position, velocity, age, lengths, walls.geometry)
    if !haskey(path, :contacts)
        return (
            face = path.face,
            position = path.position,
            velocity = path.velocity,
            weight = weight,
        )
    end
    contacts = sum(path.contacts)
    allowed = Int(min(contacts, walls.max_contacts))
    Q = _exact_rational
    m, q, speed = Q(ps.m), Q(ps.q), abs(Q(velocity[1]))
    fractions = map(Q, walls.fraction)
    tangent = (Q(velocity[2]), Q(velocity[3]))
    face = velocity[1] > 0 ? 2 : 1
    incoming = velocity
    z = zero(_OpenHallQ)
    no_absorption = _OpenHallExchange()
    for impact = 1:allowed
        slot = 2(s - 1) + face
        fraction = fractions[face]
        absorbed, incident_mass, mass_rounding = no_absorption, z, z
        if !iszero(fraction) && !iszero(weight)
            incident = (face == 1 ? -speed : speed, tangent...)
            remaining, absorbed, incident_mass, mass_rounding =
                _open_hall_fractional_ion_split(weight, fraction, m, q, incident)
            if iszero(remaining)
                event = _OpenHallPartialIonWall(
                    _open_hall_empty_ion_wall_row(),
                    no_absorption,
                    z,
                    z,
                    BigInt(1),
                )
                ledger[slot] = _open_hall_ion_wall_add(ledger[slot], event)
                return (face = face, position = nothing, velocity = incoming, weight = weight)
            end
            weight = remaining
        end
        rounding = path.face == 0 && impact == contacts ? path.normal_rounding : z
        impulse = (face == 1 ? -2 : 2) * m * Q(weight) * speed
        reflection = _OpenHallIonWall((BigInt(1), impulse, rounding, abs(rounding)))
        event =
            _OpenHallPartialIonWall(reflection, absorbed, incident_mass, mass_rounding, BigInt(0))
        ledger[slot] = _open_hall_ion_wall_add(ledger[slot], event)
        incoming = Base.setindex(incoming, -incoming[1], 1)
        face = 3 - face
    end
    contacts <= walls.max_contacts ||
        throw(ArgumentError("partial ion absorption exceeds max_ion_wall_contacts"))
    return (face = path.face, position = path.position, velocity = path.velocity, weight = weight)
end

_open_hall_wall_loss(exits, wall) = exits
_open_hall_wall_absorbed(row::_OpenHallPartialIonWall) = row.absorbed
function _open_hall_absorbed_loss(exits, wall, rows)
    absorbed = foldl(
        _open_hall_exchange_add,
        (_open_hall_wall_absorbed(wall[i]) for i in rows);
        init = _OpenHallExchange(),
    )
    weight_loss = _OpenHallExchange(
        BigInt(0),
        absorbed.mass,
        absorbed.charge,
        absorbed.momentum,
        absorbed.kinetic,
    )
    return _open_hall_exchange_add(exits, weight_loss)
end
_open_hall_wall_loss(exits, wall::Vector{_OpenHallPartialIonWall}, rows = eachindex(wall)) =
    _open_hall_absorbed_loss(exits, wall, rows)
_open_hall_wall_loss(exits, wall, rows) = exits

_open_hall_wall_row_impulse(row::_OpenHallIonWall) = row.normal_impulse
_open_hall_wall_row_impulse(row::_OpenHallPartialIonWall) = row.reflection.normal_impulse
_open_hall_normal_wall_impulse(ledger) =
    sum(_open_hall_wall_row_impulse, ledger; init = zero(Rational{BigInt}))
_open_hall_normal_wall_impulse(::Nothing, species) = zero(Rational{BigInt})
_open_hall_normal_wall_impulse(ledger, species) =
    _open_hall_wall_row_impulse(ledger[2*species-1]) +
    _open_hall_wall_row_impulse(ledger[2*species])

_open_hall_ion_momentum(momentum, kick, ::Nothing) = map(+, momentum, kick)
function _open_hall_ion_momentum(momentum, kick, wall)
    total = map(+, momentum, kick)
    return Base.setindex(total, total[1] - _open_hall_normal_wall_impulse(wall), 1)
end

function _open_hall_validate_ion_wall(::Nothing, ledger, exits, extent, supply, scalars = nothing)
    ledger === nothing || throw(ArgumentError("open Hall wall receipt requires an ion boundary"))
    return nothing
end
function _open_hall_validate_ion_wall(
    walls::NTuple{2,Symbol},
    ledger,
    exits,
    extent,
    supply_count,
    scalars = nothing,
)
    ledger isa Vector{_OpenHallIonWall} && length(ledger) == length(exits) ||
        throw(ArgumentError("open Hall needs one exact wall receipt per species and x face"))
    Q = _exact_rational
    # The largest nearest-rounding error on [0,L] is bounded by half the
    # gap directly below the represented extent. Each contact can account
    # for at most one retained endpoint in this conservative check.
    max_rounding = (Q(extent) - Q(prevfloat(extent))) / 2
    contact_balance = BigInt(0)
    for i in eachindex(ledger)
        side = isodd(i) ? 1 : 2
        row = ledger[i]
        impulse = row.normal_impulse
        rounding = row.normal_position_rounding
        magnitude = row.absolute_normal_position_rounding
        _open_hall_finite_scalars((impulse, rounding, magnitude))
        row.contacts >= 0 &&
            (side == 1 ? impulse <= 0 : impulse >= 0) &&
            abs(rounding) <= magnitude <= row.contacts * max_rounding ||
            throw(ArgumentError("open Hall wall contact receipt has invalid impulse or rounding"))
        if walls[side] === :absorbing || iszero(row.contacts)
            all(iszero, values(row)) ||
                throw(ArgumentError("open Hall wall work requires a specular contact"))
        end
        if walls[side] === :specular
            iszero(exits[i].count) ||
                throw(ArgumentError("open Hall specular wall cannot carry an ion exit"))
        end
        iszero(supply_count) &&
            !iszero(row.contacts) &&
            throw(ArgumentError("open Hall wall contacts require at least one supplied ion"))
        contact_balance += side == 1 ? -row.contacts : row.contacts
    end
    # Alternating contacts differ by at most one per trajectory. For one
    # reflecting face this is also the bound on the total contact count.
    abs(contact_balance) <= supply_count ||
        throw(ArgumentError("open Hall wall contact imbalance exceeds the supplied ions"))
    return nothing
end

function _open_hall_validate_fractional_ion_row(
    row,
    exit,
    fraction,
    q,
    m,
    side,
    contacts,
    budget,
    ::Type{T},
) where {T}
    Q = _exact_rational
    absorbed = row.absorbed
    _open_hall_exchange_valid(
        _OpenHallExchange(
            absorbed.count,
            absorbed.mass,
            abs(absorbed.charge),
            absorbed.momentum,
            absorbed.kinetic,
        ),
    )
    _open_hall_finite_scalars((row.incident_mass, row.absolute_mass_rounding))
    if 0 < fraction < 1
        half_subnormal = Q(nextfloat(zero(T))) / 2
        round_bound =
            Q(eps(T)) * (1 - fraction) * row.incident_mass / 2 + half_subnormal * m * contacts
        depletion_bound = half_subnormal * m * row.depletions / (1 - fraction)
        absorbed.mass <= row.incident_mass &&
            iszero(absorbed.count) == iszero(absorbed.mass) &&
            (!iszero(contacts) || iszero(row.incident_mass)) &&
            absorbed.charge * m == absorbed.mass * q &&
            (
                iszero(absorbed.mass) ||
                (side == 1 ? absorbed.momentum[1] < 0 : absorbed.momentum[1] > 0)
            ) &&
            absorbed.count <= contacts &&
            abs(absorbed.mass - fraction * row.incident_mass) <=
            row.absolute_mass_rounding <=
            round_bound &&
            row.depletions == exit.count &&
            exit.mass <= depletion_bound &&
            (
                iszero(row.depletions) ||
                (exit.mass > 0 && (side == 1 ? exit.momentum[1] < 0 : exit.momentum[1] > 0))
            ) &&
            contacts + row.depletions <= budget ||
            throw(ArgumentError("open Hall partial-absorption receipt violates its face law"))
    else
        _open_hall_exchange_equal(absorbed, _OpenHallExchange()) &&
            all(iszero, (row.incident_mass, row.absolute_mass_rounding, row.depletions)) ||
            throw(ArgumentError("open Hall partial-absorption receipt requires a fractional face"))
    end
    return nothing
end

function _open_hall_validate_ion_wall(
    walls::_OpenHallPartialIonBoundary{T},
    ledger,
    exits,
    extent::T,
    supply_count,
    scalars,
) where {T}
    ledger isa Vector{_OpenHallPartialIonWall} &&
        length(ledger) == length(exits) == 2length(scalars) || throw(
        ArgumentError("open Hall needs one exact partial-absorption receipt per species and face"),
    )
    zero_exit = _OpenHallExchange()
    # The shared specular checks certify reflected counts, impulse and position.
    # Whole-record depletions on partial faces are certified separately below.
    reflective_exits =
        [0 < walls.fraction[isodd(i) ? 1 : 2] < 1 ? zero_exit : exits[i] for i in eachindex(exits)]
    _open_hall_validate_ion_wall(
        walls.geometry,
        map(row -> row.reflection, ledger),
        reflective_exits,
        extent,
        supply_count,
    )
    Q = _exact_rational
    budget = BigInt(supply_count) * walls.max_contacts
    for i in eachindex(ledger)
        side = isodd(i) ? 1 : 2
        row = ledger[i]
        fraction = Q(walls.fraction[side])
        q, m = map(Q, scalars[cld(i, 2)])
        _open_hall_validate_fractional_ion_row(
            row,
            exits[i],
            fraction,
            q,
            m,
            side,
            row.reflection.contacts,
            budget,
            T,
        )
    end
    sum(row -> row.reflection.contacts + row.depletions, ledger; init = BigInt(0)) <= budget ||
        throw(ArgumentError("open Hall material receipts exceed the bounded trajectory contacts"))
    return nothing
end

_open_hall_wall_needs_factors(walls) = false
_open_hall_wall_needs_factors(walls::_OpenHallPartialIonBoundary) = true

include("open_hall_ion_sheath.jl")
