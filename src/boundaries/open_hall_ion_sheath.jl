# Thin prescribed potential step. All particle records and the pre-existing
# conservation ledgers use the plasma-side phase. Arrival energies refer to
# the material side of the sheath.
struct _OpenHallSheathIonBoundary{T}
    fraction::NTuple{2,T}
    potential::NTuple{2,T}
    max_contacts::Int
end

struct _OpenHallSheathWall
    wall::_OpenHallPartialIonWall
    blocked_contacts::BigInt
    blocked_charge::_OpenHallQ
    blocked_normal_energy::_OpenHallQ
    collected_normal_energy::_OpenHallQ
    material_normal_energy::_OpenHallQ
    material_energy::_OpenHallQ
    sheath_work::_OpenHallQ
end

struct _OpenHallSheathWallHistory
    last::Vector{_OpenHallSheathWall}
    cumulative::Vector{_OpenHallSheathWall}
    opening_momentum::NTuple{3,_OpenHallQ}

    function _OpenHallSheathWallHistory(
        last::Vector{_OpenHallSheathWall},
        cumulative::Vector{_OpenHallSheathWall},
        opening_momentum::NTuple{3,_OpenHallQ},
    )
        return new(last, cumulative, opening_momentum)
    end
end

_open_hall_ion_wall_history_type(::_OpenHallSheathIonBoundary) = _OpenHallSheathWallHistory
_open_hall_ion_wall_arrays(history::_OpenHallSheathWallHistory) = (history.last, history.cumulative)
_open_hall_ion_wall_policy(::_OpenHallSheathIonBoundary) = :stationary_thin_ion_sheath_absorption_v1
_open_hall_wall_needs_factors(::_OpenHallSheathIonBoundary) = true
# With zero absorption both a barrier turn and a material reflection return the entire ion.
_open_hall_specular_faces(policy::_OpenHallSheathIonBoundary) = map(iszero, policy.fraction)
_open_hall_ion_face_is_absorbing(walls::_OpenHallSheathIonBoundary, side) =
    iszero(walls.potential[side]) && isone(walls.fraction[side])

_open_hall_ion_sheath_potential(::Nothing, ::Type{T}) where {T} = (zero(T), zero(T))
function _open_hall_ion_sheath_potential(potential, ::Type{T}) where {T}
    potential isa Tuple && length(potential) == 2 ||
        throw(ArgumentError("open Hall ion_sheath_potential requires a left/right pair"))
    return map(potential) do value
        value === nothing && return zero(T)
        value isa Real && isfinite(value) ||
            throw(ArgumentError("open Hall ion sheath potential must be finite and real"))
        iszero(value) && return zero(T)
        stored = _require_finite_real("open Hall ion sheath potential", value, T)
        !iszero(stored) ||
            throw(ArgumentError("open Hall ion sheath potential disappears at grid precision"))
        stored
    end
end

function _open_hall_empty_ion_wall(walls::_OpenHallSheathIonBoundary, n)
    z = zero(_OpenHallQ)
    partial = _OpenHallPartialIonWall(
        _open_hall_empty_ion_wall_row(),
        _OpenHallExchange(),
        z,
        z,
        BigInt(0),
    )
    return fill(_OpenHallSheathWall(partial, BigInt(0), z, z, z, z, z, z), n)
end

function _open_hall_ion_wall_add(a::_OpenHallSheathWall, b::_OpenHallSheathWall, sign = 1)
    return _OpenHallSheathWall(
        _open_hall_ion_wall_add(a.wall, b.wall, sign),
        a.blocked_contacts + sign * b.blocked_contacts,
        a.blocked_charge + sign * b.blocked_charge,
        a.blocked_normal_energy + sign * b.blocked_normal_energy,
        a.collected_normal_energy + sign * b.collected_normal_energy,
        a.material_normal_energy + sign * b.material_normal_energy,
        a.material_energy + sign * b.material_energy,
        a.sheath_work + sign * b.sheath_work,
    )
end
_open_hall_ion_wall_add(a::Vector{_OpenHallSheathWall}, b::Vector{_OpenHallSheathWall}) =
    map(_open_hall_ion_wall_add, a, b)
_open_hall_wall_absorbed(row::_OpenHallSheathWall) = row.wall.absorbed
_open_hall_wall_row_impulse(row::_OpenHallSheathWall) = row.wall.reflection.normal_impulse
_open_hall_wall_loss(exits, wall::Vector{_OpenHallSheathWall}, rows = eachindex(wall)) =
    _open_hall_absorbed_loss(exits, wall, rows)

function _open_hall_ion_sheath_event(
    partial,
    blocked,
    weight,
    charge,
    normal_energy,
    mass,
    loss,
    potential,
)
    z = zero(_OpenHallQ)
    incident_normal = iszero(loss.mass) ? z : loss.mass * normal_energy / mass
    work = -loss.charge * potential
    arrival_normal = incident_normal + work
    arrival_energy = loss.kinetic + work
    arrival_normal >= 0 && arrival_energy >= arrival_normal ||
        throw(ArgumentError("open Hall ion sheath material arrival energy is invalid"))
    return _OpenHallSheathWall(
        partial,
        BigInt(blocked),
        blocked ? weight * charge : z,
        blocked ? weight * normal_energy : z,
        incident_normal,
        arrival_normal,
        arrival_energy,
        work,
    )
end

function _open_hall_apply_ion_boundary!(
    ledger::Vector{_OpenHallSheathWall},
    species,
    ps,
    position,
    velocity,
    weight::T,
    age,
    lengths,
    walls::_OpenHallSheathIonBoundary{T},
) where {T}
    flight = _open_hall_axial_flight(position, velocity, age, lengths)
    if iszero(flight.normal) || flight.travel < flight.distance
        path =
            _open_hall_ion_path(position, velocity, age, lengths, (:absorbing, :absorbing), flight)
        return (face = path.face, position = path.position, velocity = velocity, weight = weight)
    end
    Q = _exact_rational
    mass, charge, speed = Q(ps.m), Q(ps.q), abs(flight.normal)
    potential, fractions = map(Q, walls.potential), map(Q, walls.fraction)
    normal_energy = mass * speed^2 / 2
    blocked = map(drop -> normal_energy <= charge * drop, potential)
    geometry = ntuple(Val(2)) do side
        !blocked[side] && isone(fractions[side]) ? :absorbing : :specular
    end
    path = _open_hall_ion_path(position, velocity, age, lengths, geometry, flight)
    contacts = haskey(path, :contacts) ? sum(path.contacts) : BigInt(0)
    allowed = Int(min(contacts, walls.max_contacts))
    face = flight.first_face
    tangent = (Q(velocity[2]), Q(velocity[3]))
    z = zero(_OpenHallQ)
    empty = _OpenHallExchange()
    for impact = 1:allowed
        slot = 2(species - 1) + face
        normal = face == 1 ? -speed : speed
        incident = (normal, tangent...)
        fraction = fractions[face]
        absorbed, incident_mass, rounding_mass = empty, z, z
        incoming_weight = Q(weight)
        if !blocked[face] && !iszero(fraction) && !iszero(weight)
            remaining, absorbed, incident_mass, rounding_mass =
                _open_hall_fractional_ion_split(weight, fraction, mass, charge, incident)
            if iszero(remaining)
                collected = _open_hall_event_exact(
                    mass * incoming_weight,
                    charge * incoming_weight,
                    incident,
                )
                partial =
                    _OpenHallPartialIonWall(_open_hall_empty_ion_wall_row(), empty, z, z, BigInt(1))
                event = _open_hall_ion_sheath_event(
                    partial,
                    false,
                    incoming_weight,
                    charge,
                    normal_energy,
                    mass,
                    collected,
                    potential[face],
                )
                ledger[slot] = _open_hall_ion_wall_add(ledger[slot], event)
                normal_velocity = face == 1 ? -abs(velocity[1]) : abs(velocity[1])
                exit_velocity = Base.setindex(velocity, normal_velocity, 1)
                return (face = face, position = nothing, velocity = exit_velocity, weight = weight)
            end
            weight = remaining
        end
        rounding = path.face == 0 && impact == contacts ? get(path, :normal_rounding, z) : z
        impulse = 2 * mass * Q(weight) * normal
        reflection = _OpenHallIonWall((BigInt(1), impulse, rounding, abs(rounding)))
        partial =
            _OpenHallPartialIonWall(reflection, absorbed, incident_mass, rounding_mass, BigInt(0))
        event = _open_hall_ion_sheath_event(
            partial,
            blocked[face],
            incoming_weight,
            charge,
            normal_energy,
            mass,
            absorbed,
            potential[face],
        )
        ledger[slot] = _open_hall_ion_wall_add(ledger[slot], event)
        face = 3 - face
    end
    contacts + Int(path.face != 0) <= walls.max_contacts ||
        throw(ArgumentError("open Hall ion sheath exceeds max_ion_wall_contacts"))
    if path.face != 0
        side = path.face
        slot = 2(species - 1) + side
        incident = (Q(path.velocity[1]), tangent...)
        incoming_weight = Q(weight)
        collected =
            _open_hall_event_exact(mass * incoming_weight, charge * incoming_weight, incident)
        partial = _OpenHallPartialIonWall(_open_hall_empty_ion_wall_row(), empty, z, z, BigInt(0))
        event = _open_hall_ion_sheath_event(
            partial,
            false,
            incoming_weight,
            charge,
            normal_energy,
            mass,
            collected,
            potential[side],
        )
        ledger[slot] = _open_hall_ion_wall_add(ledger[slot], event)
    end
    return (face = path.face, position = path.position, velocity = path.velocity, weight = weight)
end

# All impulses on a given face have the same sign. For blocked
# mass M and incident normal energy K, each speed is positive and
# at most sqrt(2q*potential/m). With I the total reflected impulse,
# 4K <= |I| * sqrt(2q*potential/m). When every reflection is blocked
# Cauchy also gives I^2 <= 8 M K, with equality for a single speed.
function _open_hall_blocked_turns_valid(row, contacts, q, m, potential)
    charge, energy = row.blocked_charge, row.blocked_normal_energy
    turns = row.blocked_contacts
    iszero(turns) && return iszero(charge) && iszero(energy)
    barrier = q * potential
    barrier > 0 && 0 <= energy <= potential * charge && iszero(charge) == iszero(energy) ||
        return false
    impulse_squared = row.wall.reflection.normal_impulse^2
    8m * energy^2 <= barrier * impulse_squared || return false
    turns == contacts || return true
    limit = 8 * (m * charge / q) * energy
    return isone(turns) ? impulse_squared == limit : impulse_squared <= limit
end

function _open_hall_validate_ion_wall(
    walls::_OpenHallSheathIonBoundary{T},
    ledger,
    exits,
    extent::T,
    supply_count,
    scalars,
) where {T}
    ledger isa Vector{_OpenHallSheathWall} && length(ledger) == length(exits) == 2length(scalars) ||
        throw(ArgumentError("open Hall needs one exact sheath receipt per species and face"))
    empty = _OpenHallExchange()
    geometry = ntuple(
        side -> _open_hall_ion_face_is_absorbing(walls, side) ? :absorbing : :specular,
        Val(2),
    )
    reflective_exits =
        [iszero(walls.fraction[isodd(i) ? 1 : 2]) ? exits[i] : empty for i in eachindex(exits)]
    _open_hall_validate_ion_wall(
        geometry,
        map(row -> row.wall.reflection, ledger),
        reflective_exits,
        extent,
        supply_count,
    )
    Q = _exact_rational
    budget = BigInt(supply_count) * walls.max_contacts
    total_contacts = BigInt(0)
    for i in eachindex(ledger)
        side = isodd(i) ? 1 : 2
        row = ledger[i]
        fraction, potential = Q(walls.fraction[side]), Q(walls.potential[side])
        q, m = map(Q, scalars[cld(i, 2)])
        contacts = row.wall.reflection.contacts
        blocked = row.blocked_contacts
        _open_hall_finite_scalars((
            row.blocked_charge,
            row.blocked_normal_energy,
            row.collected_normal_energy,
            row.material_normal_energy,
            row.material_energy,
            row.sheath_work,
        ))
        0 <= blocked <= contacts &&
            _open_hall_blocked_turns_valid(row, contacts, q, m, potential) &&
            (!isone(fraction) || blocked == contacts) ||
            throw(ArgumentError("open Hall sheath turn receipt violates its normal energy barrier"))
        _open_hall_validate_fractional_ion_row(
            row.wall,
            exits[i],
            fraction,
            q,
            m,
            side,
            contacts - blocked,
            budget,
            T,
        )
        collected = _open_hall_exchange_add(exits[i], row.wall.absorbed)
        # Native pencils admit signed charges without reservoir injection.
        # Validate the inventory magnitude, then use the signed q/m identity.
        _open_hall_exchange_valid(
            _OpenHallExchange(
                collected.count,
                collected.mass,
                abs(collected.charge),
                collected.momentum,
                collected.kinetic,
            ),
        )
        collected.mass * q == collected.charge * m &&
            (
                iszero(collected.mass) ||
                (side == 1 ? collected.momentum[1] < 0 : collected.momentum[1] > 0)
            ) &&
            row.sheath_work == -potential * collected.charge &&
            row.material_normal_energy == row.collected_normal_energy + row.sheath_work &&
            row.material_energy == collected.kinetic + row.sheath_work &&
            0 <= row.collected_normal_energy <= collected.kinetic &&
            (
                iszero(collected.mass) ? iszero(row.material_normal_energy) :
                row.collected_normal_energy > 0 && row.material_normal_energy > 0
            ) &&
            collected.momentum[1]^2 <= 2 * collected.mass * row.collected_normal_energy &&
            sum(abs2, Base.tail(collected.momentum)) <=
            2 * collected.mass * (collected.kinetic - row.collected_normal_energy) || throw(
            ArgumentError("open Hall sheath material energy and reversible work do not close"),
        )
        total_contacts += contacts + exits[i].count
    end
    total_contacts <= budget ||
        throw(ArgumentError("open Hall sheath receipts exceed bounded contacts"))
    return nothing
end
