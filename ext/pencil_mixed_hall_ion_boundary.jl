const _MixedPencilIonWall = @NamedTuple{
    contacts::BigInt,
    normal_impulse::Rational{BigInt},
    normal_position_rounding::Rational{BigInt},
    absolute_normal_position_rounding::Rational{BigInt},
}

function _mixed_pencil_ion_boundary(policy)
    policy isa NTuple{2,Symbol} && all(p -> p in (:absorbing, :specular), policy) ||
        throw(ArgumentError("mixed Hall ion_boundary requires a left/right pair of :absorbing or :specular"))
    return policy == (:absorbing, :absorbing) ? nothing : policy
end

function _mixed_pencil_ion_path(position, velocity, age, lengths, ::Nothing)
    path = HybridPlasmaPIC._open_hall_ballistic(position, velocity, age, lengths)
    return (; path..., velocity)
end

function _mixed_pencil_ion_path(position, velocity, age, lengths, walls::NTuple{2,Symbol})
    Q = HybridPlasmaPIC._exact_rational
    x, normal, L = Q(position[1]), Q(velocity[1]), Q(lengths[1])
    first_face = normal > 0 ? 2 : 1
    distance = first_face == 1 ? x : L - x
    travel = abs(normal) * age
    if iszero(normal) || travel < distance
        normal_end = first_face == 1 ? x - travel : x + travel
        endpoint = HybridPlasmaPIC._open_hall_ballistic_coordinates(
            position, velocity, age, lengths, normal_end,
        )
        return (face = 0, position = endpoint, velocity = velocity)
    elseif walls[first_face] === :absorbing
        return (face = first_face, position = nothing, velocity = velocity)
    end

    other = 3 - first_face
    remaining = travel - distance
    if walls[other] === :absorbing && remaining >= L
        return (
            face = other, position = nothing, velocity = Base.setindex(velocity, -velocity[1], 1),
            contacts = ntuple(i -> BigInt(i == first_face), Val(2)),
            last_face = first_face, normal_rounding = zero(L),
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
    endpoint = HybridPlasmaPIC._open_hall_ballistic_coordinates(
        position, velocity, age, lengths, normal_end,
    )
    return (
        face = 0, position = endpoint, velocity = outgoing, contacts = contacts,
        last_face = last_face, normal_rounding = Q(endpoint[1]) - normal_end,
    )
end

_mixed_pencil_empty_ion_wall(::Nothing, n) = nothing
function _mixed_pencil_empty_ion_wall(walls::NTuple{2,Symbol}, n)
    z = zero(Rational{BigInt})
    return fill(_MixedPencilIonWall((BigInt(0), z, z, z)), n)
end

@inline _mixed_pencil_ion_wall_add(::Nothing, ::Nothing) = nothing
@inline function _mixed_pencil_ion_wall_add(a::_MixedPencilIonWall, b::_MixedPencilIonWall)
    return _MixedPencilIonWall((
        a.contacts + b.contacts,
        a.normal_impulse + b.normal_impulse,
        a.normal_position_rounding + b.normal_position_rounding,
        a.absolute_normal_position_rounding + b.absolute_normal_position_rounding,
    ))
end
_mixed_pencil_ion_wall_add(a::Vector{_MixedPencilIonWall}, b::Vector{_MixedPencilIonWall}) =
    map(_mixed_pencil_ion_wall_add, a, b)

_mixed_pencil_note_ion_wall!(::Nothing, species, momentum, path) = nothing
function _mixed_pencil_note_ion_wall!(ledger, species, momentum, path)
    haskey(path, :contacts) || return nothing
    for side = 1:2
        count = path.contacts[side]
        iszero(count) && continue
        impulse = (side == 1 ? -2 : 2) * abs(momentum) * count
        rounding = side == path.last_face ? path.normal_rounding : zero(impulse)
        slot = 2 * (species - 1) + side
        event = _MixedPencilIonWall((count, impulse, rounding, abs(rounding)))
        ledger[slot] = _mixed_pencil_ion_wall_add(ledger[slot], event)
    end
    return nothing
end

_mixed_pencil_normal_wall_impulse(::Nothing) = zero(Rational{BigInt})
_mixed_pencil_normal_wall_impulse(ledger) =
    sum(row -> row.normal_impulse, ledger; init = zero(Rational{BigInt}))
_mixed_pencil_normal_wall_impulse(::Nothing, species) = zero(Rational{BigInt})
_mixed_pencil_normal_wall_impulse(ledger, species) =
    ledger[2*species-1].normal_impulse + ledger[2*species].normal_impulse

function _mixed_pencil_ion_momentum(momentum, kick, wall)
    total = map(+, momentum, kick)
    return Base.setindex(total, total[1] - _mixed_pencil_normal_wall_impulse(wall), 1)
end

_mixed_pencil_validate_ion_wall(::Nothing, ::Nothing, exits, extent, supply_count) = nothing
function _mixed_pencil_validate_ion_wall(
    walls::NTuple{2,Symbol}, ledger, exits, extent, supply_count,
)
    ledger isa Vector{_MixedPencilIonWall} && length(ledger) == length(exits) ||
        throw(ArgumentError("mixed Hall needs one exact wall receipt per species and x face"))
    Q = HybridPlasmaPIC._exact_rational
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
        HybridPlasmaPIC._open_hall_finite_scalars((impulse, rounding, magnitude))
        row.contacts >= 0 && (side == 1 ? impulse <= 0 : impulse >= 0) &&
            abs(rounding) <= magnitude <= row.contacts * max_rounding ||
            throw(ArgumentError("mixed Hall wall contact receipt has invalid impulse or rounding"))
        if walls[side] === :absorbing || iszero(row.contacts)
            all(iszero, values(row)) ||
                throw(ArgumentError("mixed Hall wall work requires a specular contact"))
        end
        if walls[side] === :specular
            iszero(exits[i].count) ||
                throw(ArgumentError("mixed Hall specular wall cannot carry an ion exit"))
        end
        iszero(supply_count) && !iszero(row.contacts) &&
            throw(ArgumentError("mixed Hall wall contacts require at least one supplied ion"))
        contact_balance += side == 1 ? -row.contacts : row.contacts
    end
    # Alternating contacts differ by at most one per trajectory. For one
    # reflecting face this is also the bound on the total contact count.
    abs(contact_balance) <= supply_count ||
        throw(ArgumentError("mixed Hall wall contact imbalance exceeds the supplied ions"))
    return nothing
end
