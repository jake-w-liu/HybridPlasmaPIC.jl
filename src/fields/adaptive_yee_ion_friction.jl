# Friction between the electrons and several ion species in the leaves of an adaptive Yee mesh.
#
# The law is that of src/electrons/species_friction.jl. In a leaf with the volume V, the species s
# with the charge number z_s has the charge density ρ_s and the mean flux Φ_s of its charge during
# the step. Both follow from the time that the paths spend in the leaf, so Φ_s/ρ_s is a mean of
# velocities of its ions. The stationary background is a species at rest. With
#
#     n = Σ ρ_s,  P = Σ z_s ρ_s,  Γ = Σ Φ_s,  G = (n/P) Σ z_s Φ_s - Γ,  slip_s = n Φ_s/ρ_s - Γ,
#
# and the mean current J of the magnetic field in the leaf, the friction adds ηG to the field ηJ in
# Ohm's law. The ions feel neither ηJ nor the edge field of ηG. In exchange, each unit of charge of
# the species s feels in this leaf
#
#     f_s = η (G - (z_s n/P - 1) J - (z_s n/P) slip_s),     Σ ρ_s f_s = 0,
#
# so the friction conserves the momentum in each leaf. The electrons gain the heat
#
#     η ∫|J|² + η V (2 J·G + S) ≥ 0,     S = Σ (z_s/P) ρ_s |slip_s|²,
#
# which is the loss of the magnetic field and of the ions. Ions with one charge number that move
# together have G = slip_s = f_s = 0.
struct _AdaptiveYeeIonSpecies
    members::Vector{Int}                   # the species of each ion
    charge_numbers::Vector{_CompositeQ}
    background::_CompositeQ                # the charge number of the stationary ions
end

function _ayhy_ion_species(members, charge_numbers, background)
    members === nothing && charge_numbers === nothing && background === nothing && return nothing
    members isa AbstractVector{<:Integer} && charge_numbers isa AbstractVector ||
        throw(ArgumentError("adaptive Yee ion species require both ion_species and charge_numbers"))
    Base.require_one_based_indexing(members)
    numbers = collect(_ayt_values(charge_numbers, length(charge_numbers)))
    stationary = only(_ayt_values([something(background, 1)], 1))
    _ayhy_validate_species(members, numbers, stationary)
    return _AdaptiveYeeIonSpecies(Vector{Int}(members), numbers, stationary)
end

function _ayhy_validate_species(members, numbers, stationary)
    isfinite(stationary) && stationary > 0 && all(z -> isfinite(z) && z > 0, numbers) ||
        throw(ArgumentError("adaptive Yee charge numbers must be positive"))
    all(in(eachindex(numbers)), members) ||
        throw(ArgumentError("adaptive Yee ion_species must be indices of charge_numbers"))
    return nothing
end

_ayhy_species_record(species::_AdaptiveYeeIonSpecies) =
    (; species.members, species.charge_numbers, species.background)

_ayhy_require_species(::Nothing, ions) = nothing
function _ayhy_require_species(species::_AdaptiveYeeIonSpecies, ions)
    length(species.members) == length(ions) ||
        throw(DimensionMismatch("adaptive Yee ion_species requires one index for each ion"))
    # A caller may have changed either vector since constructing its density policy.
    _ayhy_validate_species(species.members, species.charge_numbers, species.background)
    all(ion -> ion.charge >= 0, ions) ||
        throw(ArgumentError("adaptive Yee ion species require nonnegative charges"))
    return nothing
end

# The friction of the present iteration in mesh precision: ηG and f_s in each leaf.
struct _AYHYIonFriction{T}
    species::_AdaptiveYeeIonSpecies
    background::Vector{_CompositeQ}
    resistance::Union{_CompositeQ,Vector{_CompositeQ}}
    shapes::Vector{NTuple{3,Vector{_CompositeQ}}} # integrals of the edge shapes over each leaf
    lengths::Vector{_CompositeQ}                  # the longest edge of each leaf
    field::Vector{NTuple{3,T}}
    force::Vector{Vector{NTuple{3,T}}}            # for each species
end

function _ayhy_ion_friction(operator::AdaptiveYeeHallInduction{T}, species, background) where {T}
    resistance = operator._resistivity
    (species === nothing || resistance === nothing) && return nothing
    form = operator._hodge.electric
    axes3 = ntuple(d -> ntuple(i -> _CompositeQ(i == d), Val(3)), Val(3))
    # A uniform field is the reconstruction of its circulations, so the mass matrix integrates it.
    shapes = map(form.blocks) do block
        map(axes3) do axis
            uniform = _ayhi_circulation(form.geometry, block.entities, axis)
            [
                _ayt_sum(j -> block.matrix[i, j] * uniform[j], eachindex(uniform)) for
                i in eachindex(block.entities)
            ]
        end
    end
    measures = form.geometry.measures
    lengths = [maximum(edge -> measures[edge], block.entities) for block in form.blocks]
    rest = ntuple(_ -> zero(T), Val(3))
    count = length(form.blocks)
    return _AYHYIonFriction{T}(
        species,
        background,
        resistance,
        shapes,
        lengths,
        fill(rest, count),
        [fill(rest, count) for _ in species.charge_numbers],
    )
end

_ayt_sum(f, indices) = sum(f, indices; init = zero(_CompositeQ))

# The edge field of a step together with a uniform force on a unit of charge in each leaf.
struct _AYHYLeafElectric{E<:AbstractVector{_CompositeQ}} <: AbstractVector{_CompositeQ}
    edges::E
    force::Vector{_AdaptiveYeeVector}
end
Base.size(electric::_AYHYLeafElectric) = size(electric.edges)
Base.@propagate_inbounds Base.getindex(electric::_AYHYLeafElectric, i::Int) = electric.edges[i]
_ayc_leaf_force(electric::_AYHYLeafElectric, cell) = electric.force[cell]

# The field that pushes each species, and the one of an ion.
struct _AYHYSpeciesElectric{E<:AbstractVector{_CompositeQ}}
    members::Vector{Int}
    fields::Vector{_AYHYLeafElectric{E}}
end
_ayhy_ion_fields(::Nothing, edges) = edges
function _ayhy_ion_fields(friction::_AYHYIonFriction, edges)
    fields = map(friction.force) do force
        return _AYHYLeafElectric(edges, map(f -> map(_exact_rational, f), force))
    end
    return _AYHYSpeciesElectric(friction.species.members, fields)
end
_ayhy_ion_field(electric::AbstractVector, i) = electric
_ayhy_ion_field(electric::_AYHYSpeciesElectric, i) = electric.fields[electric.members[i]]

# The charge and the displaced charge of each species in each leaf.
struct _AYHYSpeciesTotals{T}
    friction::_AYHYIonFriction{T}
    live::_AycTotals
    charge::Vector{_AycTotals}
    moved::Vector{NTuple{3,_AycTotals}}
    ion::Base.RefValue{Int}
end
_ayhy_species_totals(::Nothing) = nothing
function _ayhy_species_totals(friction::_AYHYIonFriction)
    kinds, leaves = eachindex(friction.force), length(friction.field)
    return _AYHYSpeciesTotals(
        friction,
        _AycTotals(leaves),
        [_AycTotals(leaves) for _ in kinds],
        [ntuple(_ -> _AycTotals(leaves), Val(3)) for _ in kinds],
        Ref(0),
    )
end
_ayc_next_ion!(totals::_AYHYSpeciesTotals) = (totals.ion[] += 1; nothing)
_ayc_totals(totals::_AYHYSpeciesTotals) = _ayc_totals(totals.live)
function _ayc_add_residence!(totals::_AYHYSpeciesTotals, cell, residence, charge, a, b)
    species = totals.friction.species.members[totals.ion[]]
    _ayc_add_term!(totals.live, cell, residence)
    _ayc_add_term!(totals.charge[species], cell, residence)
    for d = 1:3
        _ayc_add_term!(totals.moved[species][d], cell, charge * (b[d] - a[d]))
    end
    return nothing
end

# The resistive part of Ohm's law with its edge load and its power against the current.
_ayhy_resistive_field(operator, ampere, ::Nothing) =
    _ayhi_ohmic(operator, ampere, operator._resistivity)
function _ayhy_resistive_field(operator, ampere, friction::_AYHYIonFriction)
    common = _ayhi_ohmic(operator, ampere, friction.resistance)
    hodge = operator._hodge
    load = fill(zero(_CompositeQ), length(hodge.free_edges))
    for (block, shapes, field) in zip(hodge.electric.blocks, friction.shapes, friction.field)
        for d = 1:3
            value = _exact_rational(field[d])
            iszero(value) && continue
            for (edge, weight) in zip(block.entities, shapes[d])
                hodge.free_edges[edge] && (load[edge] += value * weight)
            end
        end
    end
    electric = common.electric + _ayh_inverse(hodge, load)
    load += common.load
    return (; electric, load, power = _ayh_dot(ampere.current, load))
end

const _AYHYIonExchangeWork = @NamedTuple{ion_work::_CompositeQ, residual_work::_CompositeQ}

# The friction that belongs to the accepted paths, the heat of each leaf and the works of the
# friction that was applied. `residual_work` is the work by which the applied one differs. It also
# contains the rounding of the heat. The exact heat has other divisors in each step, so the energy
# of the electrons would get longer with every step.
_ayhy_ion_exchange(operator, ::Nothing, ampere, h) = nothing
function _ayhy_ion_exchange(operator, totals::_AYHYSpeciesTotals{T}, ampere, h) where {T}
    friction = totals.friction
    species, resistance = friction.species, friction.resistance
    volumes, blocks = operator.topology.cell_volumes, operator._hodge.electric.blocks
    kinds, z = eachindex(species.charge_numbers), zero(_CompositeQ)
    charges = map(_ayc_totals, totals.charge)
    moved = map(parts -> map(_ayc_totals, parts), totals.moved)
    heat = _ayhi_leaf_joule_work(operator, ampere.current, h)
    field = similar(heat, _AdaptiveYeeVector)
    force = [similar(field) for _ in kinds]
    ion_work = residual_work = largest = z
    for k in eachindex(heat)
        η = resistance isa _CompositeQ ? resistance : resistance[k]
        volume, rest = volumes[k], friction.background[k]
        rho = [charges[s][k] / volume for s in kinds]
        flux = [map(part -> part[k] / (volume * h), moved[s]) for s in kinds]
        n = rest + sum(rho; init = z)
        P = species.background * rest + _ayt_sum(s -> species.charge_numbers[s] * rho[s], kinds)
        share = n / P
        total = ntuple(d -> _ayt_sum(s -> flux[s][d], kinds), Val(3))
        weighted = ntuple(d -> _ayt_sum(s -> species.charge_numbers[s] * flux[s][d], kinds), Val(3))
        G = map((a, b) -> share * a - b, weighted, total)
        J = map(friction.shapes[k]) do shape
            edges = blocks[k].entities
            _ayt_sum(i -> shape[i] * ampere.current[edges[i]], eachindex(edges)) / volume
        end
        spread = species.background * rest * _ayc_dot(total, total)
        field[k] = map(g -> η * g, G)
        excess = map((a, b) -> _exact_rational(a) - b, friction.field[k], field[k])
        work, residual = z, -_ayc_dot(J, excess)
        largest = max(largest, friction.lengths[k] * maximum(abs, excess))
        for s in kinds
            part = species.charge_numbers[s] * share
            slip = if rho[s] > 0
                map((a, b) -> n * a / rho[s] - b, flux[s], total)
            else
                (z, z, z)
            end
            spread += species.charge_numbers[s] * rho[s] * _ayc_dot(slip, slip)
            force[s][k] = map((g, j, u) -> η * (g - (part - 1) * j - part * u), G, J, slip)
            applied = map(_exact_rational, friction.force[s][k])
            excess = map(-, applied, force[s][k])
            largest = max(largest, friction.lengths[k] * maximum(abs, excess))
            work += _ayc_dot(flux[s], applied)
            residual += _ayc_dot(flux[s], excess)
        end
        exact = heat[k] + h * volume * η * (2 * _ayc_dot(J, G) + spread / P)
        exact >= 0 || throw(ArgumentError("adaptive Yee friction heat is negative"))
        heat[k] = _round_significant(exact, 2 * precision(T))
        ion_work += h * volume * work
        residual_work += h * volume * residual + (heat[k] - exact)
    end
    return (; field, force, heat, ion_work, residual_work, largest)
end

_ayhy_stationary_exchange(::Nothing) = nothing
function _ayhy_stationary_exchange(friction::_AYHYIonFriction)
    z = zero(_CompositeQ)
    return (; heat = zero(friction.lengths), ion_work = z, residual_work = z)
end

# The friction of the next iteration, rounded to mesh precision.
_ayhy_next_friction(friction, ::Nothing) = nothing
_ayhy_next_friction(::Nothing, ::NamedTuple) = nothing
function _ayhy_next_friction(friction::_AYHYIonFriction{T}, exchange::NamedTuple) where {T}
    rounded(values) =
        map(values) do vector
            stored = map(x -> _from_exact(T, x), vector)
            all(isfinite, stored) || throw(OverflowError("adaptive Yee friction overflows"))
            stored
        end
    return _AYHYIonFriction{T}(
        friction.species,
        friction.background,
        friction.resistance,
        friction.shapes,
        friction.lengths,
        rounded(exchange.field),
        map(rounded, exchange.force),
    )
end
_ayhy_same_friction(a, b) = a === b
_ayhy_same_friction(a::_AYHYIonFriction, b::_AYHYIonFriction) =
    a.field == b.field && a.force == b.force
