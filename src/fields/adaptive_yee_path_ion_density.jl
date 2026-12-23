function _ayhy_path_background(background, count)
    values = _amv_leaf_values(background, count, "stationary ion charge density")
    !isempty(values) && all(>(zero(_CompositeQ)), values) ||
        throw(ArgumentError("adaptive Yee path density requires a positive background"))
    return values
end

"""
    AdaptiveYeePathIonDensity(background; ion_species=nothing, charge_numbers=nothing,
                              background_charge_number=1)

Use exact ion residence on the accepted trajectories to determine the leaf
charge density in `adaptive_yee_hybrid_step`. Supply a finite, strictly
positive stationary background as an intensive scalar or canonical leaf
vector. Signed live charge is added after dividing by exact leaf volume.
Every total leaf density must stay positive.

Name the species of the ions to give each one its own friction with the
electrons in a resistive operator. `ion_species[i]` is the index of the ion
`i` in `charge_numbers`, which holds the positive charge number of each
species. The background is a further species at rest with its own charge
number. The ions of a species must have nonnegative charges. Without
species, all ions feel the friction of ions that move together.
"""
struct AdaptiveYeePathIonDensity{B<:Union{_CompositeQ,Vector{_CompositeQ}}}
    background::B
    species::Union{Nothing,_AdaptiveYeeIonSpecies}

    function AdaptiveYeePathIonDensity(background, species::Union{Nothing,_AdaptiveYeeIonSpecies})
        count = background isa AbstractVector ? length(background) : 1
        values = _ayhy_path_background(background, count)
        owned = background isa AbstractVector ? values : only(values)
        return new{typeof(owned)}(owned, species)
    end
end
AdaptiveYeePathIonDensity(
    background;
    ion_species = nothing,
    charge_numbers = nothing,
    background_charge_number = nothing,
) = AdaptiveYeePathIonDensity(
    background,
    _ayhy_ion_species(ion_species, charge_numbers, background_charge_number),
)

struct _AdaptiveYeePathBackground
    values::Vector{_CompositeQ}
    species::Union{Nothing,_AdaptiveYeeIonSpecies}
end
_AdaptiveYeePathBackground(values) = _AdaptiveYeePathBackground(values, nothing)

_ayhy_prepare_density(operator, density) = _ayhi_inverse_density(operator, density)

function _ayhy_prepare_density(operator, policy::AdaptiveYeePathIonDensity)
    topology = operator.topology
    length(topology.cell_volumes) == length(topology.addresses) &&
        all(volume -> isfinite(volume) && volume > 0, topology.cell_volumes) ||
        throw(ArgumentError("adaptive Yee path density requires positive finite leaf volumes"))
    return _AdaptiveYeePathBackground(
        _ayhy_path_background(policy.background, length(topology.addresses)),
        policy.species,
    )
end

function _ayhy_deposit_density(coupling, paths, inverse_density::Vector{_CompositeQ}, species)
    current = adaptive_yee_deposit_current(coupling, paths)
    return (; current, inverse_density, density_result = nothing)
end

function _ayhy_deposit_density(coupling, paths, background::_AdaptiveYeePathBackground, species)
    zero_charge = zero(_CompositeQ)
    leaf_totals = species === nothing ? _AycTotals(length(coupling.topology.cell_volumes)) : species
    current = _ayc_deposit_current(coupling, paths, nothing, leaf_totals)
    total = sum(path -> path.charge, paths; init = zero_charge)
    return _ayhy_path_density_result(coupling, background, current, _ayc_totals(leaf_totals), total)
end

function _ayhy_path_density_result(coupling, background, current, live_leaf_charge, total)
    volumes = coupling.topology.cell_volumes
    zero_charge = zero(_CompositeQ)
    sum(live_leaf_charge; init = zero_charge) ==
    sum(current.charge_before; init = zero_charge) ==
    sum(current.charge_after; init = zero_charge) ==
    total || throw(ArgumentError("adaptive Yee path density changed total live ion charge"))

    ion_charge_density = map(background.values, live_leaf_charge, volumes) do fixed, charge, volume
        return fixed + charge / volume
    end
    all(>(zero_charge), ion_charge_density) ||
        throw(ArgumentError("adaptive Yee path density requires positive total leaf density"))
    return (;
        current,
        inverse_density = map(inv, ion_charge_density),
        density_result = (; ion_charge_density, live_leaf_charge),
    )
end
