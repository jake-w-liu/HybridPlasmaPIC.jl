const _AdaptiveYeePressureExchange = @NamedTuple{
    electric::Vector{_CompositeQ},
    energy_before::_CompositeQ,
    energy_after::_CompositeQ,
    energy_change::_CompositeQ,
    ion_work::_CompositeQ,
}

const _AdaptiveYeePressureReceipt = @NamedTuple{
    electric::Vector{_CompositeQ},
    energy_before::_CompositeQ,
    energy_after::_CompositeQ,
    energy_change::_CompositeQ,
    ion_work::_CompositeQ,
    coupled_energy_change::_CompositeQ,
}

struct _AdaptiveYeeBarotropicPressure{T<:Union{Float32,Float64}}
    coefficient::_CompositeQ
    topology::AdaptiveYeeTopology{T}
    background::Vector{_CompositeQ}
    volumes::Vector{_CompositeQ}
    background_charge::Vector{_CompositeQ}
end

_ayhy_pressure_setting(::Nothing) = nothing
_ayhy_pressure_setting(form::_AdaptiveYeeBarotropicPressure) = form.coefficient

function _ayhy_pressure_coefficient(value)
    value === nothing && return nothing
    value isa _AycScalar && isfinite(value) && value >= 0 || throw(
        ArgumentError("adaptive Yee barotropic pressure needs a finite nonnegative coefficient"),
    )
    return iszero(value) ? nothing : _exact_rational(value)
end

_ayhy_pressure_form(coupling, background, ::Nothing) = nothing
function _ayhy_pressure_form(coupling, background, form::_AdaptiveYeeBarotropicPressure)
    background isa _AdaptiveYeePathBackground &&
        form.topology === coupling.topology &&
        form.background == background.values || throw(
        ArgumentError("adaptive Yee pressure form differs from the current geometry or background"),
    )
    return form
end

function _ayhy_pressure_form(coupling, background, coefficient::_CompositeQ)
    background isa _AdaptiveYeePathBackground ||
        throw(ArgumentError("adaptive Yee barotropic pressure requires path ion density"))
    volumes, charge = _ayhy_electron_nodal_geometry(coupling, background)
    return _AdaptiveYeeBarotropicPressure(
        coefficient,
        coupling.topology,
        copy(background.values),
        volumes,
        charge,
    )
end

function _ayhy_electron_nodal_geometry(coupling, background::_AdaptiveYeePathBackground)
    topology = coupling.topology
    z = zero(_CompositeQ)
    volumes = fill(z, length(topology.vertices))
    charge = similar(volumes)
    fill!(charge, z)
    for (leaf, tets) in enumerate(coupling.tetrahedra)
        density = background.values[leaf]
        for tet in tets
            local_volume = tet.volume / 4
            for row in tet.nodal, (node, basis) in row
                basis >= 0 || throw(
                    ArgumentError("adaptive Yee pressure requires nonnegative nodal basis lifts"),
                )
                weight = local_volume * basis
                volumes[node] += weight
                charge[node] += weight * density
            end
        end
    end
    all(>(z), volumes) &&
        all(>(z), charge) &&
        sum(volumes) == sum(topology.cell_volumes) &&
        sum(charge) == _ayh_dot(background.values, topology.cell_volumes) ||
        throw(ArgumentError("adaptive Yee pressure nodal volumes or background do not close"))
    return volumes, charge
end

_ayhy_pressure_exchange(::Nothing, topology, current) = nothing
function _ayhy_pressure_exchange(pressure::_AdaptiveYeeBarotropicPressure, topology, current)
    k = pressure.coefficient
    midpoint_enthalpy = similar(pressure.volumes)
    squared_before = squared_after = zero(_CompositeQ)
    for i in eachindex(midpoint_enthalpy)
        v, fixed = pressure.volumes[i], pressure.background_charge[i]
        n0 = (current.charge_before[i] + fixed) / v
        n1 = (current.charge_after[i] + fixed) / v
        n0 > 0 && n1 > 0 || throw(
            ArgumentError(
                "adaptive Yee barotropic pressure requires positive nodal endpoint densities",
            ),
        )
        midpoint_enthalpy[i] = k * (n0 + n1) / 2
        squared_before += v * n0^2
        squared_after += v * n1^2
    end
    electric = adaptive_yee_gradient(topology, midpoint_enthalpy)
    map!(-, electric, electric)
    energy_before, energy_after = k * squared_before / 2, k * squared_after / 2
    energy_change = energy_after - energy_before
    ion_work = _ayh_dot(current.impulse, electric)
    # Continuity gives Q_after - Q_before = G' * impulse, with no dt
    # factor. The quadratic endpoint energy difference uses exactly the
    # same midpoint nodal enthalpy in the pressure target.
    ion_work == -energy_change && all(iszero, adaptive_yee_curl(topology, electric)) ||
        throw(ArgumentError("adaptive Yee pressure broke its exact work or curl identity"))
    return _AdaptiveYeePressureExchange((
        electric,
        energy_before,
        energy_after,
        energy_change,
        ion_work,
    ))
end
