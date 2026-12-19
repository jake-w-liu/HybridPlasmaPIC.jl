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

const _AdaptiveYeeAdiabaticReceipt = @NamedTuple{
    electric::Vector{_CompositeQ},
    magnetic_rate::Vector{_CompositeQ},
    nodal_volume::Vector{_CompositeQ},
    number_before::Vector{_CompositeQ},
    number_after::Vector{_CompositeQ},
    entropy_before::Vector{_CompositeQ},
    entropy_after::Vector{_CompositeQ},
    entropy_impulse::Vector{_CompositeQ},
    electron_number_impulse::Vector{_CompositeQ},
    energy_before::_CompositeQ,
    energy_after::_CompositeQ,
    energy_change::_CompositeQ,
    ion_work::_CompositeQ,
    magnetic_work::_CompositeQ,
    coupled_energy_change::_CompositeQ,
}

struct _AdaptiveYeeBarotropicPressure{T<:Union{Float32,Float64}}
    coefficient::_CompositeQ
    topology::AdaptiveYeeTopology{T}
    background::Vector{_CompositeQ}
    volumes::Vector{_CompositeQ}
    background_charge::Vector{_CompositeQ}
end

struct _AdaptiveYeeEntropyPressure
    volumes::Vector{_CompositeQ}
    background_charge::Vector{_CompositeQ}
    entropy::Vector{_CompositeQ}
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

function _ayhy_pressure_form(coupling, background, entropy::AbstractVector)
    background isa _AdaptiveYeePathBackground ||
        throw(ArgumentError("adaptive Yee adiabatic pressure requires path ion density"))
    topology = coupling.topology
    opening = collect(_ayt_values(entropy, length(topology.vertices)))
    all(>(0), opening) || throw(
        ArgumentError("adaptive Yee adiabatic pressure requires positive nodal entropy tracer"),
    )
    volumes, charge = _ayhy_electron_nodal_geometry(coupling, background)
    return _AdaptiveYeeEntropyPressure(volumes, charge, opening)
end

function _ayhy_each_nodal_volume(visit, coupling)
    for (leaf, tets) in enumerate(coupling.tetrahedra)
        for tet in tets
            local_volume = tet.volume / 4
            for row in tet.nodal, (node, basis) in row
                basis >= 0 || throw(
                    ArgumentError("adaptive Yee pressure requires nonnegative nodal basis lifts"),
                )
                visit(leaf, node, local_volume * basis)
            end
        end
    end
    return nothing
end

function _ayhy_electron_nodal_geometry(coupling, background::_AdaptiveYeePathBackground)
    topology = coupling.topology
    z = zero(_CompositeQ)
    volumes = fill(z, length(topology.vertices))
    charge = fill(z, length(topology.vertices))
    _ayhy_each_nodal_volume(coupling) do leaf, node, weight
        volumes[node] += weight
        charge[node] += weight * background.values[leaf]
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

function _ayhy_electron_numbers(current, fixed)
    axes(current.charge_before) == axes(current.charge_after) == axes(fixed) ||
        throw(DimensionMismatch("adaptive Yee nodal charge and background grids differ"))
    before = map(+, current.charge_before, fixed)
    after = map(+, current.charge_after, fixed)
    all(>(0), before) && all(>(0), after) ||
        throw(ArgumentError("adaptive Yee electron flow needs positive nodal endpoint number"))
    return before, after
end

function _ayhy_electron_impulse(topology, current, before, after, ampere_impulse)
    impulse = current.impulse - ampere_impulse
    # The midpoint Ampère load is C' M_B B, so G' annihilates it. Keep
    # this check on the actual compatible complex and accepted ion path.
    _ams_continuity(topology, before, after, impulse)
    return impulse
end

_ayhy_pressure_exchange(pressure, topology, current, current_load, h) =
    _ayhy_pressure_exchange(pressure, topology, current)

_ayhy_pressure_magnetic_work(::Nothing) = zero(_CompositeQ)
_ayhy_pressure_magnetic_work(::Union{_AdaptiveYeePressureExchange,_AdaptiveYeePressureReceipt}) =
    zero(_CompositeQ)
_ayhy_pressure_magnetic_work(exchange) = exchange.magnetic_work

function _ayhy_pressure_exchange(
    pressure::_AdaptiveYeeEntropyPressure,
    topology::AdaptiveYeeTopology{T},
    current,
    current_load,
    h,
) where {T}
    z = zero(_CompositeQ)
    number_before, number_after = _ayhy_electron_numbers(current, pressure.background_charge)
    ampere_impulse = current_load === nothing ? fill(z, length(topology.edges)) : h * current_load
    electron_number_impulse =
        _ayhy_electron_impulse(topology, current, number_before, number_after, ampere_impulse)
    entropy_before = pressure.entropy
    specific = map(/, entropy_before, number_before)
    entropy_after = copy(entropy_before)
    outgoing = fill(z, length(entropy_before))
    entropy_impulse = similar(electron_number_impulse)
    edge_specific = similar(electron_number_impulse)
    # An exact quotient S/N would lengthen the stored tracer at every step. One
    # rounded transfer per edge bounds it, and the edge value follows from that
    # transfer, so the tracer and work balances stay exact. A uniform specific
    # tracer needs no rounding, since S then remains the same multiple of N.
    uniform = allequal(specific)
    for (i, edge) in enumerate(topology.edges)
        left, right = edge.vertices
        value = (specific[left] + specific[right]) / 2
        number = electron_number_impulse[i]
        transfer = value * number
        if !uniform && !iszero(number)
            transfer = _round_significant(transfer, 2 * precision(T))
            value = transfer / number
        end
        edge_specific[i] = value
        entropy_impulse[i] = transfer
        left == right && continue
        entropy_after[left] -= transfer
        entropy_after[right] += transfer
        if transfer > 0
            outgoing[left] += transfer
        else
            outgoing[right] -= transfer
        end
    end
    all(i -> outgoing[i] < entropy_before[i] && entropy_after[i] > 0, eachindex(outgoing)) || throw(
        ArgumentError(
            "adaptive Yee adiabatic pressure exceeds its positive tracer transport bound",
        ),
    )
    _ams_continuity(topology, entropy_before, entropy_after, entropy_impulse)

    volumes = pressure.volumes
    midpoint = map((a, b, volume) -> (a + b) / (2 * volume), entropy_before, entropy_after, volumes)
    gradient = adaptive_yee_gradient(topology, midpoint)
    electric = map((a, g) -> -a * g, edge_specific, gradient)
    energy_before = sum(i -> entropy_before[i]^2 / (2 * volumes[i]), eachindex(volumes))
    energy_after = sum(i -> entropy_after[i]^2 / (2 * volumes[i]), eachindex(volumes))
    energy_change = energy_after - energy_before
    ion_work = _ayh_dot(current.impulse, electric)
    magnetic_work = -_ayh_dot(ampere_impulse, electric)
    ion_work + magnetic_work == _ayh_dot(electron_number_impulse, electric) == -energy_change ||
        throw(ArgumentError("adaptive Yee adiabatic pressure violated its exact work identity"))
    return (;
        electric,
        magnetic_rate = map(-, adaptive_yee_curl(topology, electric)),
        nodal_volume = volumes,
        number_before,
        number_after,
        entropy_before,
        entropy_after,
        entropy_impulse,
        electron_number_impulse,
        energy_before,
        energy_after,
        energy_change,
        ion_work,
        magnetic_work,
    )
end
