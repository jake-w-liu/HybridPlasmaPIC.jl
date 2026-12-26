struct _AYHYMAdiabaticConduction
    coefficient::_CompositeQ
    links::Vector{_AYHYMHeatLink}
    incident::Vector{_CompositeQ}

    function _AYHYMAdiabaticConduction(
        coefficient::_CompositeQ,
        links::Vector{_AYHYMHeatLink},
        incident::Vector{_CompositeQ},
    )
        return new(coefficient, links, incident)
    end
end

const _AYHYMAdiabaticConductionReceipt = @NamedTuple{
    nodal_heat::Vector{_CompositeQ},
    entropy_after::Vector{_CompositeQ},
    energy_before::_CompositeQ,
    energy_after::_CompositeQ,
    entropy_production::_CompositeQ,
    storage_rounding::_CompositeQ,
}

function _ayhym_adiabatic_conduction(coupling, dt, diffusivity, cap, substeps)
    cap === nothing && substeps === nothing ||
        throw(ArgumentError("adaptive Yee adiabatic conduction uses an uncapped single pass"))
    diffusivity === nothing && return nothing
    diffusivity isa _AycScalar ||
        throw(ArgumentError("adaptive Yee adiabatic conduction requires a scalar conductivity"))
    coefficient = _ayhym_diffusion_coefficient(diffusivity)
    iszero(coefficient) && return nothing
    return _ayhym_build_adiabatic_conduction(coupling, dt, coefficient)
end

_ayhym_rebuild_adiabatic_conduction(coupling, dt, ::Nothing) = nothing
function _ayhym_rebuild_adiabatic_conduction(coupling, dt, work::_AYHYMAdiabaticConduction)
    return _ayhym_build_adiabatic_conduction(coupling, dt, work.coefficient)
end

function _ayhym_build_adiabatic_conduction(coupling, dt, coefficient)
    mesh = coupling.mesh
    z = zero(_CompositeQ)
    nodal_volumes = [Dict{Int,_CompositeQ}() for _ in mesh.volumes]
    _ayhy_each_nodal_volume(coupling) do leaf, node, volume
        iszero(volume) && return nothing
        row = nodal_volumes[leaf]
        row[node] = get(row, node, z) + volume
        return nothing
    end
    # Each vertex appears in many tetrahedra. Sum its exact volume first
    # so each leaf divides only once per vertex.
    weights = map(nodal_volumes, mesh.volumes) do shares, volume
        row = [node => share / volume for (node, share) in shares]
        sum(last, row; init = z) == 1 ||
            throw(ArgumentError("adaptive Yee nodal heat weights do not cover their leaf"))
        return row
    end
    conductance = Dict{Tuple{Int,Int},_CompositeQ}()
    scale = 2 * _exact_rational(dt) * coefficient
    _ayhym_each_heat_face(mesh) do face, wl, wr
        exchange = scale * face.area / (wl + wr)
        for (i, a) in weights[face.left]
            share = exchange * a
            for (j, b) in weights[face.right]
                i == j && continue
                key = minmax(i, j)
                conductance[key] = get(conductance, key, z) + share * b
            end
        end
    end
    incident = fill(z, length(coupling.topology.vertices))
    links = _AYHYMHeatLink[]
    sizehint!(links, length(conductance))
    for (left, right) in sort!(collect(keys(conductance)))
        exchange = conductance[(left, right)]
        incident[left] += exchange
        incident[right] += exchange
        push!(links, (; left, right, exchange))
    end
    return _AYHYMAdiabaticConduction(coefficient, links, incident)
end

_ayhym_conduct_adiabatic(solved, heater, ::Nothing, active) = nothing
function _ayhym_conduct_adiabatic(solved, heater, work::_AYHYMAdiabaticConduction, active)
    adiabatic = solved.electron_adiabatic
    tracer = heater === nothing ? adiabatic.entropy_after : heater.entropy_after
    opening = heater === nothing ? adiabatic.energy_after : heater.energy_after
    z = zero(_CompositeQ)
    transfer = fill(z, length(tracer))
    if !active
        return _AYHYMAdiabaticConductionReceipt((transfer, copy(tracer), opening, opening, z, z))
    end
    number, volume = adiabatic.number_after, adiabatic.nodal_volume
    all(i -> work.incident[i] < number[i], eachindex(number)) ||
        throw(ArgumentError("adaptive Yee adiabatic conduction exceeds its nodal capacity bound"))
    internal = map((s, v) -> s^2 / (2 * v), tracer, volume)
    sum(internal) == opening || throw(
        ArgumentError("adaptive Yee conduction opening energy differs from its stored tracer"),
    )
    temperature = map(/, internal, number)
    all(>(z), temperature) || throw(
        ArgumentError("adaptive Yee adiabatic conduction requires positive nodal temperature"),
    )
    entropy = z
    for link in work.links
        (; left, right, exchange) = link
        a, b = temperature[left], temperature[right]
        a == b && continue
        difference = a - b
        heat = exchange * difference
        transfer[left] -= heat
        transfer[right] += heat
        # Unrounded quotients would make the sum grow with the number of links.
        entropy += _round_significant(heat * difference / (a * b), 128)
    end
    iszero(sum(transfer; init = z)) && entropy >= z ||
        throw(ArgumentError("adaptive Yee adiabatic conduction violates heat or entropy balance"))
    T = typeof(solved.receipt.dt)
    after = copy(tracer)
    rounding = z
    for i in eachindex(after)
        change = transfer[i]
        iszero(change) && continue
        ideal = internal[i] + change
        ideal > z ||
            throw(ArgumentError("adaptive Yee adiabatic conduction left a nonpositive energy"))
        stored = _rational_sqrt(2 * volume[i] * ideal, 2 * precision(T))
        isfinite(_from_exact(T, stored)) || throw(
            ArgumentError("adaptive Yee conductive electron tracer exceeds finite grid range"),
        )
        # An unresolved transfer retains the exact opening tracer. Otherwise
        # storage cannot reverse the sign of the energy transfer.
        after[i] = change > z ? max(tracer[i], stored) : min(tracer[i], stored)
        rounding += after[i]^2 / (2 * volume[i]) - ideal
    end
    return _AYHYMAdiabaticConductionReceipt((
        transfer,
        after,
        opening,
        opening + rounding,
        entropy,
        rounding,
    ))
end
