function _open_hall_pressure_graph(op::MixedShockOperators{D}) where {D}
    Q = _exact_rational
    dx = map(Q, op.dx)
    normal_area = prod(Base.tail(dx))
    xvolume = map(weight -> normal_area * Q(weight), op.sbp.H)
    indices = CartesianIndices(op.n)
    volume = map(I -> xvolume[I[1]], indices)
    sites = LinearIndices(op.n)
    faces = Tuple{Int,Int,Int,_OpenHallQ}[]
    boundary_faces = Tuple{Int,Int,_OpenHallQ}[]
    for d = 1:D, I in indices
        i = I[d]
        if d == 1 ? i == op.n[d] : op.n[d] == 1
            continue
        end
        j = i == op.n[d] ? 1 : i + 1
        J = CartesianIndex(Base.setindex(Tuple(I), j, d))
        area = d == 1 ? normal_area : volume[I] / dx[d]
        # Both periodic faces are physical on a two-cell transverse axis.
        push!(faces, (sites[I], sites[J], d, area))
    end
    for I in indices
        side = I[1] == 1 ? 1 : I[1] == op.n[1] ? 2 : 0
        iszero(side) && continue
        push!(boundary_faces, (sites[I], side, (side == 1 ? -1 : 1) * normal_area))
    end
    return (; volume, faces, boundary_faces)
end

function _open_hall_pressure_transport_geometry(graph, velocity_at)
    z = zero(_OpenHallQ)
    net_flow = fill(z, size(graph.volume))
    outgoing = fill(z, size(graph.volume))
    interior = Tuple{Int,Int,_OpenHallQ}[]
    boundary = Tuple{Int,Int,_OpenHallQ}[]
    for (i, j, d, area) in graph.faces
        flow = area * (velocity_at(d, i) + velocity_at(d, j)) / 2
        iszero(flow) && continue
        push!(interior, (i, j, flow))
        net_flow[i] += flow
        net_flow[j] -= flow
        if flow > 0
            outgoing[i] += flow
        else
            outgoing[j] -= flow
        end
    end
    for (i, side, signed_area) in graph.boundary_faces
        flow = signed_area * velocity_at(1, i)
        iszero(flow) && continue
        push!(boundary, (i, side, flow))
        net_flow[i] += flow
        outgoing[i] += max(flow, z)
    end
    return (volume = graph.volume, net_flow, outgoing, interior, boundary)
end

function _open_hall_pressure_transport_geometry(op::MixedShockOperators, velocity)
    graph = _open_hall_pressure_graph(op)
    return _open_hall_pressure_transport_geometry(graph, (d, i) -> _exact_rational(velocity[d][i]))
end

function _open_hall_donor_gradient(graph, pressure::Array{T,D}) where {T,D}
    z = zero(_OpenHallQ)
    gradient = ntuple(_ -> fill(z, size(pressure)), Val(D))
    p = map(_exact_rational, pressure)
    for (i, j, d, area) in graph.faces
        weighted = area * (p[j] - p[i]) / 2
        gradient[d][i] += weighted
        gradient[d][j] += weighted
    end
    for d = 1:D, i in eachindex(pressure)
        gradient[d][i] /= graph.volume[i]
    end
    return gradient
end

_open_hall_planar_diffuse!(candidate, energy, ::Nothing, saturation, ::Type{T}) where {T} = nothing

function _open_hall_planar_diffuse!(
    candidate,
    energy,
    conductance_step,
    saturation,
    ::Type{T},
) where {T}
    transfers = Vector{_OpenHallQ}(undef, length(energy) - 1)
    left = conductance_step[1] * energy[1]
    hot_node = 0
    cap = saturation === nothing ? nothing : zero(_OpenHallQ)
    for i in eachindex(transfers)
        j = i + 1
        right = conductance_step[j] * energy[j]
        heat = left - right
        if !iszero(heat)
            if saturation !== nothing
                # A nonzero classical flux has one strictly warmer node.
                # Evaluate its cap from the opening energy of this Euler leg.
                donor = heat > 0 ? i : j
                if donor != hot_node
                    hot = energy[donor]
                    pressure = hot * saturation.pressure_per_energy[donor]
                    temperature = hot * saturation.temperature_per_energy[donor]
                    cap = _open_hall_heat_cap(T, saturation, pressure, temperature)
                    hot_node = donor
                end
                heat *= cap / (cap + abs(heat))
            end
            candidate[i] -= heat
            candidate[j] += heat
        end
        transfers[i] = heat
        left = right
    end
    return transfers
end

function _open_hall_planar_directional_heat(a, b, c, d)
    a isa Union{Tuple,AbstractVector} && b isa typeof(a) && c isa typeof(a) && d isa typeof(a) ||
        throw(ArgumentError("open Hall directional heat needs four matching stage receipts"))
    length(a) == length(b) == length(c) == length(d) ||
        throw(DimensionMismatch("open Hall heat stage layouts differ"))
    z = zero(_OpenHallQ)
    forward = map(a, b, c, d) do e, f, g, h
        (max(e, z) + max(f, z) + max(g, z)) / 3 + max(h, z)
    end
    backward = map(a, b, c, d) do e, f, g, h
        -(min(e, z) + min(f, z) + min(g, z)) / 3 - min(h, z)
    end
    return forward, backward
end

_open_hall_donor_exchange_bath!(candidate, energy, ::Nothing, ::Nothing, entropy, divisor) =
    (nothing, nothing)

function _open_hall_donor_exchange_bath!(
    candidate,
    energy,
    bath_energy,
    bath_step,
    entropy,
    divisor,
)
    bath_step isa NTuple{2,Any} && bath_energy isa NTuple{2,Any} ||
        throw(ArgumentError("open Hall bath exchange needs paired energies and faces"))
    stage = ntuple(Val(2)) do side
        face = bath_step[side]
        face === nothing && return nothing
        i = face.node
        heat = face.reservoir_loss * bath_energy[side] - face.plasma_loss * energy[i]
        entropy === nothing || _open_hall_bath_entropy!(
            entropy,
            side,
            i,
            bath_energy[side],
            energy[i],
            heat,
            divisor,
        )
        updated = bath_energy[side] - heat
        updated > 0 || throw(_OpenHallRetry(:bath_energy, (side = side, energy = updated)))
        candidate[i] += heat
        (; heat, energy = updated)
    end
    transfers = map(face -> face === nothing ? zero(_OpenHallQ) : face.heat, stage)
    closing = map(face -> face === nothing ? nothing : face.energy, stage)
    return transfers, closing
end

_open_hall_donor_bath_inward(::Nothing) = zero(_OpenHallQ)
_open_hall_donor_bath_inward(heat::Tuple) = sum(heat)
_open_hall_donor_bath_inward(heat::_OpenHallPlanarBathLedger) = -_open_hall_bath_outward(heat)

_open_hall_donor_bath_blend(::Nothing, ::Nothing) = nothing
function _open_hall_donor_bath_blend(opening::Tuple, endpoint::Tuple)
    return map((a, b) -> a === nothing ? nothing : (2 * a + b) / 3, opening, endpoint)
end

function _open_hall_pressure_transport_euler(
    energy,
    geometry,
    gamma_minus_one,
    inflow,
    h,
    conductance_step,
    bath_energy,
    bath_step,
    saturation,
    ::Type{T},
    graph_diffusion,
    entropy,
    divisor,
) where {T}
    z = zero(_OpenHallQ)
    energy_density = map(/, energy, geometry.volume)
    # Compression uses the same oriented volume flows as transport.
    candidate = map(
        (u, e, net) -> u - h * gamma_minus_one * e * net,
        energy,
        energy_density,
        geometry.net_flow,
    )
    gradient_work = z
    for (i, j, flow) in geometry.interior
        amount = h * flow
        transfer = amount * (flow > 0 ? energy_density[i] : energy_density[j])
        candidate[i] -= transfer
        candidate[j] += transfer
        gradient_work += amount * gamma_minus_one * (energy_density[j] - energy_density[i])
    end
    inlet_work = outward_enthalpy = (z, z)
    for (i, side, flow) in geometry.boundary
        amount = h * flow
        donor = flow > 0 ? energy_density[i] : inflow[side]
        transfer = amount * donor
        candidate[i] -= transfer
        pressure_correction = amount * gamma_minus_one * (donor - energy_density[i])
        inlet_work = Base.setindex(inlet_work, inlet_work[side] + pressure_correction, side)
        enthalpy = (1 + gamma_minus_one) * transfer
        outward_enthalpy = Base.setindex(outward_enthalpy, outward_enthalpy[side] + enthalpy, side)
    end
    transfers = if graph_diffusion === nothing
        _open_hall_planar_diffuse!(candidate, energy, conductance_step, saturation, T)
    else
        _open_hall_multidim_diffuse!(candidate, energy, graph_diffusion, h, T)
    end
    if entropy !== nothing && transfers !== nothing
        _open_hall_interior_entropy!(entropy, energy, transfers, graph_diffusion, divisor)
    end
    bath_heat, closing_bath =
        _open_hall_donor_exchange_bath!(candidate, energy, bath_energy, bath_step, entropy, divisor)
    boundary_heat = _open_hall_donor_bath_inward(bath_heat)
    all(>=(z), candidate) ||
        throw(ArgumentError("open Hall donor pressure stage left the nonnegative energy domain"))
    sum(candidate) - sum(energy) ==
    gradient_work + sum(inlet_work) - sum(outward_enthalpy) + boundary_heat ||
        throw(ArgumentError("open Hall donor pressure stage does not close exact enthalpy work"))
    return (
        energy = candidate,
        gradient_work = gradient_work,
        inlet_work = inlet_work,
        outward_enthalpy = outward_enthalpy,
        transfers = transfers,
        bath_heat = bath_heat,
        bath_energy = closing_bath,
    )
end

"""
    open_hall_pressure_transport(op, pressure, electron_velocity, dt;
                                 adiabatic_index, electron_inflow_pressure)

Advance pressure on the mixed SBP dual control volumes with fixed electron
velocity and nonnegative inlet pressures. Pressure and the three velocity
components use the operator's grid precision. The donor and compression
stages admit mixed warm/cold pressure. The method uses SSPRK(4,3) with exact
stage integrals and one final pressure rounding. Return detached pressure,
exact gradient and inlet-pressure work, outward enthalpy, and a signed
endpoint storage defect. This is a standalone pressure map.
"""
function open_hall_pressure_transport(
    op::MixedShockOperators{D,T},
    pressure::AbstractArray,
    electron_velocity,
    dt::Real;
    adiabatic_index::Real,
    electron_inflow_pressure,
) where {D,T}
    _mixed_storage(op)
    _mixed_array(pressure, op, "open Hall donor pressure"; finite = true)
    all(>=(zero(T)), pressure) ||
        throw(ArgumentError("open Hall donor pressure must be nonnegative"))
    electron_velocity isa NTuple{3,Array{T,D}} || throw(
        ArgumentError("open Hall donor transport requires three grid-precision velocity arrays"),
    )
    for component in electron_velocity
        _mixed_array(component, op, "open Hall donor electron velocity"; finite = true)
    end
    adiabatic_index > 1 ||
        throw(ArgumentError("open Hall donor transport requires adiabatic index above one"))
    gamma = _require_finite_real("adiabatic_index", adiabatic_index, T)
    gamma > one(T) ||
        throw(ArgumentError("open Hall donor adiabatic index must survive grid conversion"))
    electron_inflow_pressure isa Tuple{Real,Real} ||
        throw(ArgumentError("open Hall donor transport requires two inlet pressures"))
    Q = _exact_rational
    gamma_minus_one = Q(gamma) - 1
    inflow = map(electron_inflow_pressure) do value
        isfinite(value) && value >= 0 || throw(
            ArgumentError("open Hall donor inlet pressures must be finite and nonnegative"),
        )
        stored = _require_finite_nonnegative_real("electron inlet pressure", value, T)
        iszero(stored) &&
            !iszero(value) &&
            throw(ArgumentError("open Hall donor inlet pressure disappears at grid precision"))
        Q(stored) / gamma_minus_one
    end
    h = _validated_nonnegative_dt(T, dt; name = "open Hall donor pressure transport")
    iszero(h) &&
        !iszero(dt) &&
        throw(ArgumentError("open Hall donor transport duration disappears at grid precision"))
    if iszero(h)
        initial = _open_hall_electron_internal(op, gamma, pressure)
        z = zero(_OpenHallQ)
        return (
            pressure = copy(pressure),
            dt = h,
            energy_before = initial,
            energy_after = initial,
            ledger = _OpenHallThermalLedger(),
            gradient_work = z,
            inlet_pressure_work = (z, z),
        )
    end

    geometry = _open_hall_pressure_transport_geometry(op, electron_velocity)
    try
        return _open_hall_pressure_transport_step(op, pressure, h, gamma, inflow, geometry)
    catch err
        err isa _OpenHallRetry || rethrow()
        throw(ArgumentError("open Hall donor pressure step rejected: $(err.reason)"))
    end
end

function _open_hall_pressure_transport_step(
    op::MixedShockOperators{D,T},
    pressure,
    h,
    gamma,
    inflow,
    geometry,
    diffusion = nothing,
    bath_faces = nothing,
    bath_opening = nothing,
    saturation = nothing,
    entropy = nothing,
) where {D,T}
    Q = _exact_rational
    z = zero(_OpenHallQ)
    gamma_minus_one = Q(gamma) - 1
    half = Q(h) / 2
    bath_step = if bath_faces === nothing
        nothing
    else
        map(bath_faces) do face
            face === nothing && return nothing
            reservoir_loss = half * face.reservoir_loss
            reservoir_loss < 1 || throw(_OpenHallRetry(:donor_bath_bound, h))
            (
                node = face.node,
                plasma_loss = half * face.plasma_loss,
                reservoir_loss = reservoir_loss,
            )
        end
    end
    conductance_step = diffusion === nothing ? nothing : map(rate -> half * rate, diffusion)
    count = length(geometry.volume)
    admitted = all(1:count) do i
        volume = geometry.volume[i]
        expansion = max(geometry.net_flow[i], z)
        drain = half * (geometry.outgoing[i] + gamma_minus_one * expansion)
        if conductance_step !== nothing
            # The cap can only reduce the nonnegative face conductance.
            neighbors = Int(i > 1) + Int(i < count)
            drain += neighbors * conductance_step[i] * volume
        end
        if bath_step !== nothing && (i == 1 || i == count)
            face = bath_step[i == 1 ? 1 : 2]
            face === nothing || (drain += face.plasma_loss * volume)
        end
        drain <= volume
    end
    admitted || throw(_OpenHallRetry(:donor_transport_bound, h))

    opening = map((p, v) -> Q(p) * v / gamma_minus_one, pressure, geometry.volume)
    saturation_step =
        saturation === nothing ? nothing : merge(saturation, (alpha = half * saturation.alpha,))
    stage(energy, bath, divisor) = _open_hall_pressure_transport_euler(
        energy,
        geometry,
        gamma_minus_one,
        inflow,
        half,
        conductance_step,
        bath,
        bath_step,
        saturation_step,
        T,
        nothing,
        entropy,
        divisor,
    )
    a = stage(opening, bath_opening, 3)
    b = stage(a.energy, a.bath_energy, 3)
    c = stage(b.energy, b.bath_energy, 3)
    intermediate = map((x, y) -> (2 * x + y) / 3, opening, c.energy)
    intermediate_bath = _open_hall_donor_bath_blend(bath_opening, c.bath_energy)
    d = stage(intermediate, intermediate_bath, 1)
    # The convex combination attenuates the first three Euler receipts
    # by one third. The last Euler leg contributes its entire receipt.
    gradient = (a.gradient_work + b.gradient_work + c.gradient_work) / 3 + d.gradient_work
    inlet_work = map(
        (x, y, w, t) -> (x + y + w) / 3 + t,
        a.inlet_work,
        b.inlet_work,
        c.inlet_work,
        d.inlet_work,
    )
    enthalpy = map(
        (x, y, w, t) -> (x + y + w) / 3 + t,
        a.outward_enthalpy,
        b.outward_enthalpy,
        c.outward_enthalpy,
        d.outward_enthalpy,
    )
    work = gradient + sum(inlet_work)
    bath_ledger = if bath_opening === nothing
        nothing
    else
        inward, outward = _open_hall_planar_directional_heat(
            a.bath_heat,
            b.bath_heat,
            c.bath_heat,
            d.bath_heat,
        )
        ledger = _OpenHallPlanarBathLedger(inward, outward)
        _open_hall_advance_bath(bath_opening, ledger, 1) == d.bath_energy ||
            throw(ArgumentError("open Hall planar donor bath work does not close"))
        ledger
    end
    initial = sum(opening)
    ideal_change = sum(d.energy) - initial
    ideal_change == work - sum(enthalpy) - _open_hall_bath_outward(bath_ledger) ||
        throw(ArgumentError("open Hall donor pressure SSP work does not close"))
    result = map(d.energy, opening, pressure, geometry.volume) do updated, old, p, v
        updated == old ? p : _from_exact(T, gamma_minus_one * updated / v)
    end
    all(isfinite, result) || throw(_OpenHallRetry(:donor_pressure_range, h))
    final = _open_hall_electron_internal(op, gamma, result)
    ledger =
        _OpenHallThermalLedger(final - initial, work, enthalpy, z, final - initial - ideal_change)
    _open_hall_thermal_ledger_valid(ledger, bath_ledger)
    output = (
        pressure = result,
        dt = h,
        energy_before = initial,
        energy_after = final,
        ledger = ledger,
        gradient_work = gradient,
        inlet_pressure_work = inlet_work,
    )
    if diffusion !== nothing
        forward, backward =
            _open_hall_planar_directional_heat(a.transfers, b.transfers, c.transfers, d.transfers)
        conduction = _OpenHallPlanarHeatLedger(forward, backward)
        output = merge(output, (; conduction))
    end
    bath_ledger === nothing && return output
    return merge(output, (bath = bath_ledger, bath_energy = d.bath_energy))
end

include("open_hall_cold_tensor_diffusion.jl")
include("open_hall_multidim_donor.jl")
