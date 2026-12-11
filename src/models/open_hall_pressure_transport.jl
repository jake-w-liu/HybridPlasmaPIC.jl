function _open_hall_pressure_transport_geometry(op::MixedShockOperators{D}, velocity) where {D}
    Q = _exact_rational
    z = zero(_OpenHallQ)
    dx = map(Q, op.dx)
    normal_area = prod(Base.tail(dx))
    xvolume = map(weight -> normal_area * Q(weight), op.sbp.H)
    indices = CartesianIndices(op.n)
    volume = map(I -> xvolume[I[1]], indices)
    sites = LinearIndices(op.n)
    net_flow = fill(z, op.n)
    outgoing = fill(z, op.n)
    interior = Tuple{Int,Int,_OpenHallQ}[]
    boundary = Tuple{Int,Int,_OpenHallQ}[]

    for d = 1:D, I in indices
        i = I[d]
        if d == 1 ? i == op.n[d] : op.n[d] == 1
            continue
        end
        j = i == op.n[d] ? 1 : i + 1
        J = CartesianIndex(Base.setindex(Tuple(I), j, d))
        area = d == 1 ? normal_area : volume[I] / dx[d]
        flow = area * (Q(velocity[d][I]) + Q(velocity[d][J])) / 2
        iszero(flow) && continue
        push!(interior, (sites[I], sites[J], flow))
        net_flow[I] += flow
        net_flow[J] -= flow
        if flow > 0
            outgoing[I] += flow
        else
            outgoing[J] -= flow
        end
    end
    for I in indices
        side = I[1] == 1 ? 1 : I[1] == op.n[1] ? 2 : 0
        iszero(side) && continue
        normal = side == 1 ? -1 : 1
        flow = normal * normal_area * Q(velocity[1][I])
        iszero(flow) && continue
        push!(boundary, (sites[I], side, flow))
        net_flow[I] += flow
        outgoing[I] += max(flow, z)
    end
    return (; volume, net_flow, outgoing, interior, boundary)
end

function _open_hall_pressure_transport_euler(energy, geometry, gamma_minus_one, inflow, h)
    z = zero(_OpenHallQ)
    density = map(/, energy, geometry.volume)
    # Compression uses the same oriented volume flows as transport.
    candidate = map(
        (u, e, net) -> u - h * gamma_minus_one * e * net,
        energy,
        density,
        geometry.net_flow,
    )
    gradient_work = z
    for (i, j, flow) in geometry.interior
        amount = h * flow
        transfer = amount * (flow > 0 ? density[i] : density[j])
        candidate[i] -= transfer
        candidate[j] += transfer
        gradient_work += amount * gamma_minus_one * (density[j] - density[i])
    end
    inlet_work = outward_enthalpy = (z, z)
    for (i, side, flow) in geometry.boundary
        amount = h * flow
        donor = flow > 0 ? density[i] : inflow[side]
        transfer = amount * donor
        candidate[i] -= transfer
        pressure_correction = amount * gamma_minus_one * (donor - density[i])
        inlet_work = Base.setindex(inlet_work, inlet_work[side] + pressure_correction, side)
        enthalpy = (1 + gamma_minus_one) * transfer
        outward_enthalpy = Base.setindex(
            outward_enthalpy,
            outward_enthalpy[side] + enthalpy,
            side,
        )
    end
    all(>=(z), candidate) ||
        throw(ArgumentError("open Hall donor pressure stage left the nonnegative energy domain"))
    sum(candidate) - sum(energy) == gradient_work + sum(inlet_work) - sum(outward_enthalpy) ||
        throw(ArgumentError("open Hall donor pressure stage does not close exact enthalpy work"))
    return (; energy = candidate, gradient_work, inlet_work, outward_enthalpy)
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
    electron_velocity isa NTuple{3,Array{T,D}} ||
        throw(ArgumentError("open Hall donor transport requires three grid-precision velocity arrays"))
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
        isfinite(value) && value >= 0 ||
            throw(ArgumentError("open Hall donor inlet pressures must be finite and nonnegative"))
        stored = _require_finite_nonnegative_real("electron inlet pressure", value, T)
        iszero(stored) && !iszero(value) &&
            throw(ArgumentError("open Hall donor inlet pressure disappears at grid precision"))
        Q(stored) / gamma_minus_one
    end
    h = _validated_nonnegative_dt(T, dt; name = "open Hall donor pressure transport")
    iszero(h) && !iszero(dt) &&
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
    op::MixedShockOperators{D,T}, pressure, h, gamma, inflow, geometry,
) where {D,T}
    Q = _exact_rational
    z = zero(_OpenHallQ)
    gamma_minus_one = Q(gamma) - 1
    half = Q(h) / 2
    admitted = all(eachindex(geometry.volume)) do i
        expansion = max(geometry.net_flow[i], z)
        drain = geometry.outgoing[i] + gamma_minus_one * expansion
        half * drain <= geometry.volume[i]
    end
    admitted || throw(_OpenHallRetry(:donor_transport_bound, h))

    opening = map((p, v) -> Q(p) * v / gamma_minus_one, pressure, geometry.volume)
    stage(energy) =
        _open_hall_pressure_transport_euler(energy, geometry, gamma_minus_one, inflow, half)
    a = stage(opening)
    b = stage(a.energy)
    c = stage(b.energy)
    intermediate = map((x, y) -> (2 * x + y) / 3, opening, c.energy)
    d = stage(intermediate)
    # The convex combination attenuates the first three Euler receipts
    # by one third. The last Euler leg contributes its entire receipt.
    gradient = (a.gradient_work + b.gradient_work + c.gradient_work) / 3 + d.gradient_work
    inlet_work = map(
        (x, y, w, t) -> (x + y + w) / 3 + t,
        a.inlet_work, b.inlet_work, c.inlet_work, d.inlet_work,
    )
    enthalpy = map(
        (x, y, w, t) -> (x + y + w) / 3 + t,
        a.outward_enthalpy, b.outward_enthalpy, c.outward_enthalpy, d.outward_enthalpy,
    )
    work = gradient + sum(inlet_work)
    initial = sum(opening)
    ideal_change = sum(d.energy) - initial
    ideal_change == work - sum(enthalpy) ||
        throw(ArgumentError("open Hall donor pressure SSP work does not close"))
    result = map(d.energy, opening, pressure, geometry.volume) do updated, old, p, v
        updated == old ? p : _from_exact(T, gamma_minus_one * updated / v)
    end
    all(isfinite, result) || throw(_OpenHallRetry(:donor_pressure_range, h))
    final = _open_hall_electron_internal(op, gamma, result)
    ledger = _OpenHallThermalLedger(final - initial, work, enthalpy, z, final - initial - ideal_change)
    _open_hall_thermal_ledger_valid(ledger)
    return (
        pressure = result,
        dt = h,
        energy_before = initial,
        energy_after = final,
        ledger = ledger,
        gradient_work = gradient,
        inlet_pressure_work = inlet_work,
    )
end
