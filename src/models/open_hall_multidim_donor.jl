function _open_hall_donor_work_zero()
    z = zero(_OpenHallQ)
    return (electron = z, magnetic = z, ion = z, gradient_rounding = z, inlet = (z, z))
end

_open_hall_donor_work_add(::Nothing, ::Nothing) = nothing
function _open_hall_donor_work_add(
    ::Union{Nothing,_OpenHallDonorWork},
    ::Union{Nothing,_OpenHallDonorWork},
)
    throw(ArgumentError("open Hall donor stages must agree on pressure work"))
end
function _open_hall_donor_work_add(a::_OpenHallDonorWork, b::_OpenHallDonorWork)
    return (
        electron = a.electron + b.electron,
        magnetic = a.magnetic + b.magnetic,
        ion = a.ion + b.ion,
        gradient_rounding = a.gradient_rounding + b.gradient_rounding,
        inlet = map(+, a.inlet, b.inlet),
    )
end

function _open_hall_donor_work_integral(a, b, c, d)
    first = _open_hall_donor_work_add(_open_hall_donor_work_add(a, b), c)
    return (
        electron = first.electron / 3 + d.electron,
        magnetic = first.magnetic / 3 + d.magnetic,
        ion = first.ion / 3 + d.ion,
        gradient_rounding = first.gradient_rounding / 3 + d.gradient_rounding,
        inlet = map((x, y) -> x / 3 + y, first.inlet, d.inlet),
    )
end

function _open_hall_donor_work_valid(work)
    work isa _OpenHallDonorWork &&
        isfinite(work.electron) &&
        isfinite(work.magnetic) &&
        isfinite(work.ion) &&
        isfinite(work.gradient_rounding) &&
        all(isfinite, work.inlet) &&
        iszero(work.electron + work.magnetic + work.ion) || throw(
        ArgumentError("open Hall donor electron, magnetic and ion gradient work must balance"),
    )
    return nothing
end

function _open_hall_donor_leg_work(st, ui, gradient, graph, euler, half)
    Q = _exact_rational
    hall = st.work.hall
    magnetic = ion = rounding = zero(_OpenHallQ)
    for d in eachindex(gradient), i in eachindex(graph.volume)
        # All factors here are the actual stored stage moments and current.
        particle = Q(ui[d][i])
        drift = Q(hall.J[d][i]) * Q(hall.ninv[i])
        ideal = gradient[d][i]
        volume_step = graph.volume[i] * half
        magnetic += volume_step * drift * ideal
        ion -= volume_step * particle * ideal
        rounding += volume_step * (particle - drift) * (ideal - Q(hall.gradp[d][i]))
    end
    work = (
        electron = euler.gradient_work,
        magnetic = magnetic,
        ion = ion,
        gradient_rounding = rounding,
        inlet = euler.inlet_work,
    )
    _open_hall_donor_work_valid(work)
    return work
end

_open_hall_validate_conduction_topology(st, work) = nothing

function _open_hall_validate_conduction_topology(st, work::_OpenHallMultidimConduction)
    donor = _open_hall_multidim_donor(st)
    donor !== nothing && work.faces === donor.graph.faces ||
        throw(ArgumentError("open Hall scalar heat requires its donor graph's face table"))
    return nothing
end

function _open_hall_validate_conduction_topology(st, work::_OpenHallMultidimTensorConduction)
    donor = _open_hall_multidim_donor(st)
    donor !== nothing || throw(ArgumentError("open Hall tensor heat requires its donor graph"))
    length(work.faces) == _open_hall_multidim_tensor_link_count(st.op, donor.graph) ||
        throw(DimensionMismatch("open Hall tensor heat link table differs from its graph geometry"))
    return nothing
end

function _open_hall_multidim_diffusion(st, graph, density)
    work = _open_hall_conduction(st)
    work === nothing && return nothing
    if work isa _OpenHallMultidimTensorConduction
        return _open_hall_multidim_tensor_geometry(st, work, graph, density)
    end
    Q = _exact_rational
    coefficient = Q(work.coefficient)
    dx = map(Q, st.op.dx)
    gamma = Q(st.model.closure.γ) - 1
    inverse_capacity = map((v, n) -> gamma / (v * Q(n)), graph.volume, density)
    total_conductance = zeros(_OpenHallQ, size(graph.volume))
    conductance = map(work.faces) do face
        i, j, d, area = face
        value = coefficient * area / dx[d]
        total_conductance[i] += value
        total_conductance[j] += value
        return value
    end
    row_loss = map(*, total_conductance, inverse_capacity, graph.volume)
    cap = _open_hall_donor_saturation(work)
    saturation = if cap === nothing
        nothing
    else
        limit = _open_hall_heat_limit(cap)
        limit === nothing && throw(ArgumentError("open Hall donor heat limit lacks saturation"))
        (; limit..., pressure_per_energy = map(v -> gamma / v, graph.volume))
    end
    return (
        faces = work.faces,
        conductance = conductance,
        inverse_capacity = inverse_capacity,
        row_loss = row_loss,
        saturation = saturation,
        tensor_cap = nothing,
    )
end

struct _OpenHallMultidimBathStep{G}
    geometry::G
    duration::_OpenHallQ
end

function _open_hall_multidim_bath_geometry(st, graph, density)
    bath = _open_hall_electron_bath(st)
    bath === nothing && return nothing
    Q = _exact_rational
    gamma = Q(st.model.closure.γ) - 1
    z = zero(_OpenHallQ)
    row_loss = fill(z, size(graph.volume))
    faces = ntuple(Val(2)) do side
        face = bath.faces[side]
        face === nothing && return nothing
        coefficient, capacity = Q(face.coefficient), Q(face.heat_capacity)
        links = Tuple{Int,_OpenHallQ,_OpenHallQ}[]
        reservoir_loss = z
        for (i, face_side, signed_area) in graph.boundary_faces
            face_side == side || continue
            conductance = coefficient * abs(signed_area)
            weighted_plasma_loss = conductance * gamma / Q(density[i])
            row_loss[i] += weighted_plasma_loss
            link_loss = conductance / capacity
            reservoir_loss += link_loss
            push!(links, (i, weighted_plasma_loss / graph.volume[i], link_loss))
        end
        (; links, reservoir_loss)
    end
    return (; faces, row_loss)
end

function _open_hall_multidim_thermal_geometry(st, graph, density)
    return (
        diffusion = _open_hall_multidim_diffusion(st, graph, density),
        bath = _open_hall_multidim_bath_geometry(st, graph, density),
    )
end

function _open_hall_multidim_bath_step(bath, duration)
    bath === nothing && return nothing
    for side = 1:2
        face = bath.faces[side]
        face === nothing && continue
        drain = duration * face.reservoir_loss
        drain < 1 || throw(_OpenHallRetry(:donor_bath_bound, (side = side, drain = drain)))
    end
    return _OpenHallMultidimBathStep(bath, duration)
end

function _open_hall_donor_exchange_bath!(
    candidate,
    energy,
    bath_energy,
    step::_OpenHallMultidimBathStep,
    entropy,
    divisor,
)
    z = zero(_OpenHallQ)
    exchanges = ntuple(Val(2)) do side
        face = step.geometry.faces[side]
        face === nothing && return (inward = z, outward = z, energy = nothing)
        opening = bath_energy[side]
        inward = outward = z
        for (i, plasma_loss, reservoir_loss) in face.links
            heat = step.duration * (reservoir_loss * opening - plasma_loss * energy[i])
            entropy === nothing ||
                _open_hall_bath_entropy!(entropy, side, i, opening, energy[i], heat, divisor)
            candidate[i] += heat
            inward += max(heat, z)
            outward += max(-heat, z)
        end
        # Keep gross directions before summing. A single face can cool a
        # hot node and supply heat to a cold node in the same leg.
        closing = opening + outward - inward
        closing > 0 || throw(_OpenHallRetry(:bath_energy, (side = side, energy = closing)))
        return (inward = inward, outward = outward, energy = closing)
    end
    receipt = _OpenHallPlanarBathLedger(
        map(face -> face.inward, exchanges),
        map(face -> face.outward, exchanges),
    )
    return receipt, map(face -> face.energy, exchanges)
end

function _open_hall_multidim_bath_integral(opening, a, b, c, d)
    opening === nothing && return nothing
    integrate(w, x, y, z) = (w + x + y) / 3 + z
    receipt = _OpenHallPlanarBathLedger(
        map(integrate, a.bath.inward, b.bath.inward, c.bath.inward, d.bath.inward),
        map(integrate, a.bath.outward, b.bath.outward, c.bath.outward, d.bath.outward),
    )
    _open_hall_advance_bath(opening, receipt, 1) == d.bath_energy ||
        throw(ArgumentError("open Hall mixed donor bath work does not close"))
    return receipt
end

function _open_hall_multidim_diffuse!(candidate, energy, diffusion, duration, ::Type{T}) where {T}
    temperature = map(*, energy, diffusion.inverse_capacity)
    if diffusion.tensor_cap !== nothing
        return _open_hall_multidim_capped_tensor_diffuse!(
            candidate,
            energy,
            temperature,
            diffusion,
            duration,
            T,
        )
    end
    transfers = Vector{_OpenHallQ}(undef, length(diffusion.faces))
    saturation = diffusion.saturation
    flux_caps = saturation === nothing ? nothing : zeros(_OpenHallQ, length(energy))
    for e in eachindex(diffusion.faces)
        face = diffusion.faces[e]
        i, j = face[1], face[2]
        heat = duration * diffusion.conductance[e] * (temperature[i] - temperature[j])
        if !iszero(heat)
            if saturation !== nothing
                hot = heat > 0 ? i : j
                # A nonzero transfer has a hot donor. Reuse its positive
                # flux cap for other faces drawing from it in this leg.
                if iszero(flux_caps[hot])
                    pressure = energy[hot] * saturation.pressure_per_energy[hot]
                    flux_caps[hot] = _open_hall_heat_cap(T, saturation, pressure, temperature[hot])
                end
                cap = duration * face[4] * flux_caps[hot]
                heat *= cap / (cap + abs(heat))
            end
            candidate[i] -= heat
            candidate[j] += heat
        end
        transfers[e] = heat
    end
    return transfers
end

function _open_hall_multidim_pressure_leg(
    st,
    pressure,
    ui,
    gradient,
    graph,
    half,
    gamma,
    inflow,
    diffusion,
    bath_energy,
    bath_step,
    entropy,
    divisor,
)
    Q = _exact_rational
    hall = st.work.hall
    velocity(d, i) = _open_hall_electron_velocity(ui, hall, d, i)
    geometry = _open_hall_pressure_transport_geometry(graph, velocity)
    z = zero(_OpenHallQ)
    for i in eachindex(graph.volume)
        heat_loss = diffusion === nothing ? z : diffusion.row_loss[i]
        bath_loss = bath_step === nothing ? z : bath_step.geometry.row_loss[i]
        drain =
            half *
            (geometry.outgoing[i] + gamma * max(geometry.net_flow[i], z) + heat_loss + bath_loss)
        drain <= graph.volume[i] || throw(_OpenHallRetry(:donor_transport_bound, i))
    end
    energy = map((p, volume) -> Q(p) * volume / gamma, pressure, graph.volume)
    euler = _open_hall_pressure_transport_euler(
        energy,
        geometry,
        gamma,
        inflow,
        half,
        nothing,
        bath_energy,
        bath_step,
        nothing,
        eltype(pressure),
        diffusion,
        entropy,
        divisor,
    )
    work = _open_hall_donor_leg_work(st, ui, gradient, graph, euler, half)
    return (
        energy = euler.energy,
        work = work,
        enthalpy = euler.outward_enthalpy,
        transfers = euler.transfers,
        bath = euler.bath_heat,
        bath_energy = euler.bath_energy,
    )
end

function _open_hall_multidim_pressure_store!(out, euler, input, volume, gamma, blend)
    Q = _exact_rational
    T = eltype(out)
    for i in eachindex(out)
        ideal = gamma * euler.energy[i] / volume[i]
        value = blend ? (2 * Q(input[i]) + ideal) / 3 : ideal
        represented = _from_exact(T, value)
        isfinite(represented) || throw(_OpenHallRetry(:donor_pressure_range, i))
        out[i] = represented
    end
    return nothing
end

function _open_hall_multidim_field_blend!(out, initial, stage, rate, half)
    Q = _exact_rational
    T = eltype(out[1])
    for d = 1:3, i in eachindex(out[d])
        represented =
            _from_exact(T, (2 * Q(initial[d][i]) + Q(stage[d][i]) + half * Q(rate[d][i])) / 3)
        isfinite(represented) || throw(_OpenHallRetry(:affine_range, (component = d, index = i)))
        out[d][i] = represented
    end
    return nothing
end

function _open_hall_multidim_ssp!(
    st,
    out,
    input,
    h,
    n,
    ui,
    pressure_out,
    pressure_in,
    source_start,
    bath_opening,
    donor_geometry,
    entropy = nothing;
    opening = nothing,
)
    w, op, thermal = st.work, st.op, st.thermal
    graph = _open_hall_multidim_donor(st).graph
    Q = _exact_rational
    half = Q(h) / 2
    gamma = Q(st.model.closure.γ) - 1
    inflow = map(p -> Q(p) / gamma, thermal.faces)
    diffusion = donor_geometry.diffusion
    bath_step = _open_hall_multidim_bath_step(donor_geometry.bath, half)
    # All legs use the field, pressure and bath energy of the same SSP stage.
    function leg(k, bath_energy)
        B = k == 1 ? input : w.stage
        pressure = k == 1 ? pressure_in : thermal.stage
        gradient = _open_hall_donor_gradient(graph, pressure)
        # The next step from this state reuses the first rate, and its pressure leg reads the
        # current and gradient of that stage. The free slots keep all three.
        rate = w.rates[min(k, 2)]
        live, kept = (w.hall.J..., w.hall.gradp...), (w.rates[3]..., w.rates[4]...)
        power = if k == 1 && opening !== nothing
            foreach(copyto!, live, kept)
            opening
        else
            _open_hall_rate!(st, rate, B, n, ui, pressure, nothing, nothing, nothing, gradient)
        end
        k == 1 && foreach(copyto!, kept, live)
        stage_diffusion = _open_hall_multidim_stage_diffusion(diffusion, pressure, B)
        euler = _open_hall_multidim_pressure_leg(
            st,
            pressure,
            ui,
            gradient,
            graph,
            half,
            gamma,
            inflow,
            stage_diffusion,
            bath_energy,
            bath_step,
            entropy,
            k == 4 ? 1 : 3,
        )
        if k == 3
            _open_hall_multidim_field_blend!(w.raw, input, B, rate, half)
        else
            _open_hall_affine!(w.raw, B, h, 2, (rate,), (1,))
        end
        raw = _open_hall_magnetic(w.raw, op)
        destination = k == 4 ? out : w.stage
        _open_hall_project_field!(st, destination, w.raw)
        projection = _open_hall_magnetic(destination, op) - raw
        p_out = k == 4 ? pressure_out : thermal.stage
        _open_hall_multidim_pressure_store!(p_out, euler, pressure_in, graph.volume, gamma, k == 3)
        return (
            power = power,
            work = euler.work,
            enthalpy = euler.enthalpy,
            transfers = euler.transfers,
            projection = projection,
            bath = euler.bath,
            bath_energy = euler.bath_energy,
        )
    end
    a = leg(1, bath_opening)
    b = leg(2, a.bath_energy)
    c = leg(3, b.bath_energy)
    d = leg(4, _open_hall_donor_bath_blend(bath_opening, c.bath_energy))
    integral(name) =
        half * (
            (getfield(a.power, name) + getfield(b.power, name) + getfield(c.power, name)) / 3 +
            getfield(d.power, name)
        )
    magnetic_change = _open_hall_magnetic(out, op) - _open_hall_magnetic(input, op)
    field = _OpenHallFieldLedger(
        magnetic_change,
        integral(:raw),
        integral(:current),
        integral(:poynting),
        integral(:identity),
        integral(:sat),
        integral(:assembly),
        integral(:projection),
        magnetic_change - d.projection - integral(:total),
        d.projection,
        a.projection + b.projection + c.projection,
    )
    _open_hall_field_ledger_valid(field)
    pressure_work = _open_hall_donor_work_integral(a.work, b.work, c.work, d.work)
    _open_hall_donor_work_valid(pressure_work)
    enthalpy =
        map((j, k, l, m) -> (j + k + l) / 3 + m, a.enthalpy, b.enthalpy, c.enthalpy, d.enthalpy)
    ideal_work = pressure_work.electron + sum(pressure_work.inlet)
    bath = _open_hall_multidim_bath_integral(bath_opening, a, b, c, d)
    change =
        _open_hall_electron_internal(st, pressure_out) -
        _open_hall_electron_internal(st, pressure_in)
    thermal_ledger = _OpenHallThermalLedger(
        change,
        ideal_work - pressure_work.gradient_rounding,
        enthalpy,
        pressure_work.gradient_rounding,
        change - ideal_work + sum(enthalpy) + _open_hall_bath_outward(bath),
    )
    _open_hall_thermal_ledger_valid(thermal_ledger, bath)
    conduction = if diffusion === nothing
        nothing
    else
        forward, backward = _open_hall_planar_directional_heat(
            a.transfers,
            b.transfers,
            c.transfers,
            d.transfers,
        )
        _OpenHallPlanarHeatLedger(forward, backward)
    end
    return (
        field = field,
        thermal = thermal_ledger,
        pressure_work = pressure_work,
        conduction = conduction,
        bath = bath,
        bath_energy = d.bath_energy,
        thermostat = nothing,
        opening = a.power,
    )
end

function _open_hall_validate_donor_witness(st::OpenHallHybrid{D,T}, witness, step) where {D,T}
    _open_hall_multidim_donor(st) === nothing &&
        return _open_hall_validate_planar_witness(st, witness, step)
    step isa Int && step >= 0 ||
        throw(ArgumentError("open Hall donor witness requires a nonnegative Int step"))
    if iszero(step)
        witness === nothing ||
            throw(ArgumentError("unadvanced open Hall has no opening donor witness"))
        return nothing
    end
    witness isa _OpenHallMultidimDonorWitness{D,T} ||
        throw(ArgumentError("open Hall requires its latest multidimensional donor witness"))
    arrays = _open_hall_planar_arrays(witness)
    for a in arrays
        _mixed_array(a, st.op, "open Hall opening donor data"; finite = true)
    end
    floor = _open_hall_physics(st.model, T)
    all(>=(zero(T)), witness.opening_pressure) && all(>=(floor), witness.opening_density) ||
        throw(ArgumentError("open Hall opening donor pressure or density is outside its domain"))
    live = st.fields
    _mixed_noalias((arrays..., live.B..., live.ui..., live.n, live.pe), "open Hall donor witness")
    _open_hall_donor_work_valid(witness.pressure_work)
    return nothing
end

function _open_hall_replay_multidim_pressure(
    st,
    witness,
    closing::HybridFields,
    h,
    report,
    history,
    conduction_history,
    bath_history,
    entropy = nothing,
)
    witness === nothing && return nothing
    w, thermal = st.work, st.thermal
    input = witness.opening_pressure
    density, velocity = witness.opening_density, witness.opening_velocity
    graph = _open_hall_multidim_donor(st).graph
    geometry = _open_hall_multidim_thermal_geometry(st, graph, density)
    conduction = _open_hall_conduction(st)
    heat_receipt = conduction === nothing ? nothing : _open_hall_empty_conduction(conduction, st.op)
    bath = _open_hall_electron_bath(st)
    bath_phase = bath === nothing ? nothing : _open_hall_donor_bath_opening(bath, bath_history)
    bath_energy = bath_phase === nothing ? nothing : bath_phase.opening
    bath_scales = _open_hall_bath_pressure_scales(st, bath, bath_energy, density)
    bath_receipt = bath === nothing ? nothing : _open_hall_empty_bath(bath)
    _open_hall_direct_state(st, witness.opening_magnetic)
    opening_energy = _open_hall_electron_internal(st, input)
    stored_energy =
        history.initial_energy + history.cumulative.delta_energy - history.last.delta_energy
    opening_energy == stored_energy ||
        throw(ArgumentError("open Hall opening donor energy differs from its thermal history"))
    for d = 1:3
        copyto!(w.base[d], witness.opening_magnetic[d])
    end
    copyto!(thermal.base, input)
    delta, half = _open_hall_pair_duration(h, report.level)
    field, heat, work =
        _OpenHallFieldLedger(), _OpenHallThermalLedger(), _open_hall_donor_work_zero()
    error = tolerance = pressure_error = pressure_tolerance = zero(_OpenHallQ)
    metrics = (
        w.rhs_evaluations,
        w.field_projections,
        w.rate_projections,
        w.worst_constraint,
        w.worst_equation,
        w.worst_work,
    )
    # Scratch counters are diagnostic for a prospective step. Replay does not
    # advance them or reinterpret work from rejected controller levels.
    w.rhs_evaluations = w.field_projections = w.rate_projections = 0
    try
        for _ = 1:report.segments
            coarse = _open_hall_multidim_ssp!(
                st,
                w.coarse,
                w.base,
                delta,
                density,
                velocity,
                thermal.coarse,
                thermal.base,
                nothing,
                bath_energy,
                geometry,
            )
            first = _open_hall_multidim_ssp!(
                st,
                w.half,
                w.base,
                half,
                density,
                velocity,
                thermal.half,
                thermal.base,
                nothing,
                bath_energy,
                geometry,
                entropy;
                opening = coarse.opening,
            )
            fine = _open_hall_multidim_ssp!(
                st,
                w.fine,
                w.half,
                half,
                density,
                velocity,
                thermal.fine,
                thermal.half,
                nothing,
                first.bath_energy,
                geometry,
                entropy,
            )
            difference, limit = _open_hall_field_gate(st, w.base, w.coarse, w.fine)
            discrepancy, pressure_limit =
                _open_hall_pressure_gate(thermal, thermal.base, thermal.coarse, thermal.fine)
            difference <= limit && discrepancy <= pressure_limit ||
                throw(ArgumentError("open Hall donor replay failed its accepted discrepancy gates"))
            difference >= error && ((error, tolerance) = (difference, limit))
            discrepancy >= pressure_error &&
                ((pressure_error, pressure_tolerance) = (discrepancy, pressure_limit))
            field = _open_hall_field_add(field, _open_hall_field_add(first.field, fine.field))
            heat = _open_hall_thermal_add(heat, _open_hall_thermal_add(first.thermal, fine.thermal))
            heat_receipt = _open_hall_conduction_add(
                heat_receipt,
                _open_hall_conduction_add(first.conduction, fine.conduction),
            )
            bath_error = _open_hall_bath_discrepancy(
                thermal,
                bath_scales,
                bath_energy,
                coarse.bath_energy,
                fine.bath_energy,
            )
            bath_error === nothing || throw(
                ArgumentError("open Hall donor replay failed its accepted bath discrepancy gate"),
            )
            bath_receipt =
                _open_hall_bath_add(bath_receipt, _open_hall_bath_add(first.bath, fine.bath))
            bath_energy = fine.bath_energy
            work = _open_hall_donor_work_add(
                work,
                _open_hall_donor_work_add(first.pressure_work, fine.pressure_work),
            )
            for d = 1:3
                copyto!(w.base[d], w.fine[d])
            end
            copyto!(thermal.base, thermal.fine)
        end
    catch err
        err isa _OpenHallRetry || rethrow()
        throw(ArgumentError("open Hall donor replay rejected a saved stage"))
    finally
        w.rhs_evaluations,
        w.field_projections,
        w.rate_projections,
        w.worst_constraint,
        w.worst_equation,
        w.worst_work = metrics
    end
    same(a, b) = all(name -> getfield(a, name) == getfield(b, name), fieldnames(typeof(a)))
    isequal(w.base, closing.B) &&
        isequal(thermal.base, closing.pe) &&
        (error, tolerance) == (report.error, report.tolerance) &&
        (pressure_error, pressure_tolerance) == (history.error, history.tolerance) &&
        same(field, report.field) &&
        same(heat, history.last) &&
        work == witness.pressure_work ||
        throw(ArgumentError("open Hall donor field, pressure or work differs from accepted replay"))
    if heat_receipt !== nothing
        expected = conduction_history.last
        heat_receipt isa _OpenHallPlanarHeatLedger ||
            throw(ArgumentError("open Hall donor replay needs directional heat receipts"))
        expected isa _OpenHallPlanarHeatLedger ||
            throw(ArgumentError("open Hall donor history lacks directional heat receipts"))
        heat_receipt.forward == expected.forward && heat_receipt.backward == expected.backward ||
            throw(ArgumentError("open Hall donor face heat differs from its accepted replay"))
    end
    if bath_receipt !== nothing
        expected = bath_history.last
        bath_receipt.inward == expected.inward &&
            bath_receipt.outward == expected.outward &&
            bath_energy == bath_phase.closing || throw(
            ArgumentError("open Hall donor bath energy or heat differs from its accepted replay"),
        )
    end
    return nothing
end
