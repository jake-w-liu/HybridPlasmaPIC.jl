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

# --- One donor stage ------------------------------------------------------------------------
#
# Each new pressure is the exact law of the stored stage values, rounded once. Double-double
# sums with an error bound settle almost every cell, and the others use rationals. The work
# totals are exact sums in fixed integer limbs.

# duration/(2H) across x and duration/(2dx) along the other axes, at the x faces and in the
# interior. Times a sum of two velocities, each is a face flow per volume of the cell.
struct _OpenHallDonorFactors{D}
    duration::_OpenHallQ
    exact::NTuple{D,NTuple{2,_OpenHallQ}}
    pairs::NTuple{D,NTuple{2,_DoubleFloat64}}
end

function _open_hall_donor_factors(op::MixedShockOperators{D}, duration) where {D}
    Q = _exact_rational
    exact = ntuple(Val(D)) do d
        widths = d == 1 ? (op.sbp.H[1], op.sbp.H[2]) : (op.dx[d], op.dx[d])
        map(width -> duration / (2 * Q(width)), widths)
    end
    pairs = map(exact) do faces
        map(faces) do value
            pair = _dd_pair(value)
            # An infinite factor leaves every cell that uses it unresolved.
            _dd_operand(pair[1]) ? pair : (Inf, 0.0)
        end
    end
    return _OpenHallDonorFactors(duration, exact, pairs)
end

# Without a normal field no current crosses a face, so a specular wall stops all electrons.
@inline _open_hall_stopped(boundary, walls, side) = boundary && walls[side < 0 ? 1 : 2]

# The cell beside I on one side of axis d, or I itself at an x face.
@inline function _open_hall_donor_neighbor(shape, I, d, side)
    index = I[d] + side
    1 <= index <= shape[d] && return Base.setindex(I, index, d), false
    d == 1 && return I, true
    return Base.setindex(I, side < 0 ? shape[d] : 1, d), false
end

# The electron velocity as a double-double, with the size of its terms. An infinite size
# marks operands that the bounds do not cover.
@inline function _open_hall_donor_velocity(ui, hall, d, I)
    operands = map(Float64, (ui[d][I], hall.J[d][I], hall.ninv[I]))
    all(_dd_factor, operands) || return _ZERO_PAIR, Inf
    velocity, rest, magnitude = _open_hall_velocity_pair(operands...)
    return _eft_two_sum(velocity, rest), magnitude
end

# The pressure of cell I after one leg without heat, the size of its terms, and an upper
# bound on the fraction of the cell that the leg drains. Neglected roundings stay below
# 2^-95 times the size.
@inline function _open_hall_donor_cell(
    pressure,
    ui,
    hall,
    inflow,
    gamma::Float64,
    factors,
    I::CartesianIndex{D},
    walls,
) where {D}
    shape = size(pressure)
    layer = _open_hall_end_node(I[1], shape[1]) ? 1 : 2
    own = Float64(pressure[I])
    kept = _eft_two_product(gamma, own)
    value, magnitude, covered = (own, 0.0), abs(own), _dd_factor(own)
    outgoing = net = flows = 0.0
    for d = 1:D
        shape[d] == 1 && continue
        factor = factors.pairs[d][layer]
        here, here_size = _open_hall_donor_velocity(ui, hall, d, I)
        for side in (-1, 1)
            K, boundary = _open_hall_donor_neighbor(shape, I, d, side)
            _open_hall_stopped(boundary, walls, side) && continue
            there, there_size =
                boundary ? (here, here_size) : _open_hall_donor_velocity(ui, hall, d, K)
            other = Float64(boundary ? inflow[side < 0 ? 1 : 2] : pressure[K])
            covered &= _dd_factor(other)
            flow = _dd_mul(factor, _dd_add(here, there))
            outward = side * flow[1]
            # Outflow carries the pressure of this cell, inflow that of the other side.
            carried = outward < 0 ? _dd_add(kept, _eft_two_sum(other, -own)) : kept
            change = _dd_mul(flow, carried)
            value = _dd_add(value, (-side * change[1], -side * change[2]))
            scale = factor[1] * (here_size + there_size)
            # A certain outflow carries only this cell's own pressure.
            carried_size = abs(kept[1]) + (outward > 0x1p-90 * scale ? 0.0 : abs(other) + abs(own))
            magnitude += scale * carried_size
            outgoing += max(outward, 0.0)
            net += outward
            flows += scale
        end
    end
    covered || return value, Inf, Inf
    return value, magnitude, outgoing + (gamma - 1) * max(net, 0.0) + 0x1p-44 * gamma * flows
end

function _open_hall_donor_cell_exact(
    pressure,
    ui,
    hall,
    inflow,
    gamma::Real,
    factors,
    I::CartesianIndex{D},
    walls,
) where {D}
    Q = _exact_rational
    shape = size(pressure)
    layer = _open_hall_end_node(I[1], shape[1]) ? 1 : 2
    own, excess = Q(pressure[I]), Q(gamma) - 1
    value, outgoing, net = own, zero(_OpenHallQ), zero(_OpenHallQ)
    for d = 1:D
        shape[d] == 1 && continue
        here = _open_hall_electron_velocity(ui, hall, d, I)
        for side in (-1, 1)
            K, boundary = _open_hall_donor_neighbor(shape, I, d, side)
            _open_hall_stopped(boundary, walls, side) && continue
            there = boundary ? here : _open_hall_electron_velocity(ui, hall, d, K)
            flow = side * factors.exact[d][layer] * (here + there)
            donor = flow < 0 ? Q(boundary ? inflow[side < 0 ? 1 : 2] : pressure[K]) : own
            value -= flow * (excess * own + donor)
            outgoing += max(flow, zero(_OpenHallQ))
            net += flow
        end
    end
    return value, outgoing + excess * max(net, zero(_OpenHallQ))
end

# Round value, or (2*opening + value)/3 for a blended stage, with whether that is certain and
# the stage pressure itself is certainly nonnegative.
@inline function _open_hall_donor_round(::Type{T}, value, magnitude, opening) where {T}
    iszero(magnitude) || value[1] >= 0x1p-94 * magnitude || return zero(T), false
    if opening !== nothing
        first = Float64(opening)
        _dd_factor(first) || return zero(T), false
        magnitude += 2 * abs(first)
        value = _dd_div(_dd_add(value, 2 * first), (3.0, 0.0))
    end
    iszero(magnitude) && return zero(T), true
    head, rest = value
    bound = 0x1p-94 * magnitude
    return _certain_rounding(T, head, head + (rest - bound), head + (rest + bound))
end

# Exact heat gain of cell I in pressure units and the fraction that conduction and the bath
# can drain, each with a Float64 form. Transport alone has neither.
@inline _open_hall_donor_heat(::Nothing, i) = _ZERO_PAIR, 0.0
@inline function _open_hall_donor_heat(heat, i)
    gain, loss = _dd_pair(heat.gain[i]), nextfloat(_from_exact(Float64, heat.loss[i]))
    return (_dd_factor(gain[1]) ? gain : (Inf, 0.0)), loss
end
_open_hall_donor_heat_exact(::Nothing, i) = zero(_OpenHallQ), zero(_OpenHallQ)
_open_hall_donor_heat_exact(heat, i) = heat.gain[i], heat.loss[i]

# Advance every cell by one leg, and average it with two parts of `opening` when that is
# given. Infinite values are left for the caller to reject.
function _open_hall_donor_cells!(
    out::Array{T,D},
    pressure,
    ui,
    hall,
    inflow,
    gamma,
    factors,
    heat,
    opening,
    walls = (false, false),
) where {T,D}
    native, Q = _boris_accuracy_mode(), _exact_rational
    sites = LinearIndices(pressure)
    for I in CartesianIndices(pressure)
        initial = opening === nothing ? nothing : opening[I]
        inputs = (pressure, ui, hall, inflow)
        value, magnitude, drain =
            native ? _open_hall_donor_cell(inputs..., Float64(gamma), factors, I, walls) :
            (_ZERO_PAIR, Inf, Inf)
        gain, loss = _open_hall_donor_heat(heat, sites[I])
        represented, certified =
            _open_hall_donor_round(T, _dd_add(value, gain), magnitude + abs(gain[1]), initial)
        if certified && (drain + loss) * (1 + 0x1p-44) <= 1
            out[I] = represented
            continue
        end
        exact, drained = _open_hall_donor_cell_exact(inputs..., gamma, factors, I, walls)
        warmed, lost = _open_hall_donor_heat_exact(heat, sites[I])
        drained + lost <= 1 || throw(_OpenHallRetry(:donor_transport_bound, sites[I]))
        exact += warmed
        exact >= 0 || throw(
            ArgumentError("open Hall donor pressure stage left the nonnegative energy domain"),
        )
        out[I] = _from_exact(T, initial === nothing ? exact : (2 * Q(initial) + exact) / 3)
    end
    return nothing
end

# Exact work sums by axis, separately for cells at the x faces and in the interior, whose
# face areas differ.
struct _OpenHallDonorSums{D}
    electron::NTuple{D,NTuple{2,_ExactTripleSum}}
    magnetic::NTuple{D,NTuple{2,_ExactTripleSum}}
    ion::NTuple{D,NTuple{2,_ExactProductSum}}
    stored::NTuple{2,_ExactTripleSum}
    inlet::NTuple{2,_ExactTripleSum}
    enthalpy::NTuple{2,_ExactTripleSum}
end

function _OpenHallDonorSums{D}() where {D}
    triples() = (_ExactTripleSum(), _ExactTripleSum())
    products() = (_ExactProductSum(), _ExactProductSum())
    return _OpenHallDonorSums{D}(
        ntuple(_ -> triples(), Val(D)),
        ntuple(_ -> triples(), Val(D)),
        ntuple(_ -> products(), Val(D)),
        triples(),
        triples(),
        triples(),
    )
end

# Add factor*(ui - J/n), all of them stored values.
@inline function _add_velocity!(total::_ExactTripleSum, ui, hall, d, I, factor::Float64)
    iszero(factor) && return nothing
    _add_product!(total.products, Float64(ui[d][I]), factor)
    _add_product!(total, -Float64(hall.J[d][I]), Float64(hall.ninv[I]), factor)
    return nothing
end

function _open_hall_donor_sums(
    pressure::Array{T,D},
    ui,
    hall,
    inflow,
    walls = (false, false),
) where {T,D}
    shape, sums = size(pressure), _OpenHallDonorSums{D}()
    for I in CartesianIndices(pressure)
        layer = _open_hall_end_node(I[1], shape[1]) ? 1 : 2
        own = Float64(pressure[I])
        for d = 1:D
            _add_velocity!(sums.stored[layer], ui, hall, d, I, Float64(hall.gradp[d][I]))
            shape[d] == 1 && continue
            below, _ = _open_hall_donor_neighbor(shape, I, d, -1)
            above, boundary = _open_hall_donor_neighbor(shape, I, d, 1)
            upper, reciprocal = Float64(pressure[above]), Float64(hall.ninv[I])
            current, flow = Float64(hall.J[d][I]), Float64(ui[d][I])
            for difference in _eft_two_sum(upper, -Float64(pressure[below]))
                iszero(difference) && continue
                _add_product!(sums.magnetic[d][layer], current, reciprocal, difference)
                _add_product!(sums.ion[d][layer], flow, difference)
            end
            boundary && continue
            for difference in _eft_two_sum(upper, -own)
                _add_velocity!(sums.electron[d][layer], ui, hall, d, I, difference)
                _add_velocity!(sums.electron[d][layer], ui, hall, d, above, difference)
            end
        end
        layer == 1 || continue
        side = I[1] == 1 ? 1 : 2
        walls[side] && continue
        normal = side == 1 ? -1 : 1
        # Both choices agree for a vanishing velocity.
        if normal * _open_hall_donor_direction(ui, hall, I) > 0
            _add_velocity!(sums.enthalpy[side], ui, hall, 1, I, normal * own)
        else
            entering = Float64(inflow[side])
            _add_velocity!(sums.enthalpy[side], ui, hall, 1, I, normal * entering)
            for difference in _eft_two_sum(entering, -own)
                _add_velocity!(sums.inlet[side], ui, hall, 1, I, normal * difference)
            end
        end
    end
    return sums
end

# Sign of the axial electron velocity.
@inline function _open_hall_donor_direction(ui, hall, I)
    velocity, magnitude = _open_hall_donor_velocity(ui, hall, 1, I)
    _boris_accuracy_mode() && abs(velocity[1]) > 0x1p-90 * magnitude && return sign(velocity[1])
    return Float64(sign(_open_hall_electron_velocity(ui, hall, 1, I)))
end

# Gradient work shared by electrons, ions and field, the part that rounding of the stored
# gradient moves, the inlet work, and the enthalpy that leaves through each x face.
function _open_hall_donor_leg_work(sums::_OpenHallDonorSums{D}, graph, factors, gamma) where {D}
    Q = _exact_rational
    volume = (graph.volume[1], graph.volume[2])
    total(parts) =
        sum(1:D) do d
            sum(l -> factors.exact[d][l] * volume[l] * Q(parts[d][l]), 1:2)
        end
    electron, magnetic, ion = total(sums.electron), total(sums.magnetic), -total(sums.ion)
    # Duration times the area of an x face, from its cell's factor duration/(2H).
    face = 2 * factors.exact[1][1] * volume[1]
    stored = factors.duration * sum(l -> volume[l] * Q(sums.stored[l]), 1:2)
    work = (
        electron = electron,
        magnetic = magnetic,
        ion = ion,
        gradient_rounding = electron - stored,
        inlet = map(part -> face * Q(part), sums.inlet),
    )
    _open_hall_donor_work_valid(work)
    weight = face * Q(gamma) / (Q(gamma) - 1)
    return work, map(part -> weight * Q(part), sums.enthalpy)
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

function _open_hall_multidim_bath_heat!(
    candidate,
    energy,
    bath_energy::NTuple{2,Any},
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
            heat = _open_hall_donor_heat_term(heat)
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
            heat = _open_hall_donor_heat_term(heat)
            candidate[i] -= heat
            candidate[j] += heat
        end
        transfers[e] = heat
    end
    return transfers
end

# Heat of one leg by conduction and bath exchange, with the receipt of each.
function _open_hall_multidim_heat(
    st,
    pressure::Array{T},
    graph,
    half,
    diffusion,
    bath_energy,
    bath_step,
    entropy,
    divisor,
) where {T}
    diffusion === nothing && bath_step === nothing && return nothing, nothing, (nothing, nothing)
    Q = _exact_rational
    excess = Q(st.model.closure.γ) - 1
    energy = map((p, volume) -> Q(p) * volume / excess, pressure, graph.volume)
    gained = zeros(_OpenHallQ, size(pressure))
    transfers = nothing
    if diffusion !== nothing
        transfers = _open_hall_multidim_diffuse!(gained, energy, diffusion, half, T)
        entropy === nothing ||
            _open_hall_interior_entropy!(entropy, energy, transfers, diffusion, divisor)
    end
    exchange =
        bath_step === nothing ? (nothing, nothing) :
        _open_hall_multidim_bath_heat!(gained, energy, bath_energy, bath_step, entropy, divisor)
    rows = (
        diffusion === nothing ? nothing : diffusion.row_loss,
        bath_step === nothing ? nothing : bath_step.geometry.row_loss,
    )
    loss = map(eachindex(graph.volume)) do i
        half * sum(row -> row === nothing ? zero(_OpenHallQ) : row[i], rows) / graph.volume[i]
    end
    gain = map((heat, volume) -> excess * heat / volume, gained, graph.volume)
    return (; gain, loss), transfers, exchange
end

function _open_hall_multidim_pressure_leg!(
    out,
    st,
    pressure,
    ui,
    graph,
    half,
    factors,
    diffusion,
    bath_energy,
    bath_step,
    entropy,
    divisor,
    opening,
)
    hall, inflow, gamma = st.work.hall, st.thermal.faces, st.model.closure.γ
    heat, transfers, (bath, closing) = _open_hall_multidim_heat(
        st,
        pressure,
        graph,
        half,
        diffusion,
        bath_energy,
        bath_step,
        entropy,
        divisor,
    )
    walls = _open_hall_specular_faces(st.ion_boundary)
    _open_hall_donor_cells!(out, pressure, ui, hall, inflow, gamma, factors, heat, opening, walls)
    sums = _open_hall_donor_sums(pressure, ui, hall, inflow, walls)
    work, enthalpy = _open_hall_donor_leg_work(sums, graph, factors, gamma)
    return (; work, enthalpy, transfers, bath, bath_energy = closing)
end

function _open_hall_multidim_pressure_store!(out, advanced)
    for i in eachindex(out, advanced)
        isfinite(advanced[i]) || throw(_OpenHallRetry(:donor_pressure_range, i))
        out[i] = advanced[i]
    end
    return nothing
end

# Round (2*initial + stage + half*rate)/3 once from its exact value.
@inline function _open_hall_blend_value(initial::T, stage::T, half, duration, rate::T) where {T}
    operands = map(Float64, (initial, stage, duration, rate))
    if _boris_accuracy_mode() && all(_dd_factor, operands)
        change, low = _eft_two_product(operands[3], operands[4])
        total = _eft_sum_dd((2 * operands[1], operands[2], change, low))
        iszero(total[1]) && return zero(T)
        value, certified = _certain_dd(T, _dd_div(total, (3.0, 0.0)))
        certified && return value
    end
    Q = _exact_rational
    return _from_exact(T, (2 * Q(initial) + Q(stage) + half * Q(rate)) / 3)
end

function _open_hall_multidim_field_blend!(out, initial, stage, rate, half)
    # Half of a stored step is a Float64, unless it is subnormal.
    stored = _from_exact(Float64, half)
    duration = _exact_rational(stored) == half ? stored : Inf
    for d = 1:3, i in eachindex(out[d])
        value = _open_hall_blend_value(initial[d][i], stage[d][i], half, duration, rate[d][i])
        isfinite(value) || throw(_OpenHallRetry(:affine_range, (component = d, index = i)))
        out[d][i] = value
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
    factors = _open_hall_donor_factors(op, half)
    advanced = thermal.rates[1]
    diffusion = donor_geometry.diffusion
    bath_step = _open_hall_multidim_bath_step(donor_geometry.bath, half)
    # All legs use the field, pressure and bath energy of the same SSP stage.
    function leg(k, bath_energy)
        B = k == 1 ? input : w.stage
        pressure = k == 1 ? pressure_in : thermal.stage
        # The next step from this state reuses the first rate, and its pressure leg reads the
        # current and gradient of that stage. The free slots keep all three.
        rate = w.rates[min(k, 2)]
        live, kept = (w.hall.J..., w.hall.gradp...), (w.rates[3]..., w.rates[4]...)
        power = if k == 1 && opening !== nothing
            foreach(copyto!, live, kept)
            opening
        else
            _open_hall_rate!(st, rate, B, n, ui, pressure, nothing, nothing, nothing, true)
        end
        k == 1 && foreach(copyto!, kept, live)
        stage_diffusion = _open_hall_multidim_stage_diffusion(diffusion, pressure, B)
        leg_receipt = _open_hall_multidim_pressure_leg!(
            advanced,
            st,
            pressure,
            ui,
            graph,
            half,
            factors,
            stage_diffusion,
            bath_energy,
            bath_step,
            entropy,
            k == 4 ? 1 : 3,
            k == 3 ? pressure_in : nothing,
        )
        if k == 3
            _open_hall_multidim_field_blend!(w.raw, input, B, rate, half)
        else
            _open_hall_affine!(w.raw, B, h, 2, (rate,), (1,))
        end
        raw = _open_hall_magnetic(w.raw, op, w.projection.exact_sums[1], w.projection.exact_sums[2])
        destination = k == 4 ? out : w.stage
        _open_hall_project_field!(st, destination, w.raw)
        projection =
            _open_hall_magnetic(
                destination,
                op,
                w.projection.exact_sums[1],
                w.projection.exact_sums[2],
            ) - raw
        p_out = k == 4 ? pressure_out : thermal.stage
        _open_hall_multidim_pressure_store!(p_out, advanced)
        return (; power, projection, leg_receipt...)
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
    sums = w.projection.exact_sums
    magnetic_change =
        _open_hall_magnetic(out, op, sums[1], sums[2]) -
        _open_hall_magnetic(input, op, sums[1], sums[2])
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
