struct _MixedPencilHeatHalo{T}
    ranks::NTuple{2,Int}
    send::NTuple{2,Vector{T}}
    recv::NTuple{2,Vector{T}}
end

struct _MixedPencilConduction{D,T,H}
    conductivity::NTuple{D,T}
    temperature::Array{Rational{BigInt},D}
    power::Array{Rational{BigInt},D}
    conductance::NTuple{D,NTuple{2,Rational{BigInt}}}
    rowsum::NTuple{2,Rational{BigInt}}
    halos::H
end

struct _MixedPencilThermalWork{D,T,R,H<:Union{Nothing,NTuple{2,T}},C}
    faces::NTuple{2,T}
    outward_heat_flux::H
    conduction::C
    stage::R
    rates::NTuple{4,R}
    flux::NTuple{D,R}
    divergence::R
end

function _mixed_pencil_inflow_pressure(value, ::Type{T}) where {T}
    value === nothing && return nothing
    value isa NTuple{2,T} && all(v -> isfinite(v) && v > zero(T), value) ||
        throw(ArgumentError("mixed Hall electron inflow needs two strictly positive finite grid-precision pressures"))
    return value
end

function _mixed_pencil_outward_heat_flux(value, ::Type{T}) where {T}
    value === nothing && return nothing
    value isa Tuple{Real,Real} ||
        throw(ArgumentError("mixed Hall outward electron heat flux needs a (low, high) real pair"))
    faces = map(value) do flux
        face = HybridPlasmaPIC._open_hall_bath_face((outward_flux = flux,), T)
        face === nothing ? zero(T) : face.outward_flux
    end
    return all(iszero, faces) ? nothing : faces
end

function _mixed_pencil_conductivity(op::DistributedMixedShockOperators{D,T}, coefficient) where {D,T}
    coefficient === nothing && return nothing
    canonical(k) = HybridPlasmaPIC._open_hall_conductivity_value(T, k)
    if coefficient isa Tuple
        length(coefficient) == D ||
            throw(DimensionMismatch("distributed mixed Hall conductivity needs one coefficient per spatial axis"))
        axes = map(canonical, coefficient)
    else
        value = canonical(coefficient)
        axes = ntuple(_ -> value, Val(D))
    end
    # A periodic singleton has no physical edge, regardless of its coefficient.
    return all(d -> op.n[d] == 1 || iszero(axes[d]), 1:D) ? nothing : axes
end

function _mixed_pencil_heat_halo(op::DistributedMixedShockOperators{D,T}, axis) where {D,T}
    pencil = PencilArrays.pencil(op.physical)
    topo = PencilArrays.topology(pencil)
    partition = findfirst(==(axis), PencilArrays.decomposition(pencil))
    partition === nothing && return nothing
    count = size(topo)[partition]
    count == 1 && return nothing
    coords = PencilArrays.coords_local(topo)
    owned = PencilArrays.range_local(pencil, PencilArrays.LogicalOrder())
    cart = PencilArrays.get_comm(pencil)
    ranks = ntuple(2) do side
        direction = side == 1 ? -1 : 1
        peer = Base.setindex(coords, mod1(coords[partition] + direction, count), partition)
        remote = PencilArrays.range_remote(pencil, peer, PencilArrays.LogicalOrder())
        adjacent = side == 1 ?
                   last(remote[axis]) == mod1(first(owned[axis]) - 1, op.n[axis]) :
                   first(remote[axis]) == mod1(last(owned[axis]) + 1, op.n[axis])
        adjacent && all(d -> d == axis || owned[d] == remote[d], 1:D) ||
            throw(ArgumentError("distributed mixed Hall heat faces must border matching pencils"))
        return Int(MPI.Cart_rank(cart, [i - 1 for i in peer]))
    end
    samples = prod(length(owned[d]) for d = 1:D if d != axis)
    words = HybridPlasmaPIC._check_mpi_count(Base.checked_mul(2, samples), "mixed Hall heat plane")
    buffers() = ntuple(_ -> Vector{T}(undef, words), 2)
    return _MixedPencilHeatHalo(ranks, buffers(), buffers())
end

_mixed_pencil_conduction_workspace(op, ::Nothing) = nothing
function _mixed_pencil_conduction_workspace(op::DistributedMixedShockOperators{D}, conductivity) where {D}
    exact = HybridPlasmaPIC._exact_rational
    spacing = map(exact, op.dx)
    area = prod(Base.tail(spacing))
    norm = (exact(op.sbp.H[1]), exact(op.sbp.H[2]))
    coefficients = ntuple(Val(D)) do d
        op.n[d] == 1 ? zero(Rational{BigInt}) : exact(conductivity[d])
    end
    conductance = ntuple(Val(D)) do d
        if d == 1
            axial = area * coefficients[1] / spacing[1]
            return (axial, axial)
        end
        metric = area * (coefficients[d] / spacing[d]^2)
        return map(H -> H * metric, norm)
    end
    transverse = 2 * sum(coefficients[d] / spacing[d]^2 for d = 2:D)
    rowsum = (
        transverse + coefficients[1] / (spacing[1] * norm[1]),
        transverse + 2 * coefficients[1] / (spacing[1] * norm[2]),
    )
    halos = ntuple(Val(D)) do d
        d == 1 || iszero(coefficients[d]) ? nothing : _mixed_pencil_heat_halo(op, d)
    end
    shape = size(parent(op.stage[1]))
    return _MixedPencilConduction(
        conductivity, zeros(Rational{BigInt}, shape), zeros(Rational{BigInt}, shape),
        conductance, rowsum, halos,
    )
end

_mixed_pencil_thermal_workspace(op, ::Nothing, ::Nothing, ::Nothing) = nothing
function _mixed_pencil_thermal_workspace(
    op::DistributedMixedShockOperators{D}, faces::Tuple, outward_heat_flux, conductivity,
) where {D}
    field() = HybridPlasmaPIC.distributed_field(op)
    conduction = _mixed_pencil_conduction_workspace(op, conductivity)
    return _MixedPencilThermalWork(
        faces, outward_heat_flux, conduction, field(),
        ntuple(_ -> field(), 4), ntuple(_ -> field(), D), field(),
    )
end

_mixed_pencil_conduction_storage(::Nothing, op) = ()
function _mixed_pencil_conduction_storage(work::_MixedPencilConduction, op)
    size(work.temperature) == size(work.power) == size(parent(op.stage[1])) ||
        throw(DimensionMismatch("distributed mixed Hall diffusion workspace has the wrong owned shape"))
    arrays = (work.temperature, work.power)
    for (d, halo) in enumerate(work.halos)
        halo === nothing && continue
        words = 2 * (length(work.temperature) ÷ size(work.temperature, d))
        all(a -> length(a) == words, (halo.send..., halo.recv...)) ||
            throw(DimensionMismatch("distributed mixed Hall heat halo storage changed size"))
        arrays = (arrays..., halo.send..., halo.recv...)
    end
    return arrays
end

@inline _mixed_pencil_x_region(i, n) = HybridPlasmaPIC._open_hall_end_node(i, n) ? 1 : 2

function _mixed_pencil_conduction_gate(work::_MixedPencilConduction, density, gamma, h, op)
    exact = HybridPlasmaPIC._exact_rational
    scale = exact(h) * (exact(gamma) - 1)
    threshold = map(value -> scale * value, work.rowsum)
    for I in CartesianIndices(density)
        region = _mixed_pencil_x_region(I[1], op.n[1])
        exact(density[I]) >= threshold[region] || throw(ArgumentError(
            "distributed mixed Hall electron diffusion exceeds its explicit timestep bound at owned index $I",
        ))
    end
    return nothing
end

_mixed_pencil_thermal_arrays(::Nothing) = ()
_mixed_pencil_thermal_arrays(w::_MixedPencilThermalWork) = (w.stage, w.rates..., w.flux..., w.divergence)
_mixed_pencil_thermal_stage(::Nothing) = nothing
_mixed_pencil_thermal_stage(w::_MixedPencilThermalWork) = w.stage
_mixed_pencil_thermal_rates(::Nothing) = (nothing, nothing, nothing, nothing)
_mixed_pencil_thermal_rates(w::_MixedPencilThermalWork) = w.rates

_mixed_pencil_prepare_conduction!(::Nothing, pressure, density) = nothing
function _mixed_pencil_prepare_conduction!(conduction::_MixedPencilConduction, pressure, density)
    exact = HybridPlasmaPIC._exact_rational
    temperature = conduction.temperature
    for i in eachindex(temperature, pressure, density)
        temperature[i] = exact(pressure[i]) / exact(density[i])
    end
    fill!(conduction.power, zero(eltype(temperature)))
    for (d, halo) in enumerate(conduction.halos)
        halo === nothing && continue
        for (side, edge) in enumerate((first(axes(pressure, d)), last(axes(pressure, d))))
            pe = selectdim(pressure, d, edge)
            ne = selectdim(density, d, edge)
            buffer = halo.send[side]
            for (i, I) in enumerate(CartesianIndices(pe))
                buffer[2*i-1] = pe[I]
                buffer[2*i] = ne[I]
            end
        end
    end
    return nothing
end

_mixed_pencil_exchange_heat!(::Nothing, op) = true
function _mixed_pencil_exchange_heat!(conduction::_MixedPencilConduction{D,T}, op) where {D,T}
    cart = PencilArrays.get_comm(PencilArrays.pencil(op.physical))
    complete = true
    for (d, halo) in enumerate(conduction.halos)
        halo === nothing && continue
        for side in 1:2
            opposite = 3 - side
            tag = 2 * (d - 1) + side
            _, status = MPI.Sendrecv!(
                halo.send[side], halo.recv[opposite], cart, MPI.Status;
                dest = halo.ranks[side], source = halo.ranks[opposite], sendtag = tag, recvtag = tag,
            )
            complete &= MPI.Get_count(status, T) == length(halo.recv[opposite])
        end
    end
    return complete
end

function _mixed_pencil_conductive_edges!(conduction::_MixedPencilConduction{D}, op) where {D}
    exact = HybridPlasmaPIC._exact_rational
    temperature, power = conduction.temperature, conduction.power
    entropy = zero(eltype(power))
    for d = 1:D
        faces = conduction.conductance[d]
        iszero(first(faces)) && continue
        halo = conduction.halos[d]
        last_owned = size(power, d)
        increment = CartesianIndex(ntuple(i -> Int(i == d), Val(D)))
        for I in CartesianIndices(power)
            J = if I[d] < last_owned
                I + increment
            elseif d == 1 || halo !== nothing
                continue
            else
                CartesianIndex(Base.setindex(Tuple(I), 1, d))
            end
            left, right = temperature[I], temperature[J]
            jump = right - left
            iszero(jump) && continue
            region = _mixed_pencil_x_region(I[1], op.n[1])
            transfer = faces[region] * jump
            power[I] += transfer
            power[J] -= transfer
            entropy += transfer * jump / (left * right)
        end
        halo === nothing && continue
        for (side, edge) in enumerate((1, last_owned))
            owned_temperature = selectdim(temperature, d, edge)
            owned_power = selectdim(power, d, edge)
            received = halo.recv[side]
            for (i, I) in enumerate(CartesianIndices(owned_temperature))
                remote = exact(received[2*i-1]) / exact(received[2*i])
                local_temperature = owned_temperature[I]
                jump = remote - local_temperature
                iszero(jump) && continue
                region = _mixed_pencil_x_region(I[1], op.n[1])
                transfer = faces[region] * jump
                owned_power[I] += transfer
                # The opposite owner adds the opposite power. The + side
                # alone counts entropy for the oriented periodic edge.
                if side == 2
                    entropy += transfer * jump / (local_temperature * remote)
                end
            end
        end
    end
    return entropy
end

_mixed_pencil_thermal_rate!(::Nothing, args...) = nothing
function _mixed_pencil_thermal_rate!(
    work::_MixedPencilThermalWork, out, n, ui, hall, physics, op::DistributedMixedShockOperators{D,T},
) where {D,T}
    # The Ohm stage has already admitted and stored this pressure, its
    # spatial gradient, the same-stage current, and the density reciprocal.
    pressure = parent(hall.pe)
    ions, current, gradp = map(parent, ui), map(parent, hall.J), map(parent, hall.gradp)
    reciprocal = parent(hall.ninv)
    flux = map(parent, work.flux)
    electron = HybridPlasmaPIC._open_hall_electron_velocity
    conduction = work.conduction
    HybridPlasmaPIC._mpi_collective_stage(op.comm, _MIXED_PENCIL_ADVANCE, "electron pressure flux") do
        for d = 1:D, I in CartesianIndices(pressure)
            ue = electron(ions[d][I], current[d][I], reciprocal[I])
            value = HybridPlasmaPIC._open_hall_pressure_flux(pressure[I], ue)
            isfinite(value) ||
                throw(ArgumentError("mixed Hall electron pressure flux exceeds grid range at axis $d, owned index $I"))
            flux[d][I] = value
        end
        _mixed_pencil_prepare_conduction!(conduction, pressure, parent(n))
    end
    _mixed_pencil_divergence!(work.divergence, work.flux, op)
    heat_received = _mixed_pencil_exchange_heat!(conduction, op)
    exact = HybridPlasmaPIC._exact_rational
    z = zero(Rational{BigInt})
    outward_heat_flux = work.outward_heat_flux
    heat_zeros = outward_heat_flux === nothing ? () : (z, z)
    conduction_zeros = conduction === nothing ? () : (z, z, z, z)
    zero_receipt = (z, z, z, z, heat_zeros..., conduction_zeros...)
    totals = _pencil_exact_sum(
        op.comm, _MIXED_PENCIL_ADVANCE, "owned electron pressure rate and work", "global electron pressure work",
        zero_receipt, (a, b) -> map(+, a, b),
    ) do
        heat_received || throw(DimensionMismatch("distributed mixed Hall heat exchange truncated a face"))
        ideal_entropy = conduction === nothing ? z : _mixed_pencil_conductive_edges!(conduction, op)
        gamma = exact(physics.closure.γ)
        gamma_minus_one = gamma - 1
        area = prod(exact, Base.tail(op.dx))
        enthalpy = area * gamma / gamma_minus_one
        weights = map(exact, op.sbp.H)
        heat_rate = if outward_heat_flux === nothing
            nothing
        else
            map(
                (q, weight) -> -gamma_minus_one * exact(q) / weight,
                outward_heat_flux,
                (first(weights), last(weights)),
            )
        end
        divergence = parent(work.divergence)
        rate_out = parent(out)
        owned_power, owned_work = z, z
        faces = owned_heat = (z, z)
        net_edge_power = represented_conduction = represented_entropy = z
        for I in CartesianIndices(pressure)
            weight = weights[I[1]]
            volume = area * weight
            qinv = reciprocal[I]
            ue = ntuple(d -> electron(ions[d][I], current[d][I], qinv), Val(D))
            work_row = sum(ue[d] * exact(gradp[d][I]) for d = 1:D)
            rate = HybridPlasmaPIC._open_hall_advective_pressure_rate(
                gamma, gamma_minus_one, divergence[I], work_row,
            )
            side = I[1] == 1 ? 1 : I[1] == op.n[1] ? 2 : 0
            if side != 0
                normal = side == 1 ? -1 : 1
                correction, trace = HybridPlasmaPIC._open_hall_upwind_pressure(
                    gamma, ue[1], pressure[I], work.faces[side], flux[1][I], weight, normal,
                )
                rate += correction
                faces = Base.setindex(faces, faces[side] + enthalpy * trace, side)
            end
            represented = HybridPlasmaPIC._from_exact(T, rate)
            isfinite(represented) ||
                throw(ArgumentError("mixed Hall electron pressure rate exceeds grid range at owned index $I"))
            if conduction !== nothing && !iszero(conduction.power[I])
                conductive_power = conduction.power[I]
                net_edge_power += conductive_power
                rate += gamma_minus_one * conductive_power / volume
                combined = HybridPlasmaPIC._from_exact(T, rate)
                isfinite(combined) || throw(ArgumentError(
                    "mixed Hall electron pressure rate with conduction exceeds grid range at owned index $I",
                ))
                transfer = volume * (exact(combined) - exact(represented)) / gamma_minus_one
                represented_conduction += transfer
                represented_entropy += transfer / conduction.temperature[I]
                represented = combined
            end
            if heat_rate !== nothing && side != 0 && !iszero(heat_rate[side])
                # Compare both rounded rates at the same stored stage.
                combined = HybridPlasmaPIC._from_exact(T, rate + heat_rate[side])
                isfinite(combined) || throw(ArgumentError(
                    "mixed Hall electron pressure rate with boundary heat exceeds grid range at owned index $I",
                ))
                inward = volume * (exact(combined) - exact(represented)) / gamma_minus_one
                owned_heat = Base.setindex(owned_heat, owned_heat[side] + inward, side)
                represented = combined
            end
            rate_out[I] = represented
            owned_work += volume * work_row
            owned_power += volume * exact(represented) / gamma_minus_one
        end
        result = (owned_power, owned_work, faces...)
        heat_rate === nothing || (result = (result..., owned_heat...))
        conduction === nothing && return result
        return (result..., net_edge_power, ideal_entropy, represented_conduction, represented_entropy)
    end
    power, pressure_work, lower, upper = totals
    represented_heat = outward_heat_flux === nothing ? nothing : (totals[5], totals[6])
    conduction_ledger = if conduction === nothing
        nothing
    else
        offset = length(totals) - 4
        edge_power, ideal_entropy, represented_conduction, represented_entropy =
            ntuple(i -> totals[offset+i], Val(4))
        iszero(edge_power) && ideal_entropy >= 0 &&
            (!iszero(ideal_entropy) || (iszero(represented_conduction) && iszero(represented_entropy))) ||
            throw(ArgumentError("distributed mixed Hall conductive edges violate their exact energy or entropy balance"))
        HybridPlasmaPIC._OpenHallConductionLedger(
            represented_conduction, ideal_entropy, represented_entropy,
        )
    end
    return (; power, pressure_work, outward_enthalpy = (lower, upper), represented_heat, conduction_ledger)
end

_mixed_pencil_pressure_affine!(::Nothing, args...) = nothing
function _mixed_pencil_pressure_affine!(out::PencilArrays.PencilArray{T}, input, h::T, divisor, rates, weights, op) where {T}
    HybridPlasmaPIC._mpi_collective_stage(op.comm, _MIXED_PENCIL_ADVANCE, "strictly positive RK electron pressure") do
        affine = HybridPlasmaPIC._RK4Affine(h, divisor)
        dst, base = parent(out), parent(input)
        terms = map(parent, rates)
        for i in eachindex(dst, base)
            values = map(rate -> rate[i], terms)
            value = HybridPlasmaPIC._rk4_affine_exact(affine, base[i], values, weights)
            isfinite(value) && value > zero(T) ||
                throw(ArgumentError("mixed Hall RK electron pressure must be finite and positive at owned index $i"))
            dst[i] = value
        end
    end
    return out
end

_mixed_pencil_thermal_receipt(::Nothing, args...) = nothing
_mixed_pencil_heat_receipt(::Nothing, args...) = nothing
function _mixed_pencil_heat_receipt(flux, stages, coefficients, h, op)
    exact = HybridPlasmaPIC._exact_rational
    measure = exact(h) * prod(exact, Base.tail(op.dx)) * op.transverse_count
    outward = map(q -> measure * exact(q), flux)
    represented = ntuple(
        side -> sum(coefficients[i] * stages[i].thermal.represented_heat[side] for i = 1:4), 2,
    )
    consistent = all(1:2) do side
        ideal, stored = outward[side], represented[side]
        iszero(ideal) ? iszero(stored) : stored * ideal <= 0
    end
    consistent ||
        throw(ArgumentError("mixed Hall represented heat disagrees with the signed face flux"))
    z = zero(Rational{BigInt})
    return HybridPlasmaPIC._OpenHallBathLedger(
        map(q -> max(-q, z), outward), map(q -> max(q, z), outward), represented, z, z,
    )
end

function _mixed_pencil_thermal_receipt(w::_MixedPencilThermalWork, input, output, physics, stages, h, op)
    z = zero(Rational{BigInt})
    initial, final = _pencil_exact_sum(
        op.comm, _MIXED_PENCIL_ADVANCE, "owned electron internal energy", "global electron internal energy",
        (z, z), (a, b) -> map(+, a, b),
    ) do
        closure = physics.closure
        energy(field) = HybridPlasmaPIC._open_hall_electron_internal(op, closure.γ, parent(field))
        (energy(input), energy(output))
    end
    return HybridPlasmaPIC._mpi_collective_stage(op.comm, _MIXED_PENCIL_ADVANCE, "electron thermal ledger") do
        coefficients = _mixed_pencil_rk_weights(h)
        power = sum(coefficients[i] * stages[i].thermal.power for i = 1:4)
        work = sum(coefficients[i] * stages[i].thermal.pressure_work for i = 1:4)
        faces = ntuple(side -> sum(coefficients[i] * stages[i].thermal.outward_enthalpy[side] for i = 1:4), 2)
        bath = _mixed_pencil_heat_receipt(w.outward_heat_flux, stages, coefficients, h, op)
        spatial_defect = power - work + sum(faces) + HybridPlasmaPIC._open_hall_bath_outward(bath)
        delta = final - initial
        ledger = HybridPlasmaPIC._OpenHallThermalLedger(
            delta, work, faces, spatial_defect, delta - power,
        )
        HybridPlasmaPIC._open_hall_thermal_ledger_valid(ledger, bath)
        report = (energy_before = initial, energy_after = final, ledger = ledger)
        conduction = HybridPlasmaPIC._open_hall_conduction_integral(
            map(s -> s.thermal.conduction_ledger, stages), coefficients,
        )
        conduction === nothing || (report = merge(report, (; conduction)))
        bath === nothing && return report
        outward = map(-, bath.outward, bath.inward)
        boundary_heat = (
            ideal_outward = outward, represented_inward = bath.represented_inward,
            storage_defect = map(+, outward, bath.represented_inward),
        )
        return merge(report, (; boundary_heat))
    end
end
