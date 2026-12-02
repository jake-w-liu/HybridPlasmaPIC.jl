struct _MixedPencilThermalWork{D,T,R,H<:Union{Nothing,NTuple{2,T}}}
    faces::NTuple{2,T}
    outward_heat_flux::H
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

_mixed_pencil_thermal_workspace(op, ::Nothing, ::Nothing) = nothing
function _mixed_pencil_thermal_workspace(
    op::DistributedMixedShockOperators{D}, faces::Tuple, outward_heat_flux,
) where {D}
    field() = HybridPlasmaPIC.distributed_field(op)
    return _MixedPencilThermalWork(
        faces, outward_heat_flux, field(), ntuple(_ -> field(), 4), ntuple(_ -> field(), D), field(),
    )
end

_mixed_pencil_thermal_arrays(::Nothing) = ()
_mixed_pencil_thermal_arrays(w::_MixedPencilThermalWork) = (w.stage, w.rates..., w.flux..., w.divergence)
_mixed_pencil_thermal_stage(::Nothing) = nothing
_mixed_pencil_thermal_stage(w::_MixedPencilThermalWork) = w.stage
_mixed_pencil_thermal_rates(::Nothing) = (nothing, nothing, nothing, nothing)
_mixed_pencil_thermal_rates(w::_MixedPencilThermalWork) = w.rates

_mixed_pencil_thermal_rate!(::Nothing, args...) = nothing
function _mixed_pencil_thermal_rate!(
    work::_MixedPencilThermalWork, out, ui, hall, physics, op::DistributedMixedShockOperators{D,T},
) where {D,T}
    # The Ohm stage has already admitted and stored this pressure, its
    # spatial gradient, the same-stage current, and the density reciprocal.
    pressure = parent(hall.pe)
    ions, current, gradp = map(parent, ui), map(parent, hall.J), map(parent, hall.gradp)
    reciprocal = parent(hall.ninv)
    flux = map(parent, work.flux)
    electron = HybridPlasmaPIC._open_hall_electron_velocity
    HybridPlasmaPIC._mpi_collective_stage(op.comm, _MIXED_PENCIL_ADVANCE, "electron pressure flux") do
        for d = 1:D, I in CartesianIndices(pressure)
            ue = electron(ions[d][I], current[d][I], reciprocal[I])
            value = HybridPlasmaPIC._open_hall_pressure_flux(pressure[I], ue)
            isfinite(value) ||
                throw(ArgumentError("mixed Hall electron pressure flux exceeds grid range at axis $d, owned index $I"))
            flux[d][I] = value
        end
    end
    _mixed_pencil_divergence!(work.divergence, work.flux, op)
    exact = HybridPlasmaPIC._exact_rational
    z = zero(Rational{BigInt})
    outward_heat_flux = work.outward_heat_flux
    zero_receipt = outward_heat_flux === nothing ? (z, z, z, z) : (z, z, z, z, z, z)
    totals = _pencil_exact_sum(
        op.comm, _MIXED_PENCIL_ADVANCE, "owned electron pressure rate and work", "global electron pressure work",
        zero_receipt, (a, b) -> map(+, a, b),
    ) do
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
        heat_rate === nothing ? result : (result..., owned_heat...)
    end
    power, pressure_work, lower, upper = totals
    represented_heat = outward_heat_flux === nothing ? nothing : (totals[5], totals[6])
    return (; power, pressure_work, outward_enthalpy = (lower, upper), represented_heat)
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
        bath === nothing && return report
        outward = map(-, bath.outward, bath.inward)
        boundary_heat = (
            ideal_outward = outward, represented_inward = bath.represented_inward,
            storage_defect = map(+, outward, bath.represented_inward),
        )
        return merge(report, (; boundary_heat))
    end
end
