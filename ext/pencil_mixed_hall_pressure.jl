struct _MixedPencilThermalWork{D,T,R}
    faces::NTuple{2,T}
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

_mixed_pencil_thermal_workspace(op, ::Nothing) = nothing
function _mixed_pencil_thermal_workspace(op::DistributedMixedShockOperators{D}, faces::Tuple) where {D}
    field() = HybridPlasmaPIC.distributed_field(op)
    return _MixedPencilThermalWork(faces, field(), ntuple(_ -> field(), 4), ntuple(_ -> field(), D), field())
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
    power, pressure_work, lower, upper = _pencil_exact_sum(
        op.comm, _MIXED_PENCIL_ADVANCE, "owned electron pressure rate and work", "global electron pressure work",
        (z, z, z, z), (a, b) -> map(+, a, b),
    ) do
        gamma = exact(physics.closure.γ)
        gamma_minus_one = gamma - 1
        area = prod(exact, Base.tail(op.dx))
        enthalpy = area * gamma / gamma_minus_one
        weights = map(exact, op.sbp.H)
        divergence = parent(work.divergence)
        rate_out = parent(out)
        power, pressure_work = z, z
        faces = (z, z)
        for I in CartesianIndices(pressure)
            weight = weights[I[1]]
            volume = area * weight
            qinv = reciprocal[I]
            ue = ntuple(d -> electron(ions[d][I], current[d][I], qinv), Val(D))
            work_row = sum(ue[d] * exact(gradp[d][I]) for d = 1:D)
            rate = HybridPlasmaPIC._open_hall_advective_pressure_rate(
                gamma, gamma_minus_one, divergence[I], work_row,
            )
            if I[1] == 1 || I[1] == op.n[1]
                side, normal = I[1] == 1 ? (1, -1) : (2, 1)
                correction, trace = HybridPlasmaPIC._open_hall_upwind_pressure(
                    gamma, ue[1], pressure[I], work.faces[side], flux[1][I], weight, normal,
                )
                rate += correction
                faces = Base.setindex(faces, faces[side] + enthalpy * trace, side)
            end
            represented = HybridPlasmaPIC._from_exact(T, rate)
            isfinite(represented) ||
                throw(ArgumentError("mixed Hall electron pressure rate exceeds grid range at owned index $I"))
            rate_out[I] = represented
            pressure_work += volume * work_row
            power += volume * exact(represented) / gamma_minus_one
        end
        (power, pressure_work, faces...)
    end
    return (; power, pressure_work, outward_enthalpy = (lower, upper))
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
        delta = final - initial
        ledger = HybridPlasmaPIC._OpenHallThermalLedger(
            delta, work, faces, power - work + sum(faces), delta - power,
        )
        HybridPlasmaPIC._open_hall_thermal_ledger_valid(ledger)
        (energy_before = initial, energy_after = final, ledger = ledger)
    end
end
