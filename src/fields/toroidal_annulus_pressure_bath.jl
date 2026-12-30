struct _TAHPressureBath{T}
    number_density::T
    heat_capacity::T
    initial_temperature::T
end

# All pairs of reservoirs share one model type. A type of its own for each pair would compile
# init!, step! and the restart again, while a step looks up a reservoir once for each wall node.
# A wall without a reservoir exchanges no heat.
const _TAHReservoirs{T} = NTuple{2,Union{Nothing,T,Matrix{T},_TAHPressureBath{T}}}

const _TAHPressureBathEnergy = NTuple{2,_CompositeQ}

struct _TAHPressureBathPhase
    opening::_TAHPressureBathEnergy
    energy::_TAHPressureBathEnergy
end

function _tah_pressure_bath(setting, ::Type{T}) where {T}
    keys = (:number_density, :heat_capacity, :initial_temperature)
    length(setting) == length(keys) &&
        all(k -> haskey(setting, k) && getproperty(setting, k) isa Real, keys) || throw(
        ArgumentError(
            "annular pressure bath requires number_density, heat_capacity and initial_temperature",
        ),
    )
    density = _require_finite_positive_real(
        "annular pressure bath number density",
        setting.number_density,
        T,
    )
    capacity = _require_finite_positive_real(
        "annular pressure bath heat capacity",
        setting.heat_capacity,
        T,
    )
    temperature = _tah_reservoir_pressure(setting.initial_temperature, T)
    return _TAHPressureBath(density, capacity, temperature)
end

_tah_pressure_reservoir_config(reservoir) = reservoir
_tah_pressure_reservoir_config(reservoir::_TAHPressureBath) = (
    policy = :finite_pressure_sat_bath_v1,
    number_density = reservoir.number_density,
    heat_capacity = reservoir.heat_capacity,
    initial_temperature = reservoir.initial_temperature,
)

_tah_has_pressure_bath(st) = any(r -> r isa _TAHPressureBath, st.pressure_reservoir)
_tah_bath_energy(::Nothing) = nothing
_tah_bath_energy(phase::_TAHPressureBathPhase) = phase.energy

_tah_initial_face_energy(reservoir) = zero(_CompositeQ)
_tah_initial_face_energy(reservoir::_TAHPressureBath) =
    _exact_rational(reservoir.heat_capacity) * _exact_rational(reservoir.initial_temperature)

function _tah_initial_pressure_bath(reservoirs)
    any(r -> r isa _TAHPressureBath, reservoirs) || return nothing
    energy = map(_tah_initial_face_energy, reservoirs)
    return _TAHPressureBathPhase(energy, energy)
end

function _tah_pressure_bath_close(opening, energy)
    opening === nothing && energy === nothing && return nothing
    opening isa _TAHPressureBathEnergy && energy isa _TAHPressureBathEnergy ||
        throw(ArgumentError("annular pressure bath requires both opening and closing energies"))
    return _TAHPressureBathPhase(opening, energy)
end

_tah_pressure_target(reservoir, energy) = reservoir
_tah_pressure_target(reservoir::_TAHPressureBath, energy) =
    _exact_rational(reservoir.number_density) * _tah_bath_temperature(reservoir, energy)

_tah_bath_temperature(reservoir, energy) = nothing
_tah_bath_temperature(reservoir::_TAHPressureBath, energy) =
    energy / _exact_rational(reservoir.heat_capacity)

_tah_pressure_targets(st, ::Nothing) = st.pressure_reservoir
_tah_pressure_targets(st, energy::_TAHPressureBathEnergy) =
    map(_tah_pressure_target, st.pressure_reservoir, energy)

function _tah_validate_bath_energy(st, energy)
    for (reservoir, value) in zip(st.pressure_reservoir, energy)
        if reservoir isa _TAHPressureBath
            _sce_q_finite(value) && value >= 0 || throw(
                ArgumentError(
                    "annular finite pressure bath has negative or nonfinite trial energy",
                ),
            )
        else
            iszero(value) ||
                throw(ArgumentError("fixed annular pressure reservoir carries bath energy"))
        end
    end
    return energy
end

_tah_bath_stage_energy(st, ::Nothing, report, h, divisor) = nothing

function _tah_bath_stage_energy(st, opening::_TAHPressureBathEnergy, report, h, divisor)
    interval = _exact_rational(h) / divisor
    energy = ntuple(Val(2)) do face
        st.pressure_reservoir[face] isa _TAHPressureBath ?
        opening[face] - interval * report.thermal_controller[face] : opening[face]
    end
    return _tah_validate_bath_energy(st, energy)
end

_tah_bath_rk_energy(st, ::Nothing, h, stages) = nothing

function _tah_bath_rk_energy(st, opening::_TAHPressureBathEnergy, h, stages)
    energy = ntuple(Val(2)) do face
        st.pressure_reservoir[face] isa _TAHPressureBath || return opening[face]
        return opening[face] - _tah_integral(stages, h, r -> r.thermal_controller[face])
    end
    return _tah_validate_bath_energy(st, energy)
end

# On one radial face P = sum(V_i * nu_i * (target_i - pe_i)) / (gamma - 1).
# The stage retains the maximum nu_i but not the individual pressures.
# Compute bounds from the same nodal volumes as the SBP contact. Only a
# finite bath changes its target between stages.
function _tah_face_limits(st, metric, face)
    wall = st.pressure_reservoir[face]
    wall === nothing && return nothing
    i = face == 1 ? 1 : st.mesh.n[1]
    q = _exact_rational
    gamma = q(st.closure.γ)
    volume = sum(@view metric.volumes[i, :]) * st.mesh.n[3]
    scaled = volume / (gamma - 1)
    loss = scaled * q(floatmax(eltype(st.beta[1])))
    gain = if wall isa _TAHPressureBath
        scaled * q(wall.number_density) / q(wall.heat_capacity)
    elseif wall isa Matrix
        sum(metric.volumes[i, j] * q(wall[j, k]) for j in axes(wall, 1), k in axes(wall, 2)) /
        (gamma - 1)
    else
        scaled * q(wall)
    end
    return (; loss, gain, finite = wall isa _TAHPressureBath)
end

function _tah_stage_contact(limits, energy, report)
    for face = 1:2
        bound = limits[face]
        rate, power = report.nu[face], report.thermal_controller[face]
        if bound === nothing || iszero(rate)
            iszero(rate) && iszero(power) ||
                throw(ArgumentError("annular pressure contact requires an active face and inflow"))
        elseif !iszero(power)
            gain = bound.finite ? bound.gain * energy[face] : bound.gain
            -rate * bound.loss <= power <= rate * gain ||
                throw(ArgumentError("annular pressure contact exceeds the face power bound"))
        end
    end
    return nothing
end

function _tah_replay_bath_rk(st, limits, opening, h, stages)
    stages isa NTuple{4,ToroidalAnnulusStageReport} ||
        throw(ArgumentError("annular pressure bath replay requires four stage reports"))
    _tah_stage_contact(limits, opening, stages[1])
    for k = 2:4
        energy = _tah_bath_stage_energy(st, opening, stages[k-1], h, k == 4 ? 1 : 2)
        _tah_stage_contact(limits, energy, stages[k])
    end
    return _tah_bath_rk_energy(st, opening, h, stages)
end

function _tah_pressure_bath_validate(st, metric, phase, count, h, report, controller)
    initial = nothing
    if !_tah_has_pressure_bath(st)
        phase === nothing || throw(ArgumentError("unexpected annular pressure bath history"))
        all(isnothing, st.pressure_reservoir) &&
            !iszero(controller) &&
            throw(ArgumentError("annular thermal work requires a pressure reservoir"))
    else
        phase isa _TAHPressureBathPhase ||
            throw(ArgumentError("annular pressure bath history has invalid storage"))
        _tah_validate_bath_energy(st, phase.opening)
        _tah_validate_bath_energy(st, phase.energy)
        initial = map(_tah_initial_face_energy, st.pressure_reservoir)
        if count <= 1
            phase.opening == initial || throw(
                ArgumentError(
                    "annular pressure bath initial energy differs from its capacity and temperature",
                ),
            )
        end
    end
    opening = phase === nothing ? nothing : phase.opening
    closing = opening
    if count > 0
        limits = ntuple(face -> _tah_face_limits(st, metric, face), 2)
        if st.material === nothing
            closing = _tah_replay_bath_rk(st, limits, opening, h, report.stages)
        else
            half = _tah_material_half_time(h)
            middle = _tah_replay_bath_rk(st, limits, opening, half, report.stages[1])
            closing = _tah_replay_bath_rk(st, limits, middle, half, report.stages[2])
        end
    end
    initial === nothing && return nothing
    phase.energy == closing || throw(
        ArgumentError("annular pressure bath energy differs from recorded thermal contact work"),
    )
    # With no prescribed face, every joule of controller work comes from
    # these finite stores. Replaying only the last interval cannot detect
    # the same shift in its opening and closing energies at zero inflow.
    if all(x -> x === nothing || x isa _TAHPressureBath, st.pressure_reservoir)
        sum(initial) - sum(phase.energy) == controller ||
            throw(ArgumentError("annular pressure bath cumulative contact work differs"))
    end
    return nothing
end
