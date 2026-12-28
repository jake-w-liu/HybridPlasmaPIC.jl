const _CH_THERMAL_HISTORY_KEYS = (
    :opening_time,
    :opening_B,
    :opening_pressure,
    :frozen_density,
    :frozen_velocity,
    :adiabatic,
    :conduction,
)

function _cht_host_history(st)
    st.step == 0 && return nothing
    thermal = st.thermal::_CHThermal
    phase = thermal.accepted
    return (
        opening_time = thermal.opening_time,
        opening_B = map(Array, phase.opening_B),
        opening_pressure = Array(phase.opening_pressure),
        frozen_density = Array(phase.frozen_density),
        frozen_velocity = map(Array, phase.frozen_velocity),
        adiabatic = Array(phase.adiabatic),
        conduction = Array(phase.conduction),
    )
end

function _cht_admit_history(s, st, arrays)
    history = s.latest_thermal
    if s.step == 0
        history === nothing ||
            throw(ArgumentError("CUDA hybrid initial phase has no thermal work history"))
        return nothing
    end
    _ch_keys(history, _CH_THERMAL_HISTORY_KEYS)
    opening = history.opening_time
    opening isa Float64 &&
        isfinite(opening) &&
        0 <= opening < s.time &&
        _ch_rk4_opening(opening, s.step, s.configuration.NB) ||
        throw(ArgumentError("CUDA hybrid thermal opening clock is invalid"))
    _ch_fixed_step(s.last_dt, s.configuration.NB)
    time, count = _CH._validated_step_clock(opening, s.step - 1, s.last_dt)
    isequal(time, s.time) && count == s.step ||
        throw(ArgumentError("CUDA hybrid thermal opening clock and accepted interval differ"))
    for name in (:opening_B, :frozen_velocity)
        getproperty(history, name) isa NTuple{3,Vector{Float64}} ||
            throw(ArgumentError("CUDA hybrid thermal history requires three ordinary host vectors"))
    end
    physical = (
        history.opening_B...,
        history.opening_pressure,
        history.frozen_density,
        history.frozen_velocity...,
        history.adiabatic,
        history.conduction,
    )
    foreach(a -> _ch_host_vector(a, Float64, st.g.n[1]), physical)
    _ch_host_supported(physical)
    all(>=(st.model.nfloor), history.frozen_density) && all(>=(0), history.opening_pressure) ||
        throw(ArgumentError("CUDA hybrid thermal opening pressure or frozen density is invalid"))
    isequal(history.opening_B[1], s.fields.B[1]) ||
        throw(ArgumentError("CUDA hybrid thermal history does not retain the axial field"))
    append!(arrays, physical)
    return nothing
end

function _cht_replay_stages!(st, history, fields, h)
    phase, trial = st.thermal.candidate, st.candidate
    copyto!(phase.frozen_density, history.frozen_density)
    foreach(copyto!, phase.frozen_velocity, history.frozen_velocity)
    foreach(copyto!, trial.B, history.opening_B)
    copyto!(trial.pe, history.opening_pressure)
    _cht_evolve!(st, trial.B, trial.pe, phase, h)
    _ch_launch!(
        st,
        "CUDA hybrid latest field, pressure or thermal work stages do not replay",
        _cye_replay_fields!,
        length(fields.n),
        (trial.B..., trial.pe, phase.adiabatic, phase.conduction),
        (fields.B..., fields.pe, history.adiabatic, history.conduction),
    )
    return nothing
end

function _cht_replay!(st, s, fields)
    count, w = st.g.n[1], st.work
    _cht_pressure_prepare!(st, fields.pe, w.gradp, w.ninv, fields.n)
    isequal(Array(w.gradp[1]), s.fields.gradp[1]) && isequal(Array(w.ninv), s.fields.ninv) || throw(
        ArgumentError(
            "CUDA hybrid thermal pressure gradient or density reciprocal does not replay",
        ),
    )
    _ch_constitutive!(st, w.E, w.J, fields.B, fields.ui, w.gradp, w.ninv)
    _ch_launch!(
        st,
        "thermal endpoint Ohm/current replay",
        _ch_same_ohm_fields!,
        count,
        w.E,
        w.J,
        fields.E,
        fields.J,
    )
    _cht_check_direction!(st, fields.B)
    history = s.latest_thermal
    history === nothing && return nothing
    phase = _CHThermalPhase(
        map(_ch_device_vector, history.opening_B),
        _ch_device_vector(history.opening_pressure),
        _ch_device_vector(history.frozen_density),
        map(_ch_device_vector, history.frozen_velocity),
        _ch_device_vector(history.adiabatic),
        _ch_device_vector(history.conduction),
    )
    _cht_replay_stages!(st, phase, fields, s.last_dt)
    return phase, history.opening_time
end

function _cht_host_energy(s)
    Q = _CH._exact_rational
    scale = Q(s.configuration.dx[1]) / (Q(s.configuration.thermal.gamma) - 1)
    current = scale * _CH._exact_float_sum(s.fields.pe)
    history = s.latest_thermal
    if history === nothing
        opening = current
        adiabatic = conduction = zero(current)
    else
        opening = scale * _CH._exact_float_sum(history.opening_pressure)
        adiabatic = scale * _CH._exact_float_sum(history.adiabatic)
        conduction = scale * _CH._exact_float_sum(history.conduction)
    end
    return (
        represented_electron_internal = _CH._from_exact(Float64, current),
        represented_electron_internal_exact = current,
        thermal_work = (
            opening_time = history === nothing ? s.time : history.opening_time,
            electron_internal_change_exact = current - opening,
            adiabatic_exact = adiabatic,
            conduction_materialization_exact = conduction,
            pressure_update_materialization_exact = current - opening - adiabatic - conduction,
        ),
    )
end
