const _YEE_COLD_ELECTRON_CHECKPOINT_FIELDS = (
    :integrator, :schema_version, :integrator_policy, :field_phase, :config,
    :time, :step, :last_dt, :density, :momentum, :fields, :last_impulse, :history,
)

function _cold_checkpoint_config(model::YeeColdElectronFluid{T}) where {T}
    config = (
        T = T,
        ncell = model.g.n,
        L = model.g.L,
        dx = model.g.dx,
        periodic = model.g.periodic,
        c = model.c,
        ion_charge = model.ion_charge,
        electron_mass = model.electron_mass,
        electron_charge = model.electron_charge,
        mean_electric_x = model.mean_electric_x,
    )
    _barotropic_electrons(model) || return config
    return merge(config, (pressure_coefficient = model.pressure_coefficient,))
end

_electron_fluid_checkpoint_policy(model) = _barotropic_electrons(model) ?
    (2, :barotropic_rusanov_boris_sourced_yee_v2) :
    (1, :conservative_donor_boris_sourced_yee_v1)

function _cold_checkpoint_locked(model::YeeColdElectronFluid)
    _cold_storage(model)
    schema, policy = _electron_fluid_checkpoint_policy(model)
    return (
        integrator = :yee_cold_electron_fluid,
        schema_version = schema,
        integrator_policy = policy,
        field_phase = :synchronized,
        config = _cold_checkpoint_config(model),
        time = model.time[],
        step = model.step[],
        last_dt = model.last_dt[],
        density = model.density,
        momentum = model.momentum,
        fields = (E = model.fields.E, B = model.fields.B),
        last_impulse = model.last_impulse,
        history = _cold_history(model),
    )
end

function _checkpoint_state(model::YeeColdElectronFluid)
    _cold_acquire(model)
    try
        return deepcopy(_cold_checkpoint_locked(model))
    finally
        _cold_release(model)
    end
end

function _cold_validate_work(work::_YeeColdElectronWork)
    all(isfinite, work) && work.transport_loss >= 0 ||
        throw(ArgumentError("cold-electron checkpoint work must be finite with nonnegative transport loss"))
    work.kinetic_change ==
        work.lorentz_work + work.kick_storage - work.transport_loss + work.transport_storage ||
        throw(ArgumentError("cold-electron checkpoint kinetic work ledger does not close"))
    return nothing
end

function _cold_validate_work(work::_YeeBarotropicElectronWork)
    all(isfinite, work) &&
        work.kinetic_change + work.internal_change ==
        work.lorentz_work + work.kick_storage + work.transport_work + work.transport_storage ||
        throw(ArgumentError("barotropic electron checkpoint fluid work ledger does not close"))
    return nothing
end

_electron_fluid_validate_transport_history(::_YeeColdElectronHistory) = nothing
function _electron_fluid_validate_transport_history(history::_YeeBarotropicElectronHistory)
    isfinite(history.initial_internal) && history.initial_internal > 0 ||
        throw(ArgumentError("barotropic electron checkpoint internal energy must be positive"))
    return nothing
end

_electron_fluid_check_transport_loss(history::_YeeColdElectronHistory) =
    history.last.transport_loss <= history.cumulative.transport_loss
_electron_fluid_check_transport_loss(::_YeeBarotropicElectronHistory) = true

function _cold_validate_history(saved, model, fields)
    history = saved.history
    expected = _barotropic_electrons(model) ? _YeeBarotropicElectronHistory : _YeeColdElectronHistory
    history isa expected || throw(ArgumentError("electron-fluid checkpoint history policy differs"))
    all(x -> isfinite(x) && x >= 0, (
        history.initial_kinetic, history.initial_field, history.continuity_error,
        history.gauss_error, history.longitudinal_ampere_error,
    )) && iszero(history.initial_charge) ||
        throw(ArgumentError("invalid cold-electron checkpoint history scales"))
    _cold_validate_work(history.last)
    _cold_validate_work(history.cumulative)
    _electron_fluid_validate_transport_history(history)
    _barotropic_live_internal(model, saved.density, history)

    kinetic = _cold_total_kinetic(model, saved.density, saved.momentum)
    field = _cold_total_field(model, fields)
    charge = _cold_total_charge(model, saved.density)
    gauss = _cold_gauss_error(model, saved.density, fields.E[1])
    volume = only(model.g.n) * _exact_rational(only(model.g.dx))
    kinetic == history.initial_kinetic + history.cumulative.kinetic_change &&
        field == history.initial_field + history.cumulative.field_change &&
        charge == history.initial_charge + history.cumulative.charge_change &&
        gauss == history.gauss_error && abs(charge) <= volume * gauss &&
        abs(history.last.charge_change) <= volume * history.continuity_error &&
        _electron_fluid_check_transport_loss(history) ||
        throw(ArgumentError("cold-electron checkpoint history does not match physical state"))

    if iszero(saved.step)
        all(iszero, history.last) && all(iszero, history.cumulative) &&
            iszero(history.continuity_error) && iszero(history.longitudinal_ampere_error) &&
            all(a -> all(iszero, a), saved.last_impulse) ||
            throw(ArgumentError("unstepped cold-electron checkpoint must have zero source history"))
        ex = similar(fields.E[1])
        primitive = Vector{_YeeColdElectronQ}(undef, length(ex))
        _cold_initial_electric!(ex, model, saved.density, primitive)
        isequal(ex, fields.E[1]) ||
            throw(ArgumentError("unstepped cold-electron checkpoint must match the periodic Gauss bootstrap"))
    elseif saved.step == 1
        history.last == history.cumulative ||
            throw(ArgumentError("cold-electron checkpoint first-step source history must equal its total"))
    end
    return nothing
end

function _validate_checkpoint_state(saved, model::YeeColdElectronFluid{T}) where {T}
    _cold_arithmetic(T)
    _validate_checkpoint_container(saved, _YEE_COLD_ELECTRON_CHECKPOINT_FIELDS)
    schema, policy = _electron_fluid_checkpoint_policy(model)
    length(keys(saved)) == length(_YEE_COLD_ELECTRON_CHECKPOINT_FIELDS) &&
        saved.integrator === :yee_cold_electron_fluid && saved.schema_version === schema &&
        saved.integrator_policy === policy &&
        saved.field_phase === :synchronized ||
        throw(ArgumentError("unsupported cold-electron checkpoint schema or stage policy"))
    config = _cold_checkpoint_config(model)
    typeof(saved.config) === typeof(config) && isequal(saved.config, config) ||
        throw(ArgumentError("cold-electron checkpoint grid, ion profile or coefficients differ"))

    _validate_checkpoint_clock_state(saved, T)
    saved.last_dt isa T ||
        throw(ArgumentError("cold-electron checkpoint timestep precision differs"))
    if iszero(saved.step)
        isequal(saved.last_dt, zero(T)) && isequal(saved.time, zero(T)) ||
            throw(ArgumentError("unstepped cold-electron checkpoint must start at zero time"))
    else
        _require_finite_positive_real("checkpoint timestep", saved.last_dt, T)
        isequal(saved.time, _fixed_step_replayed_time(saved.last_dt, saved.step)) ||
            throw(ArgumentError("cold-electron checkpoint clock differs from its fixed-step history"))
    end
    _validate_checkpoint_container(saved.fields, (:E, :B))
    length(keys(saved.fields)) == 2 && saved.fields.E isa NTuple{3,Vector{T}} &&
        saved.fields.B isa NTuple{3,Vector{T}} &&
        saved.density isa Vector{T} && saved.momentum isa NTuple{3,Vector{T}} ||
        throw(ArgumentError("cold-electron checkpoint arrays must use the model's CPU precision"))
    fields = YeeFields{1,T}(saved.fields.E, saved.fields.B)
    _cold_fluid_data(saved.density, saved.momentum, only(model.g.n))
    _cold_fields(fields, model.g)
    _yee_validate_impulse(saved.last_impulse, model.g)
    _yee_check_independent_arrays((
        saved.density, saved.momentum..., fields.E..., fields.B..., saved.last_impulse...,
    ))
    if saved.step > 0
        _electron_fluid_rest_limit(
            model, saved.density, _exact_rational(saved.last_dt), _exact_rational(only(model.g.dx)),
            _exact_rational(model.c), _exact_rational(model.electron_charge),
            _exact_rational(model.electron_mass),
        )
    end
    _cold_validate_history(saved, model, fields)
    return nothing
end

function _restore_checkpoint_state!(model::YeeColdElectronFluid, state)
    _cold_acquire(model)
    try
        _cold_storage(model)
        # Validate the detached payload before writing any destination storage.
        # This also supports an in-memory state that references destination arrays.
        saved = deepcopy(state)
        _validate_checkpoint_state(saved, model)
        copyto!(model.density, saved.density)
        for c = 1:3
            copyto!(model.momentum[c], saved.momentum[c])
            copyto!(model.last_impulse[c], saved.last_impulse[c])
        end
        _cold_copy_fields!(model.fields, saved.fields)
        model.time[] = saved.time
        model.step[] = saved.step
        model.last_dt[] = saved.last_dt
        model._history[] = saved.history
        return model
    finally
        _cold_release(model)
    end
end

"""
    save_checkpoint(path, model::YeeColdElectronFluid)
    load_checkpoint!(model::YeeColdElectronFluid, path)

Save or restore an initialized synchronized electron-fluid state, including the
fixed timestep phase, physical fields and conservative source history.
The configured fixed ion profile and geometry must match the destination.
Schema 2 additionally retains the fixed barotropic pressure law and work history.
"""
function save_checkpoint(path::AbstractString, model::YeeColdElectronFluid)
    _cold_acquire(model)
    try
        return _save_checkpoint(path, model, _cold_checkpoint_locked(model))
    finally
        _cold_release(model)
    end
end

function load_checkpoint!(model::YeeColdElectronFluid, path::AbstractString)
    return _restore_checkpoint_state!(model, deserialize(path))
end

"""
    archive_run(path, model::YeeColdElectronFluid; rng_seed, kwargs...)
    load_archive!(model::YeeColdElectronFluid, path)

Store or restore the same cold-electron state in the checksummed run container.
The metadata seed records provenance. This model has no stochastic state.
"""
function archive_run(
    path::AbstractString,
    model::YeeColdElectronFluid;
    normalization::AbstractString = "epsilon0=1;mu0=1/c^2",
    boundary_desc::AbstractString = "periodic",
    kwargs...,
)
    _cold_acquire(model)
    try
        return _archive_run(
            path, model, _cold_checkpoint_locked(model); normalization, boundary_desc, kwargs...,
        )
    finally
        _cold_release(model)
    end
end

function load_archive!(model::YeeColdElectronFluid, path::AbstractString)
    return _restore_checkpoint_state!(model, load_run(path).state)
end
