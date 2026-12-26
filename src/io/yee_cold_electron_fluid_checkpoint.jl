const _YEE_COLD_ELECTRON_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :integrator_policy,
    :field_phase,
    :config,
    :time,
    :step,
    :last_dt,
    :density,
    :momentum,
    :fields,
    :last_impulse,
    :history,
)
const _YEE_FLUID_ION_CHECKPOINT_FIELDS = (_YEE_COLD_ELECTRON_CHECKPOINT_FIELDS..., :ions)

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
    _barotropic_electrons(model) &&
        (config = merge(config, (pressure_coefficient = model.pressure_coefficient,)))
    _adiabatic_electrons(model) &&
        (config = merge(config, (adiabatic_index = model.adiabatic_index,)))
    tensor, heat = model._tensor, model._conduction
    if tensor !== nothing
        closure = if heat === nothing
            :zero_heat_flux
        elseif _yee_field_aligned_heat(heat)
            :periodic_field_aligned_temperature_tensor_gradient
        else
            :periodic_temperature_tensor_gradient
        end
        config = merge(config, (tensor_closure = closure,))
        relaxation = tensor.pressure_relaxation
        if !_yee_ten_moment_relaxation_inactive(relaxation)
            config = merge(
                config,
                _yee_ten_moment_relaxation_setting(relaxation),
                (tensor_source_policy = _yee_ten_moment_source_policy(relaxation),),
            )
        end
    end
    heat === nothing || (config = merge(config, (electron_conductivity = heat.coefficient,)))
    if heat !== nothing && heat.flux_cap !== nothing
        config = merge(
            config,
            (electron_heat_flux_cap = heat.flux_cap, tensor_heat_limiter = :frobenius_face_v1),
        )
    end
    if heat !== nothing && heat.saturation !== nothing
        config = merge(
            config,
            (
                electron_heat_flux_limit = heat.saturation,
                scalar_heat_limiter = :harmonic_hot_donor_v1,
            ),
        )
    end
    ions = model._ions
    ions === nothing && return config
    return merge(config, (ion_cloud_width = ions.shape.half_width, species = ions.binding))
end

_yee_tensor_checkpoint_receipt(tensor) =
    _yee_ten_moment_relaxation_inactive(tensor.pressure_relaxation) ? :tensor_rotation_storage :
    :tensor_source_storage

function _electron_fluid_checkpoint_policy(model)
    tensor = model._tensor
    if tensor !== nothing
        heat = model._conduction
        if heat !== nothing && heat.flux_cap !== nothing
            return model._ions === nothing ? (14, :periodic_limited_heat_ten_moment_yee_v14) :
                   (14, :periodic_cloud_limited_heat_ten_moment_ions_v14)
        end
        relaxation = tensor.pressure_relaxation
        if relaxation isa _YeeTenMomentCombinedRelaxation
            return model._ions === nothing ? (13, :periodic_combined_relaxing_ten_moment_yee_v13) :
                   (13, :periodic_cloud_combined_relaxing_ten_moment_ions_v13)
        end
        if relaxation isa _YeeTenMomentGyrotropization{<:NamedTuple}
            return model._ions === nothing ?
                   (12, :periodic_state_gyrotropizing_ten_moment_yee_v12) :
                   (12, :periodic_cloud_state_gyrotropizing_ten_moment_ions_v12)
        end
        if relaxation isa _YeeTenMomentGyrotropization
            return model._ions === nothing ? (11, :periodic_gyrotropizing_ten_moment_yee_v11) :
                   (11, :periodic_cloud_gyrotropizing_ten_moment_ions_v11)
        end
        if tensor.source_inputs !== nothing
            return model._ions === nothing ? (10, :periodic_state_relaxing_ten_moment_yee_v10) :
                   (10, :periodic_cloud_state_relaxing_ten_moment_ions_v10)
        end
        if model._conduction !== nothing
            if _yee_field_aligned_heat(model._conduction)
                return model._ions === nothing ? (9, :periodic_aligned_heat_ten_moment_yee_v9) :
                       (9, :periodic_cloud_aligned_heat_ten_moment_ions_v9)
            end
            return model._ions === nothing ? (8, :periodic_conducting_ten_moment_yee_v8) :
                   (8, :periodic_cloud_conducting_ten_moment_ions_v8)
        end
        if !_yee_ten_moment_relaxation_inactive(tensor.pressure_relaxation)
            return model._ions === nothing ? (7, :periodic_relaxing_ten_moment_yee_v7) :
                   (7, :periodic_cloud_relaxing_ten_moment_ions_v7)
        end
        return model._ions === nothing ? (6, :periodic_ten_moment_yee_v6) :
               (6, :periodic_cloud_ten_moment_ions_v6)
    end
    heat = model._conduction
    if heat !== nothing && _yee_field_aligned_heat(heat)
        if heat.saturation !== nothing
            return model._ions === nothing ? (17, :periodic_saturated_aligned_euler_v17) :
                   (17, :periodic_cloud_saturated_aligned_euler_ions_v17)
        end
        return model._ions === nothing ? (16, :periodic_aligned_euler_v16) :
               (16, :periodic_cloud_aligned_euler_ions_v16)
    end
    if heat !== nothing && heat.saturation !== nothing
        return model._ions === nothing ? (15, :periodic_saturated_conducting_euler_v15) :
               (15, :periodic_cloud_saturated_conducting_euler_ions_v15)
    end
    if heat !== nothing
        return model._ions === nothing ? (5, :periodic_conducting_euler_v5) :
               (5, :periodic_cloud_conducting_euler_ions_v5)
    end
    if _adiabatic_electrons(model)
        return model._ions === nothing ? (4, :periodic_adiabatic_euler_v4) :
               (4, :periodic_cloud_adiabatic_euler_ions_v4)
    end
    if _barotropic_electrons(model)
        return model._ions === nothing ? (2, :barotropic_rusanov_boris_sourced_yee_v2) :
               (3, :periodic_cloud_barotropic_ions_v3)
    end
    return model._ions === nothing ? (18, :face_donor_boris_sourced_yee_v18) :
           (18, :periodic_cloud_face_donor_cold_ions_v18)
end

# Pressureless runs before schema 18 chose each donor from its own nodal velocity.
const _YEE_RETIRED_NODAL_DONOR_POLICIES =
    (:conservative_donor_boris_sourced_yee_v1, :periodic_cloud_cold_ions_v3)

function _cold_checkpoint_locked(model::YeeColdElectronFluid)
    _cold_storage(model)
    schema, policy = _electron_fluid_checkpoint_policy(model)
    data = (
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
    _adiabatic_electrons(model) && (data = merge(data, (internal_energy = model.internal_energy,)))
    tensor = model._tensor
    if tensor !== nothing
        key = _yee_tensor_checkpoint_receipt(tensor)
        receipt = NamedTuple{(key,)}((tensor.source_storage[],))
        data = merge(data, (pressure_tensor = tensor.pressure,), receipt)
        if tensor.source_inputs !== nothing
            data = merge(
                data,
                (tensor_source_inputs = _yee_ten_moment_completed_inputs(tensor, model.step[]),),
            )
        end
    end
    heat = model._conduction
    if heat !== nothing
        data = merge(data, (conduction = (before = heat.before, history = heat.history[]),))
    end
    ions = model._ions
    ions === nothing && return data
    return merge(
        data,
        (
            ions = (
                species = [_checkpoint_particle_state(ps) for ps in ions.species],
                history = ions.history[],
            ),
        ),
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
    all(isfinite, work) && work.transport_loss >= 0 || throw(
        ArgumentError(
            "cold-electron checkpoint work must be finite with nonnegative transport loss",
        ),
    )
    work.kinetic_change ==
    work.lorentz_work + work.kick_storage - work.transport_loss + work.transport_storage ||
        throw(ArgumentError("cold-electron checkpoint kinetic work ledger does not close"))
    return nothing
end

function _cold_validate_work(work::_YeeBarotropicElectronWork)
    all(isfinite, work) &&
        work.kinetic_change + work.internal_change ==
        work.lorentz_work + work.kick_storage + work.transport_work + work.transport_storage ||
        throw(ArgumentError("warm electron checkpoint fluid work ledger does not close"))
    return nothing
end

_electron_fluid_validate_transport_history(::_YeeColdElectronHistory) = nothing
function _electron_fluid_validate_transport_history(history::_YeeWarmElectronHistory)
    isfinite(history.initial_internal) && history.initial_internal > 0 ||
        throw(ArgumentError("warm electron checkpoint internal energy must be positive"))
    if history isa _YeeAdiabaticElectronHistory
        iszero(history.last.transport_work) && iszero(history.cumulative.transport_work) || throw(
            ArgumentError(
                "periodic adiabatic electron checkpoint cannot have net ideal transport work",
            ),
        )
    end
    return nothing
end

_electron_fluid_check_transport_loss(history::_YeeColdElectronHistory) =
    history.last.transport_loss <= history.cumulative.transport_loss
_electron_fluid_check_transport_loss(::_YeeWarmElectronHistory) = true

function _cold_validate_history(saved, model, fields, ion_charge, internal)
    history = saved.history
    all(
        x -> isfinite(x) && x >= 0,
        (
            history.initial_kinetic,
            history.initial_field,
            history.continuity_error,
            history.gauss_error,
            history.longitudinal_ampere_error,
        ),
    ) && iszero(history.initial_charge) ||
        throw(ArgumentError("invalid cold-electron checkpoint history scales"))
    _cold_validate_work(history.last)
    _cold_validate_work(history.cumulative)
    _electron_fluid_validate_transport_history(history)
    thermal = _electron_fluid_live_internal(model, saved.density, internal, history)

    kinetic = _cold_total_kinetic(model, saved.density, saved.momentum)
    field = _cold_total_field(model, fields)
    charge, gauss = _cold_charge_balance(model, saved.density, fields.E[1], ion_charge)
    volume = only(model.g.n) * _exact_rational(only(model.g.dx))
    kinetic == history.initial_kinetic + history.cumulative.kinetic_change &&
        field == history.initial_field + history.cumulative.field_change &&
        charge == history.initial_charge + history.cumulative.charge_change &&
        gauss == history.gauss_error &&
        abs(charge) <= volume * gauss &&
        abs(history.last.charge_change) <= volume * history.continuity_error &&
        _electron_fluid_check_transport_loss(history) ||
        throw(ArgumentError("cold-electron checkpoint history does not match physical state"))

    if iszero(saved.step)
        all(iszero, history.last) &&
            all(iszero, history.cumulative) &&
            iszero(history.continuity_error) &&
            iszero(history.longitudinal_ampere_error) &&
            all(a -> all(iszero, a), saved.last_impulse) ||
            throw(ArgumentError("unstepped cold-electron checkpoint must have zero source history"))
        ex = similar(fields.E[1])
        primitive = Vector{_YeeColdElectronQ}(undef, length(ex))
        _cold_initial_electric!(ex, model, saved.density, primitive, ion_charge)
        isequal(ex, fields.E[1]) || throw(
            ArgumentError(
                "unstepped cold-electron checkpoint must match the periodic Gauss bootstrap",
            ),
        )
    elseif saved.step == 1
        history.last == history.cumulative || throw(
            ArgumentError(
                "cold-electron checkpoint first-step source history must equal its total",
            ),
        )
    end
    # In 1D Faraday leaves Bx unchanged. Both endpoints of the last step
    # and the initial state include its energy even without an opening record.
    guide = volume * (_exact_rational(model.c) * _exact_rational(first(fields.B[1])))^2 / 2
    history.initial_field >= guide && field - history.last.field_change >= guide ||
        throw(ArgumentError("electron-fluid field history falls below longitudinal B energy"))
    kinetic >= history.last.kinetic_change ||
        throw(ArgumentError("electron-fluid history implies negative preceding kinetic energy"))
    thermal === nothing ||
        thermal > history.last.internal_change ||
        throw(ArgumentError("electron-fluid history requires positive preceding internal energy"))
    return nothing
end

function _yee_fluid_check_saved_ions(saved, model::YeeColdElectronFluid{T}) where {T}
    ions = model._ions
    ions === nothing && return nothing
    record = saved.ions
    _validate_checkpoint_container(record, (:species, :history))
    keys(record) == (:species, :history) &&
        record.species isa Vector &&
        length(record.species) == length(ions.binding) ||
        throw(ArgumentError("checkpoint mobile ion inventory differs"))
    populations = [_checkpoint_species(ps, Val(1), T) for ps in record.species]
    _validate_yee_fluid_ions(populations, model.g)
    isequal(_yee_fluid_ion_binding(populations), ions.binding) ||
        throw(ArgumentError("checkpoint mobile ion counts, charges and masses must match"))
    history = record.history
    history isa _YeeFluidIonHistory &&
        isfinite(history.initial_kinetic) &&
        history.initial_kinetic >= 0 ||
        throw(ArgumentError("invalid checkpoint mobile ion history"))
    kinetic = _kinetic_energy_rational(populations)
    kinetic == history.initial_kinetic + history.cumulative.kinetic_change ||
        throw(ArgumentError("checkpoint mobile ion energy differs from the saved history"))
    for (work, fluid) in
        zip((history.last, history.cumulative), (saved.history.last, saved.history.cumulative))
        all(isfinite, work) &&
            work.kinetic_change == work.lorentz_work + work.kick_storage &&
            fluid.field_source ==
            work.ion_current_work + work.electron_current_work + work.source_roundoff_work ||
            throw(ArgumentError("checkpoint mobile ion work identity differs"))
        saved.step == 0 &&
            !all(iszero, work) &&
            throw(ArgumentError("unstepped checkpoint mobile ion work must be zero"))
    end
    saved.step == 1 &&
        history.last != history.cumulative &&
        throw(ArgumentError("first mobile ion receipt must equal cumulative work"))
    kinetic >= history.last.kinetic_change ||
        throw(ArgumentError("mobile ion history implies negative preceding kinetic energy"))
    charge =
        _pyee_charge!(zeros(_YeeColdElectronQ, only(model.g.n)), populations, model.g, ions.shape)
    return (; populations, history, charge)
end

function _cold_validate_checkpoint(saved, model::YeeColdElectronFluid{T}) where {T}
    _cold_arithmetic(T)
    expected =
        model._ions === nothing ? _YEE_COLD_ELECTRON_CHECKPOINT_FIELDS :
        _YEE_FLUID_ION_CHECKPOINT_FIELDS
    _adiabatic_electrons(model) && (expected = (expected..., :internal_energy))
    tensor = model._tensor
    if tensor !== nothing
        expected = (expected..., :pressure_tensor, _yee_tensor_checkpoint_receipt(tensor))
        if tensor.source_inputs !== nothing
            expected = (expected..., :tensor_source_inputs)
        end
    end
    work = model._conduction
    work === nothing || (expected = (expected..., :conduction))
    _validate_checkpoint_container(saved, expected)
    schema, policy = _electron_fluid_checkpoint_policy(model)
    saved.integrator_policy in _YEE_RETIRED_NODAL_DONOR_POLICIES && throw(
        ArgumentError(
            "cold-electron checkpoint schema $(saved.schema_version) used the retired nodal " *
            "donor flux; restart from initial data",
        ),
    )
    length(keys(saved)) == length(expected) &&
        saved.integrator === :yee_cold_electron_fluid &&
        saved.schema_version === schema &&
        saved.integrator_policy === policy &&
        saved.field_phase === :synchronized ||
        throw(ArgumentError("unsupported cold-electron checkpoint schema or stage policy"))
    config = _cold_checkpoint_config(model)
    typeof(saved.config) === typeof(config) && isequal(saved.config, config) ||
        throw(ArgumentError("cold-electron checkpoint grid, ion profile or coefficients differ"))

    _validate_checkpoint_clock_state(saved, T)
    saved.last_dt isa T ||
        throw(ArgumentError("cold-electron checkpoint timestep precision differs"))
    _cold_clock_phase(saved.time, saved.step, saved.last_dt)
    _validate_checkpoint_container(saved.fields, (:E, :B))
    length(keys(saved.fields)) == 2 &&
        saved.fields.E isa NTuple{3,Vector{T}} &&
        saved.fields.B isa NTuple{3,Vector{T}} &&
        saved.density isa Vector{T} &&
        saved.momentum isa NTuple{3,Vector{T}} ||
        throw(ArgumentError("cold-electron checkpoint arrays must use the model's CPU precision"))
    fields = YeeFields{1,T}(saved.fields.E, saved.fields.B)
    _cold_fluid_data(saved.density, saved.momentum, only(model.g.n))
    _cold_fields(fields, model.g)
    _yee_validate_impulse(saved.last_impulse, model.g)
    arrays = (saved.density, saved.momentum..., fields.E..., fields.B..., saved.last_impulse...)
    internal = if tensor !== nothing
        pressure = saved.pressure_tensor
        pressure isa NTuple{6,Vector{T}} ||
            throw(ArgumentError("ten-moment checkpoint needs six ordinary pressure vectors"))
        arrays = (arrays..., pressure...)
        receipt = getproperty(saved, _yee_tensor_checkpoint_receipt(tensor))
        receipt isa _YeeTensorSourceReceipt && all(values -> all(isfinite, values), receipt) ||
            throw(
                ArgumentError(
                    "ten-moment checkpoint source storage must use finite exact receipts",
                ),
            )
        if iszero(saved.step)
            all(values -> all(iszero, values), receipt) || throw(
                ArgumentError("ten-moment checkpoint initial source storage must be zero"),
            )
        elseif saved.step == 1
            receipt.last == receipt.cumulative || throw(
                ArgumentError(
                    "ten-moment checkpoint first source receipt must equal cumulative storage",
                ),
            )
        end
        pressure
    elseif _adiabatic_electrons(model)
        saved.internal_energy isa Vector{T} || throw(
            ArgumentError(
                "adiabatic electron checkpoint energy must use the model's CPU precision",
            ),
        )
        arrays = (arrays..., saved.internal_energy)
        saved.internal_energy
    else
        nothing
    end
    inputs = nothing
    if tensor !== nothing && tensor.source_inputs !== nothing
        inputs = saved.tensor_source_inputs
        if !iszero(saved.step)
            inputs isa typeof(tensor.source_inputs) ||
                throw(ArgumentError("ten-moment checkpoint source operands differ from the policy"))
            arrays = (arrays..., _yee_ten_moment_source_arrays(inputs)...)
        end
    end
    heat = if work === nothing
        nothing
    else
        record = saved.conduction
        _validate_checkpoint_container(record, (:before, :history))
        length(keys(record)) == 2 &&
            typeof(record.before) === typeof(work.before) &&
            record.history isa _YeeElectronHeatHistory ||
            throw(ArgumentError("electron conductive checkpoint receipt policy differs"))
        arrays = (arrays..., _yee_heat_arrays(record.before)...)
        record
    end
    saved.history isa _electron_fluid_history_type(model) ||
        throw(ArgumentError("electron-fluid checkpoint history policy differs"))
    ions = _yee_fluid_check_saved_ions(saved, model)
    leaves =
        ions === nothing ? () :
        Tuple(a for ps in ions.populations for a in _yee_fluid_ion_arrays(ps))
    _yee_check_independent_arrays((arrays..., leaves...))
    ion_charge = ions === nothing ? nothing : ions.charge
    _cold_validate_history(saved, model, fields, ion_charge, internal)
    if tensor !== nothing && tensor.source_inputs !== nothing
        _yee_ten_moment_validate_source_inputs(
            model,
            inputs,
            internal,
            saved.density,
            fields,
            saved.last_dt,
            saved.step,
            getproperty(saved, _yee_tensor_checkpoint_receipt(tensor)),
            saved.history,
        )
    end
    heat_sound = if work === nothing
        zero(_YeeColdElectronQ)
    elseif tensor === nothing
        _yee_fluid_validate_heat(
            model,
            work,
            heat.before,
            heat.history,
            saved.density,
            internal,
            saved.last_dt,
            saved.step;
            fields,
        ) do _index, _energy, _coefficient
            nothing
        end
        iszero(saved.step) ? zero(_YeeColdElectronQ) :
        _electron_fluid_sound_squared(
            model,
            saved.density,
            heat.before,
            _exact_rational(model.electron_mass),
        )
    else
        _yee_fluid_validate_heat(
            nothing,
            model,
            work,
            heat.before,
            heat.history,
            saved.density,
            internal,
            saved.last_dt,
            saved.step;
            fields,
            source_storage = getproperty(saved, _yee_tensor_checkpoint_receipt(tensor)),
        )
    end
    if saved.step > 0
        dx = _exact_rational(only(model.g.dx))
        ion_frequency = _yee_fluid_ion_frequency(ions === nothing ? nothing : ions.populations, dx)
        mass = _exact_rational(model.electron_mass)
        sound = _electron_fluid_sound_squared(model, saved.density, internal, mass)
        sound = max(sound, heat_sound)
        _electron_fluid_rest_limit(
            saved.density,
            _exact_rational(saved.last_dt),
            dx,
            _exact_rational(model.c),
            _exact_rational(model.electron_charge),
            mass,
            ion_frequency,
            sound,
        )
    end
    return ions
end

function _validate_checkpoint_state(saved, model::YeeColdElectronFluid)
    _cold_validate_checkpoint(saved, model)
    return nothing
end

function _restore_checkpoint_state!(model::YeeColdElectronFluid, state)
    _cold_acquire(model)
    try
        _cold_storage(model)
        # Validate the detached payload before writing any destination storage.
        # This also supports an in-memory state that references destination arrays.
        saved = deepcopy(state)
        ions = _cold_validate_checkpoint(saved, model)
        copyto!(model.density, saved.density)
        _adiabatic_electrons(model) && copyto!(model.internal_energy, saved.internal_energy)
        tensor = model._tensor
        if tensor !== nothing
            foreach(copyto!, tensor.pressure, saved.pressure_tensor)
            tensor.source_storage[] = getproperty(saved, _yee_tensor_checkpoint_receipt(tensor))
            if tensor.source_inputs !== nothing
                _yee_ten_moment_restore_inputs!(tensor, saved.tensor_source_inputs)
            end
        end
        for c = 1:3
            copyto!(model.momentum[c], saved.momentum[c])
            copyto!(model.last_impulse[c], saved.last_impulse[c])
        end
        _cold_copy_fields!(model.fields, saved.fields)
        model.time[] = saved.time
        model.step[] = saved.step
        model.last_dt[] = saved.last_dt
        model._history[] = saved.history
        ions === nothing || _yee_fluid_publish_ions!(model._ions, ions.history, ions.populations)
        work = model._conduction
        if work !== nothing
            heat = saved.conduction
            _yee_fluid_publish_heat!(work, heat.before, heat.history)
        end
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
Schema 3 does the same for barotropic electrons with mobile ion populations.
Schema 4 keeps adiabatic internal energy and, when configured, mobile ions.
Schema 5 adds active electron conductivity and its exact storage and face-update
history.
Schema 6 stores the six ten-moment pressure components and the rotation storage
receipt. Schema 7 also binds the active isotropization policy and rate and stores
the combined pressure-source receipt. Schema 8 adds periodic tensor heat and
replays the last heat stage and final pressure-source half-kick. Schema 9
binds the field-aligned conductivity policy and replays it with the saved
Yee magnetic field. Schema 10 binds the density-temperature rate and retains
the last opening source operands. It validates both stored trace changes and
the final tensor, using the last heat replay where configured.
Schemas 11 and 12 bind constant and state-dependent magnetic-axis relaxation.
Schema 13 binds both isotropic and magnetic-axis relaxation controls and replays
the same opening and closing source operands. Schema 14 binds the ten-moment
tensor flux cap. Schema 15 keeps the schema-5 payload and binds the scalar
hot-donor saturation factor, whose last limited heat map is replayed on restore.
Schemas 16 and 17 bind the adiabatic field-aligned conductivity law, with
hot-donor saturation in schema 17. Both replay heat with the saved magnetic
field. Schema 18 is the pressureless fluid with one donor velocity per face,
with or without mobile ions. Earlier pressureless files (schema 1, and schema 3
with mobile ions) used another flux and are rejected.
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
            path,
            model,
            _cold_checkpoint_locked(model);
            normalization,
            boundary_desc,
            kwargs...,
        )
    finally
        _cold_release(model)
    end
end

function load_archive!(model::YeeColdElectronFluid, path::AbstractString)
    return _restore_checkpoint_state!(model, load_run(path).state)
end
