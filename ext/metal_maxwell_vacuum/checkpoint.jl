const _MVM_CHECKPOINT_KEYS =
    (:integrator, :schema, :configuration, :phase, :time, :step, :fields, :runtime)

function _mvm_checkpoint_record(s, keys_expected; owner = _MVM_CONTEXT)
    s isa NamedTuple && keys(s) == keys_expected ||
        throw(ArgumentError("$owner checkpoint record inventory differs"))
    return nothing
end

function _mvm_checkpoint_schema(cfg)
    _mvm_current_config(cfg) === nothing || return 4
    return _mvm_layer_config(cfg) === nothing ? (_mvm_pec(cfg) ? 2 : 1) : 3
end

function _mvm_validate_host_fields(f, cfg)
    _mvm_checkpoint_record(f, (:E, :B))
    f.E isa NTuple{2,Vector{Float32}} && f.B isa NTuple{2,Vector{Float32}} ||
        throw(ArgumentError("$_MVM_CONTEXT checkpoint requires ordinary transverse CPU vectors"))
    owner = "$_MVM_CONTEXT checkpoint"
    _mes_host_physical(f.E, _mvm_nodes(cfg); owner)
    _mes_host_physical(f.B, only(cfg.n); owner)
    if _mvm_pec(cfg)
        all(a -> _mes_zero(first(a)) && _mes_zero(last(a)), f.E) ||
            throw(ArgumentError("$owner PEC tangential field must be zero at each wall"))
    end
    return (f.E..., f.B...)
end

function _mvm_validate_host_current(impulse, cfg)
    impulse isa NTuple{2,Vector{Float32}} || throw(
        ArgumentError("$_MVM_CONTEXT checkpoint requires ordinary transverse current vectors"),
    )
    owner = "$_MVM_CONTEXT checkpoint current"
    _mes_host_physical(impulse, _mvm_nodes(cfg); owner)
    all(a -> _mes_zero(first(a)) && _mes_zero(last(a)), impulse) ||
        throw(ArgumentError("$owner impulse must vanish at PEC nodes"))
    return impulse
end

function _MES._validate_checkpoint_state(s, st::_ResidentMetalVacuum)
    cfg = st.configuration
    layered = _mvm_layer_config(cfg) !== nothing
    driven = _mvm_current_config(cfg) !== nothing
    _mvm_checkpoint_record(
        s,
        layered ? (_MVM_CHECKPOINT_KEYS..., :layer_state) : _MVM_CHECKPOINT_KEYS,
    )
    s.integrator === :metal_maxwell_vacuum_d1 &&
        s.schema === _mvm_checkpoint_schema(cfg) &&
        s.phase === :synchronized_integer ||
        throw(ArgumentError("$_MVM_CONTEXT checkpoint family, schema or phase differs"))
    typeof(s.configuration) === typeof(cfg) && isequal(s.configuration, cfg) ||
        throw(ArgumentError("$_MVM_CONTEXT checkpoint fixed configuration differs"))
    _MES._validate_checkpoint_clock_state(s, Float32)
    isequal(s.time, _MES._fixed_step_replayed_time(cfg.dt, s.step)) ||
        throw(ArgumentError("$_MVM_CONTEXT checkpoint clock differs from its fixed step history"))
    _mvm_checkpoint_record(s.runtime, (:julia, :metal, :device))
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("$_MVM_CONTEXT checkpoint requires runtime provenance strings"))
    arrays = _mvm_validate_host_fields(s.fields, cfg)
    if layered
        layer = s.layer_state
        _mvm_checkpoint_record(layer, driven ? (:opening, :phase, :impulse) : (:opening, :phase))
        arrays = (arrays..., _mvm_validate_host_fields(layer.opening, cfg)...)
        current = _mvm_layer_host_energy(cfg, s.fields)
        opening = _mvm_layer_host_energy(cfg, layer.opening)
        _mvm_validate_layer_phase(layer.phase, s.step, current; opening, driven)
        if driven
            impulse = _mvm_validate_host_current(layer.impulse, cfg)
            arrays = (arrays..., impulse...)
            if iszero(s.step)
                all(a -> all(v -> isequal(v, 0.0f0), a), impulse) || throw(
                    ArgumentError("$_MVM_CONTEXT unadvanced state requires zero current impulse"),
                )
            elseif all(a -> all(_mes_zero, a), impulse)
                iszero(layer.phase.last_source_work) ||
                    throw(ArgumentError("$_MVM_CONTEXT zero impulse requires zero source work"))
            end
        end
        if iszero(s.step)
            isequal(s.fields, layer.opening) || throw(
                ArgumentError("$_MVM_CONTEXT unadvanced conductive fields differ from opening"),
            )
        end
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _MES._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("$_MVM_CONTEXT checkpoint field arrays overlap"))
    end
    return nothing
end

function _mvm_snapshot_locked(st)
    return _mes_batch() do
        version = Base.pkgversion(Metal)
        version isa VersionNumber ||
            throw(ArgumentError("$_MVM_CONTEXT runtime provenance is unavailable"))
        saved = (
            integrator = :metal_maxwell_vacuum_d1,
            schema = _mvm_checkpoint_schema(st.configuration),
            configuration = st.configuration,
            phase = :synchronized_integer,
            time = st.time,
            step = st.step,
            fields = (E = map(Array, st.fields.E), B = map(Array, st.fields.B)),
            runtime = (
                julia = string(VERSION),
                metal = string(version),
                device = string(st.device),
            ),
        )
        if st.layer !== nothing
            _mvm_check_layer_factors(st)
            layer = st.layer
            opening = (E = map(Array, layer.opening.E), B = map(Array, layer.opening.B))
            state = (opening = opening, phase = deepcopy(layer.phase))
            source = st.current
            source === nothing || (state = merge(state, (impulse = map(Array, source.accepted),)))
            saved = merge(saved, (layer_state = state,))
        end
        _MES._validate_checkpoint_state(saved, st)
        return saved
    end
end

"""
    metal_maxwell_vacuum_host_snapshot(st)

Copy the synchronized transverse fields, fixed configuration and clock to
detached CPU arrays. Ordinary stepping leaves the field arrays on Metal.
"""
function _MES.metal_maxwell_vacuum_host_snapshot(st::_ResidentMetalVacuum)
    return _mvm_operation(st) do
        _mvm_snapshot_locked(st)
    end
end

"""
    metal_maxwell_vacuum_host_diagnostics(st)

Report physical and represented-coefficient modified energies and component
means from one explicit host snapshot. Energy integrals are per unit
transverse area.
"""
function _MES.metal_maxwell_vacuum_host_diagnostics(st::_ResidentMetalVacuum)
    s = _MES.metal_maxwell_vacuum_host_snapshot(st)
    Q = _MES._exact_rational
    cfg, fields = s.configuration, s.fields
    n, dx = only(cfg.n), Q(only(cfg.dx))
    electric_square = _MES._field_square_sum_exact(fields.E)
    magnetic_square = _MES._field_square_sum_exact(fields.B)
    electric = dx * electric_square / 2
    magnetic = dx * Q(cfg.c)^2 * magnetic_square / 2
    effective_c2 = Q(cfg.beta) / (2 * Q(cfg.alpha))
    modified = _mvm_modified_energy(electric_square, magnetic_square, fields.E, cfg)
    result = (
        time = s.time,
        step = s.step,
        phase = s.phase,
        electric_energy = electric,
        magnetic_energy = magnetic,
        total_energy = electric + magnetic,
        modified_energy = modified,
        represented_wave_speed_squared = effective_c2,
        electric_mean = map(a -> _MES._exact_float_sum(a) / n, fields.E),
        magnetic_mean = map(a -> _MES._exact_float_sum(a) / n, fields.B),
    )
    z = zero(Rational{BigInt})
    if _mvm_pec(cfg)
        result = merge(result, (outward_poynting_flux = (z, z),))
    end
    if haskey(s, :layer_state)
        receipt = s.layer_state.phase
        layer = merge(
            receipt,
            (
                coefficient_error = deepcopy(st.layer.coefficient_error),
                multiplication_relative_error_bound = deepcopy(st.layer.multiplication_error),
                last_source_work = get(receipt, :last_source_work, z),
                total_source_work = get(receipt, :total_source_work, z),
            ),
        )
        result = merge(result, (conductive_layer = layer,))
    end
    return result
end

function _mvm_modified_energy(E2, B2, transverse, cfg)
    Q = _MES._exact_rational
    alpha, beta = Q(cfg.alpha), Q(cfg.beta)
    n, nodes, dx = only(cfg.n), _mvm_nodes(cfg), Q(only(cfg.dx))
    difference_square = zero(Rational{BigInt})
    for a in transverse, i = 1:n
        difference_square += (Q(a[_mes_next(i, nodes)]) - Q(a[i]))^2
    end
    return dx * (E2 + beta / (2 * alpha) * B2 - alpha * beta * difference_square / 2) / 2
end

function _mvm_restore_layer_locked!(st, saved)
    layer, cfg = st.layer, st.configuration
    restored, previous, phase = _mes_batch() do
        _mvm_check_layer_factors(st)
        n, nodes = only(cfg.n), _mvm_nodes(cfg)
        current, opening = _mvm_fields(n, nodes), _mvm_fields(n, nodes)
        _mes_independent(
            (_mvm_owned(st)..., _mvm_arrays(current)..., _mvm_arrays(opening)...);
            owner = _MVM_CONTEXT,
        )
        foreach(copyto!, _mvm_arrays(current), (saved.fields.E..., saved.fields.B...))
        receipt = saved.layer_state
        foreach(copyto!, _mvm_arrays(opening), (receipt.opening.E..., receipt.opening.B...))
        _mvm_validate_fields!(st, current, "restored conductive fields")
        _mvm_validate_fields!(st, opening, "restored conductive opening fields")
        source = st.current
        impulse = if source === nothing
            nothing
        else
            candidate = source.candidate
            foreach(copyto!, candidate, receipt.impulse)
            _mvm_validate_current!(st, candidate)
            all(a -> all(_mes_zero, a), receipt.impulse) ? nothing : candidate
        end
        if !iszero(saved.step)
            measured = _mvm_layer_transition!(st, opening, st.candidate, impulse)
            for (recorded, replayed) in zip(_mvm_arrays(current), _mvm_arrays(st.candidate))
                _mes_launch!(st, _mes_check_field_phase!, length(recorded), recorded, replayed)
            end
            _mes_ready!(st, "conductive closing fields on replay"; owner = _MVM_CONTEXT)
            all(
                name -> isequal(getproperty(measured, name), getproperty(receipt.phase, name)),
                keys(measured),
            ) ||
                throw(ArgumentError("$_MVM_CONTEXT conductive layer receipt differs on replay"))
        end
        return current, opening, deepcopy(receipt.phase)
    end
    st.fields, st.candidate, layer.opening = restored, st.fields, previous
    layer.phase = phase
    _mvm_publish_current!(st.current)
    st.time, st.step = saved.time, saved.step
    return st
end

function _mvm_restore_locked!(st, saved)
    _MES._validate_checkpoint_state(saved, st)
    st.layer === nothing || return _mvm_restore_layer_locked!(st, saved)
    _mes_batch() do
        foreach(copyto!, _mvm_arrays(st.candidate), (saved.fields.E..., saved.fields.B...))
        _mvm_validate_fields!(st, st.candidate, "restored fields")
    end
    st.fields, st.candidate = st.candidate, st.fields
    st.time, st.step = saved.time, saved.step
    return st
end

function _MES.save_checkpoint(path::AbstractString, st::_ResidentMetalVacuum)
    return _mvm_operation(st) do
        _MES._save_checkpoint(path, st, _mvm_snapshot_locked(st))
    end
end

function _MES.load_checkpoint!(st::_ResidentMetalVacuum, path::AbstractString)
    return _mvm_operation(st) do
        _mvm_restore_locked!(st, Serialization.deserialize(path))
    end
end

function _MES.archive_run(
    path::AbstractString,
    st::_ResidentMetalVacuum;
    normalization::AbstractString = "epsilon0=1, mu0=1/c^2",
    kwargs...,
)
    return _mvm_operation(st) do
        _MES._archive_run(path, st, _mvm_snapshot_locked(st); normalization, kwargs...)
    end
end

function _MES.load_archive!(st::_ResidentMetalVacuum, path::AbstractString)
    return _mvm_operation(st) do
        _mvm_restore_locked!(st, _MES.load_run(path).state)
    end
end
