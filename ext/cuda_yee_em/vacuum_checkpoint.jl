const _CYV_CHECKPOINT_KEYS =
    (:integrator, :schema, :configuration, :phase, :time, :step, :fields, :runtime)
const _CYV_RUNTIME_KEYS = (:julia, :cuda, :device_name, :device_capability)
function _cyv_schema(cfg)
    _cyv_current_config(cfg) === nothing || return 4
    return _cyv_layer_config(cfg) === nothing ? (_cyv_pec(cfg) ? 2 : 1) : 3
end

function _cyv_host_fields(fields, cfg)
    _ch_keys(fields, (:E, :B))
    fields.E isa NTuple{2,Vector{Float64}} && fields.B isa NTuple{2,Vector{Float64}} ||
        throw(ArgumentError("$_CYV_CONTEXT checkpoint requires ordinary transverse CPU vectors"))
    foreach(a -> _ch_host_vector(a, Float64, _cyv_nodes(cfg)), fields.E)
    foreach(a -> _ch_host_vector(a, Float64, only(cfg.n)), fields.B)
    arrays = (fields.E..., fields.B...)
    _ch_host_supported(arrays)
    if _cyv_pec(cfg)
        all(a -> _ch_zero(first(a)) && _ch_zero(last(a)), fields.E) || throw(
            ArgumentError("$_CYV_CONTEXT PEC checkpoint requires stored zero tangential endpoints"),
        )
    end
    return arrays
end

function _cyv_host_current(impulse, cfg)
    impulse isa NTuple{2,Vector{Float64}} || throw(
        ArgumentError("$_CYV_CONTEXT checkpoint requires ordinary transverse current vectors"),
    )
    foreach(a -> _ch_host_vector(a, Float64, _cyv_nodes(cfg)), impulse)
    _ch_host_supported(impulse)
    all(a -> _ch_zero(first(a)) && _ch_zero(last(a)), impulse) ||
        throw(ArgumentError("$_CYV_CONTEXT checkpoint current impulse must vanish at PEC nodes"))
    return impulse
end

function _CH._validate_checkpoint_state(s, st::_ResidentCUDAYeeVacuum)
    cfg = st.configuration
    layered = _cyv_layer_config(cfg) !== nothing
    driven = _cyv_current_config(cfg) !== nothing
    _ch_keys(s, layered ? (_CYV_CHECKPOINT_KEYS..., :layer_state) : _CYV_CHECKPOINT_KEYS)
    s.integrator === :cuda_yee_vacuum_d1 &&
        s.schema === _cyv_schema(cfg) &&
        s.phase === :synchronized_integer ||
        throw(ArgumentError("$_CYV_CONTEXT checkpoint family, schema or phase differs"))
    typeof(s.configuration) === typeof(cfg) && isequal(s.configuration, cfg) ||
        throw(ArgumentError("$_CYV_CONTEXT checkpoint fixed configuration differs"))
    _CH._validate_checkpoint_clock_state(s, Float64)
    isequal(s.time, _CH._fixed_step_replayed_time(cfg.dt, s.step)) ||
        throw(ArgumentError("$_CYV_CONTEXT checkpoint clock differs from its fixed step history"))
    _ch_keys(s.runtime, _CYV_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("$_CYV_CONTEXT checkpoint requires runtime provenance strings"))
    arrays = _cyv_host_fields(s.fields, cfg)
    if layered
        layer = s.layer_state
        _ch_keys(layer, driven ? (:opening, :phase, :impulse) : (:opening, :phase))
        arrays = (arrays..., _cyv_host_fields(layer.opening, cfg)...)
        current = _cyv_layer_host_energy(cfg, s.fields)
        opening = _cyv_layer_host_energy(cfg, layer.opening)
        _cyv_validate_layer_phase(layer.phase, s.step, current; opening, driven)
        if driven
            impulse = _cyv_host_current(layer.impulse, cfg)
            if iszero(s.step)
                all(a -> all(v -> isequal(v, 0.0), a), impulse) || throw(
                    ArgumentError("$_CYV_CONTEXT unadvanced state requires zero current impulse"),
                )
            elseif all(a -> all(_ch_zero, a), impulse)
                iszero(layer.phase.last_source_work) ||
                    throw(ArgumentError("$_CYV_CONTEXT zero impulse requires zero source work"))
            end
            arrays = (arrays..., impulse...)
        end
        if iszero(s.step)
            isequal(s.fields, layer.opening) || throw(
                ArgumentError("$_CYV_CONTEXT unadvanced conductive fields differ from opening"),
            )
        end
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("$_CYV_CONTEXT checkpoint fields overlap"))
    end
    return nothing
end

function _cyv_snapshot_locked(st; for_write = false)
    fields, layer_state = _cyv_scope(st) do
        _cyv_field_values(st, st.fields)
        fields = (E = map(Array, st.fields.E), B = map(Array, st.fields.B))
        layer = st.layer
        layer === nothing && return fields, nothing
        _cyv_check_layer_factors(st)
        opening = (E = map(Array, layer.opening.E), B = map(Array, layer.opening.B))
        state = (opening = opening, phase = deepcopy(layer.phase))
        if st.current !== nothing
            state = merge(state, (impulse = map(Array, st.current.accepted),))
        end
        return fields, state
    end
    version = Base.pkgversion(CUDA)
    version isa VersionNumber ||
        throw(ArgumentError("$_CYV_CONTEXT CUDA version provenance is unavailable"))
    saved = (
        integrator = :cuda_yee_vacuum_d1,
        schema = _cyv_schema(st.configuration),
        configuration = st.configuration,
        phase = :synchronized_integer,
        time = st.time,
        step = st.step,
        fields = fields,
        runtime = (
            julia = string(VERSION),
            cuda = string(version),
            device_name = string(CUDA.name(st.device)),
            device_capability = string(CUDA.capability(st.device)),
        ),
    )
    layer_state === nothing || (saved = merge(saved, (; layer_state)))
    _CH._validate_checkpoint_state(saved, st)
    if for_write && layer_state !== nothing && st.step > 0
        _cyv_scope(st) do
            impulse = st.current === nothing ? nothing : st.current.accepted
            _cyv_replay_layer!(st, st.layer.opening, st.fields, impulse, layer_state)
        end
    end
    return saved
end

function _CH.cuda_yee_em_host_snapshot(st::_ResidentCUDAYeeVacuum)
    return _cyv_operation(st) do
        _cyv_snapshot_locked(st)
    end
end

function _CH.cuda_yee_em_host_diagnostics(st::_ResidentCUDAYeeVacuum)
    s = _CH.cuda_yee_em_host_snapshot(st)
    Q = _CH._exact_rational
    cfg, fields = s.configuration, s.fields
    n, dx = only(cfg.n), Q(only(cfg.dx))
    alpha, beta = Q(cfg.magnetic_factor), Q(cfg.electric_factor)
    electric_square = _CH._field_square_sum_exact(fields.E)
    magnetic_square = _CH._field_square_sum_exact(fields.B)
    electric = dx * electric_square / 2
    magnetic = dx * Q(cfg.c)^2 * magnetic_square / 2
    difference_square = zero(Rational{BigInt})
    pec = _cyv_pec(cfg)
    for a in fields.E, i = 1:n
        j = pec ? i + 1 : _cye_next(i, n)
        difference_square += (Q(a[j]) - Q(a[i]))^2
    end
    effective_c2 = beta / (2 * alpha)
    magnetic_metric = effective_c2 * magnetic_square
    gradient_metric = alpha * beta * difference_square / 2
    modified = dx * (electric_square + magnetic_metric - gradient_metric) / 2
    report = (
        time = s.time,
        step = s.step,
        phase = s.phase,
        electric_energy = electric,
        magnetic_energy = magnetic,
        total_energy = electric + magnetic,
        modified_energy = modified,
        represented_wave_speed_squared = effective_c2,
        electric_mean = map(a -> _CH._exact_float_sum(a) / n, fields.E),
        magnetic_mean = map(a -> _CH._exact_float_sum(a) / n, fields.B),
    )
    # Tangential E is stored zero at both PEC faces. The cell-averaged
    # electric mean above is the trapezoid rule with those zero endpoints.
    z = zero(Rational{BigInt})
    report = pec ? merge(report, (outward_poynting_flux = (z, z),)) : report
    if haskey(s, :layer_state)
        phase = s.layer_state.phase
        layer = merge(
            phase,
            (
                last_loss = sum(phase.last_losses),
                coefficient_error = st.layer.coefficient_error,
                multiplication_relative_error_bound = st.layer.multiplication_error,
                last_source_work = get(phase, :last_source_work, z),
                total_source_work = get(phase, :total_source_work, z),
            ),
        )
        report = merge(report, (conductive_layer = layer,))
    end
    return report
end

function _cyv_replay_layer!(st, opening, current, impulse, receipt)
    if impulse !== nothing && all(a -> all(_ch_zero, a), receipt.impulse)
        impulse = nothing
    end
    measured = _cyv_layer_transition!(st, opening, st.candidate, impulse)
    _ch_launch!(
        st,
        "conductive layer closing fields on replay",
        _cyv_layer_check_fields!,
        _cyv_nodes(st.configuration),
        _cyv_arrays(current),
        _cyv_arrays(st.candidate),
    )
    all(
        name -> isequal(getproperty(measured, name), getproperty(receipt.phase, name)),
        keys(measured),
    ) || throw(ArgumentError("$_CYV_CONTEXT conductive layer receipt differs on replay"))
    return nothing
end

function _cyv_restore_layer_locked!(st, saved)
    layer, cfg = st.layer, st.configuration
    current, opening, phase = _cyv_scope(st) do
        _cyv_check_layer_factors(st)
        n, nodes = only(cfg.n), _cyv_nodes(cfg)
        current, opening = _cyv_fields(n, nodes), _cyv_fields(n, nodes)
        _ch_independent((_cyv_owned(st)..., _cyv_arrays(current)..., _cyv_arrays(opening)...))
        foreach(copyto!, _cyv_arrays(current), (saved.fields.E..., saved.fields.B...))
        receipt = saved.layer_state
        foreach(copyto!, _cyv_arrays(opening), (receipt.opening.E..., receipt.opening.B...))
        _cyv_field_values(st, current)
        _cyv_field_values(st, opening)
        impulse = if st.current === nothing
            nothing
        else
            candidate = st.current.candidate
            foreach(copyto!, candidate, receipt.impulse)
            _cyv_validate_current(st, candidate)
            candidate
        end
        if !iszero(saved.step)
            _cyv_replay_layer!(st, opening, current, impulse, receipt)
        end
        return current, opening, deepcopy(receipt.phase)
    end
    st.fields, st.candidate, layer.opening = current, st.fields, opening
    layer.phase = phase
    _cyv_publish_current!(st.current)
    st.time, st.step = saved.time, saved.step
    return st
end

function _cyv_restore_locked!(st, saved)
    _CH._validate_checkpoint_state(saved, st)
    st.layer === nothing || return _cyv_restore_layer_locked!(st, saved)
    _cyv_scope(st) do
        foreach(copyto!, _cyv_arrays(st.candidate), (saved.fields.E..., saved.fields.B...))
        _cyv_field_values(st, st.candidate)
    end
    st.fields, st.candidate = st.candidate, st.fields
    st.time, st.step = saved.time, saved.step
    return st
end

function _CH.save_checkpoint(path::AbstractString, st::_ResidentCUDAYeeVacuum)
    return _cyv_operation(st) do
        _CH._save_checkpoint(path, st, _cyv_snapshot_locked(st; for_write = true))
    end
end

function _CH.load_checkpoint!(st::_ResidentCUDAYeeVacuum, path::AbstractString)
    return _cyv_operation(st) do
        _cyv_restore_locked!(st, Serialization.deserialize(path))
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDAYeeVacuum;
    normalization::AbstractString = "epsilon0=1, mu0=1/c^2",
    boundary_desc::AbstractString = st.current !== nothing ?
                                    "stationary PEC with conductive layer and transverse current" :
                                    st.layer !== nothing ? "stationary PEC with conductive layer" :
                                    _cyv_pec(st.configuration) ? "stationary PEC" : "periodic",
    kwargs...,
)
    return _cyv_operation(st) do
        _CH._archive_run(
            path,
            st,
            _cyv_snapshot_locked(st; for_write = true);
            normalization,
            boundary_desc,
            kwargs...,
        )
    end
end

function _CH.load_archive!(st::_ResidentCUDAYeeVacuum, path::AbstractString)
    return _cyv_operation(st) do
        _cyv_restore_locked!(st, _CH.load_run(path).state)
    end
end
