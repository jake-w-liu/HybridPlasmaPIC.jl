const _CYV_CHECKPOINT_KEYS =
    (:integrator, :schema, :configuration, :phase, :time, :step, :fields, :runtime)
const _CYV_RUNTIME_KEYS = (:julia, :cuda, :device_name, :device_capability)
_cyv_schema(cfg) = _cyv_pec(cfg) ? 2 : 1

function _CH._validate_checkpoint_state(s, st::_ResidentCUDAYeeVacuum)
    _ch_keys(s, _CYV_CHECKPOINT_KEYS)
    cfg = st.configuration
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
    _ch_keys(s.fields, (:E, :B))
    s.fields.E isa NTuple{2,Vector{Float64}} && s.fields.B isa NTuple{2,Vector{Float64}} ||
        throw(ArgumentError("$_CYV_CONTEXT checkpoint requires ordinary transverse CPU vectors"))
    arrays = (s.fields.E..., s.fields.B...)
    foreach(a -> _ch_host_vector(a, Float64, _cyv_nodes(cfg)), s.fields.E)
    foreach(a -> _ch_host_vector(a, Float64, only(cfg.n)), s.fields.B)
    _ch_host_supported(arrays)
    if _cyv_pec(cfg)
        all(a -> _ch_zero(first(a)) && _ch_zero(last(a)), s.fields.E) ||
            throw(ArgumentError("$_CYV_CONTEXT PEC checkpoint requires stored zero tangential endpoints"))
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("$_CYV_CONTEXT checkpoint fields overlap"))
    end
    return nothing
end

function _cyv_snapshot_locked(st)
    fields = _cyv_scope(st) do
        _cyv_field_values(st, st.fields)
        return (E = map(Array, st.fields.E), B = map(Array, st.fields.B))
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
    _CH._validate_checkpoint_state(saved, st)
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
    return pec ? merge(report, (outward_poynting_flux = (z, z),)) : report
end

function _cyv_restore_locked!(st, saved)
    _CH._validate_checkpoint_state(saved, st)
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
        _CH._save_checkpoint(path, st, _cyv_snapshot_locked(st))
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
    boundary_desc::AbstractString = _cyv_pec(st.configuration) ? "stationary PEC" : "periodic",
    kwargs...,
)
    return _cyv_operation(st) do
        _CH._archive_run(path, st, _cyv_snapshot_locked(st); normalization, boundary_desc, kwargs...)
    end
end

function _CH.load_archive!(st::_ResidentCUDAYeeVacuum, path::AbstractString)
    return _cyv_operation(st) do
        _cyv_restore_locked!(st, _CH.load_run(path).state)
    end
end
