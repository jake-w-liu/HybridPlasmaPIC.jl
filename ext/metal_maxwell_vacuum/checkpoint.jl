const _MVM_CHECKPOINT_KEYS =
    (:integrator, :schema, :configuration, :phase, :time, :step, :fields, :runtime)

function _mvm_checkpoint_record(s, keys_expected; owner = _MVM_CONTEXT)
    s isa NamedTuple && keys(s) == keys_expected ||
        throw(ArgumentError("$owner checkpoint record inventory differs"))
    return nothing
end

_mvm_checkpoint_schema(cfg) = _mvm_pec(cfg) ? 2 : 1

function _MES._validate_checkpoint_state(s, st::_ResidentMetalVacuum)
    _mvm_checkpoint_record(s, _MVM_CHECKPOINT_KEYS)
    cfg = st.configuration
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
    _mvm_checkpoint_record(s.fields, (:E, :B))
    s.fields.E isa NTuple{2,Vector{Float32}} && s.fields.B isa NTuple{2,Vector{Float32}} ||
        throw(ArgumentError("$_MVM_CONTEXT checkpoint requires ordinary transverse CPU vectors"))
    owner = "$_MVM_CONTEXT checkpoint"
    _mes_host_physical(s.fields.E, _mvm_nodes(cfg); owner)
    _mes_host_physical(s.fields.B, only(cfg.n); owner)
    if _mvm_pec(cfg)
        all(a -> _mes_zero(first(a)) && _mes_zero(last(a)), s.fields.E) ||
            throw(ArgumentError("$owner PEC tangential field must be zero at each wall"))
    end
    arrays = (s.fields.E..., s.fields.B...)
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
    return _mvm_pec(cfg) ? merge(result, (outward_poynting_flux = (z, z),)) : result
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

function _mvm_restore_locked!(st, saved)
    _MES._validate_checkpoint_state(saved, st)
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
