function _cpem_host_fields(f)
    return (; E = map(Array, f.E), B = map(Array, f.B), rho = Array(f.rho))
end
function _cpem_host_state(s, st::_CPEM{T}) where {T}
    cfg = st.configuration
    D = length(cfg.n)
    legacy = s isa NamedTuple && haskey(s, :schema) && s.schema === 1
    current = s isa NamedTuple && haskey(s, :schema) && s.schema === 4
    lines = s isa NamedTuple && haskey(s, :schema) && s.schema === 7
    keys = (
        :integrator,
        :schema,
        :phase,
        :configuration,
        :initialized,
        :time,
        :step,
        :species,
        :fields,
        :offsets,
        :opening,
        :latest,
        :runtime,
    )
    variable = _cpem_variable(cfg)
    split = st.n_sub > 1
    expected =
        split ? (keys..., :relaxation, :interval, :spectral_mean, :interval_opening) :
        variable && lines ? (keys..., :relaxation, :interval, :spectral_mean) :
        variable ? (keys..., :relaxation, :interval) :
        current || lines ? (keys..., :relaxation, :spectral_mean) :
        legacy ? keys : (keys..., :relaxation)
    _ch_keys(s, lines ? (expected..., :vacuum_solver) : expected)
    schema_ok =
        lines ? s.vacuum_solver === :line_curls && s.step isa Int && s.step > 0 :
        split ? s.schema === (variable ? 6 : 5) :
        variable ? s.schema === 3 : (legacy || s.schema === 2 || current)
    s.integrator === :cuda_implicit_empic &&
        schema_ok &&
        (!(current || split || lines) || s.spectral_mean === :single_round) &&
        (legacy || (s.relaxation isa Float64 && 0.5 <= s.relaxation <= 1.0)) &&
        s.phase === :synchronized_integer &&
        typeof(s.configuration) === typeof(cfg) &&
        isequal(s.configuration, cfg) &&
        s.initialized === true ||
        throw(ArgumentError("CUDA implicit EM checkpoint configuration or phase differs"))
    _cpem_clock(st, s.time, s.step, _cpem_interval(st) ? s.interval : _cpem_origin(T))
    _ch_keys(s.runtime, _CH_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("invalid CUDA implicit EM provenance"))
    function state_arrays(state, primed, history)
        leaves = _cx_host_particles(state.species, cfg, Val(D), T)
        _cex_bin_layout(state.species, cfg, st.shape)
        _cx_host_offsets!(leaves, state.offsets, state.species, cfg.L, primed, Val(D))
        f = state.fields
        _ch_keys(f, history ? (:E, :B, :rho) : (:E, :B, :rho, :J, :Jraw))
        groups = history ? (f.E, f.B) : (f.E, f.B, f.J, f.Jraw)
        all(a -> a isa NTuple{3,Array{T,D}}, groups) && f.rho isa Array{T,D} ||
            throw(ArgumentError("invalid CUDA implicit EM field layout"))
        physical = history ? (f.E..., f.B..., f.rho) : _cpem_arrays(f)
        all(a -> size(a) == cfg.n, physical) ||
            throw(ArgumentError("CUDA implicit EM grid sizes differ"))
        _ch_host_supported(physical)
        append!(leaves, physical)
        return leaves
    end
    arrays = state_arrays(s, s.step > 0, false)
    if iszero(s.step)
        s.latest === nothing &&
            s.opening === nothing &&
            (!split || s.interval_opening === nothing) &&
            all(a -> all(iszero, a), (s.fields.J..., s.fields.Jraw...)) ||
            throw(ArgumentError("invalid CUDA implicit EM initialization state"))
    else
        s.latest isa _CPEMReport && 1 <= s.latest.iterations <= cfg.max_iterations ||
            throw(ArgumentError("invalid CUDA implicit EM solve report"))
        # The final substep can start with nonzero remainders even on the
        # first call. Only the opening of the complete first interval is cold.
        history = split ? (s.interval_opening, s.opening) : (s.opening,)
        for (i, before) in enumerate(history)
            _ch_keys(before, (:species, :fields, :offsets))
            append!(arrays, state_arrays(before, s.step > 1 || i > 1, true))
            for (a, b) in zip(before.species, s.species)
                all(k -> isequal(getproperty(a, k), getproperty(b, k)), (:weight, :id, :tag)) ||
                    throw(ArgumentError("CUDA implicit EM marker inventory changed across a step"))
            end
        end
    end
    _CH._particle_arrays_overlap(arrays) &&
        throw(ArgumentError("CUDA implicit EM checkpoint arrays overlap"))
    return nothing
end
_CH._validate_checkpoint_state(s, st::_CPEM) = _cpem_host_state(s, st)

function _cpem_snapshot(st, rows)
    _cpem_boundary(st, rows)
    _cex_metadata(st)
    fields = (;
        _cpem_host_fields(st.fields)...,
        J = map(Array, st.fields.J),
        Jraw = map(Array, st.fields.Jraw),
    )
    offsets = map(m -> map(Array, m.offsets.accepted), st.motion)
    function history(full)
        iszero(st.step) && return nothing
        previous = map(st.species, st.motion) do ps, w
            bank = full ? w.extra.start : w.opening
            _ch_host_particle((; bank.x, bank.v, w.inventory..., ps.q, ps.m))
        end
        before = map(st.motion) do m
            map(Array, full ? m.extra.start.offsets : m.offsets.opening)
        end
        f = full ? st.interval_opening : st.opening
        return (; species = previous, fields = _cpem_host_fields(f), offsets = before)
    end
    opening = history(false)
    variable = _cpem_variable(st.configuration)
    schema =
        st.vacuum_lines ? 7 :
        st.n_sub > 1 ? (variable ? 6 : 5) : variable ? 3 : (st.legacy ? 1 : st.rounded_sum ? 2 : 4)
    state = (;
        integrator = :cuda_implicit_empic,
        schema,
        phase = :synchronized_integer,
        st.configuration,
        st.initialized,
        st.time,
        st.step,
        species = map(_ch_host_particle, rows),
        fields,
        offsets,
        opening,
        st.latest,
        runtime = _ch_runtime(st),
    )
    st.legacy || (state = (; state..., st.relaxation))
    _cpem_interval(st) && (state = (; state..., st.interval))
    schema >= 4 && (state = (; state..., spectral_mean = :single_round))
    st.n_sub > 1 && (state = (; state..., interval_opening = history(true)))
    st.vacuum_lines && (state = (; state..., vacuum_solver = :line_curls))
    _cpem_host_state(state, st)
    return state
end

# Rebuild in independent device storage. Replaying just the last interval
# checks all the entries of the solve report, both current fields, the
# closing positions and the actual velocity iterate used for deposition.
function _cpem_replay(st::_CPEM{T,P}, s) where {T,P}
    _cpem_host_state(s, st)
    cfg = st.configuration
    D = length(cfg.n)
    opening = iszero(s.step) ? s : st.n_sub > 1 ? s.interval_opening : s.opening
    rows = P[
        _CH.ParticleSet{D,T}(
            map(_ch_device_vector, r.x),
            map(_ch_device_vector, r.v),
            _ch_device_vector(r.weight),
            _ch_device_vector(r.id),
            _ch_device_vector(r.tag),
            r.q,
            r.m,
        ) for r in opening.species
    ]
    fresh = _CH.cuda_implicit_empic(
        cfg.n,
        cfg.L,
        rows;
        dt = cfg.dt,
        variable_dt = _cpem_variable(cfg),
        n_sub = st.n_sub,
        c = cfg.c,
        shape = st.shape,
        background_charge = cfg.background_charge,
        mobile = cfg.mobile,
        max_iterations = cfg.max_iterations,
        nonlinear_atol = cfg.nonlinear_atol,
        constraint_atol = cfg.constraint_atol,
    )
    _ces_scope(fresh) do
        f = fresh.fields
        for (a, b) in zip(
            (f.E..., f.B..., f.rho),
            (opening.fields.E..., opening.fields.B..., opening.fields.rho),
        )
            copyto!(a, b)
        end
        for (m, tail) in zip(fresh.motion, opening.offsets)
            foreach(copyto!, m.offsets.accepted, tail)
        end
        # The previous currents are not arguments of the midpoint map.
        # Validate its initial charge, particle chart and field constraints.
        _cpem_opening!(fresh, rows, s.step <= 1)
        fresh.legacy = s.schema === 1
        fresh.rounded_sum = s.schema === 2
        if fresh.legacy
            fresh.relaxation = _cpem_legacy_relaxation(cfg)
        else
            fresh.relaxation, fresh.response = _cpem_relaxation(fresh, rows)
        end
        fresh.legacy ||
            isequal(s.relaxation, fresh.relaxation) ||
            throw(ArgumentError("CUDA implicit EM response differs from the marker inventory"))
        fresh.initialized = true
        if s.step > 0
            h = _cpem_interval(st) ? s.interval.dt : cfg.dt
            fresh.time =
                _cpem_interval(st) ? s.interval.start :
                _CH._fixed_step_replayed_time(cfg.dt, s.step - 1)
            fresh.step = s.step - 1
            # Recompute all internal solves, including the penultimate state.
            trial = _cpem_advance(fresh, h; historical = s.schema != 7)
            _cpem_publish!(fresh, trial, h)
        end
        actual = _cpem_snapshot(fresh, rows)
        isequal(actual, (; s..., runtime = actual.runtime)) ||
            throw(ArgumentError("CUDA implicit EM last interval did not replay exactly"))
    end
    return fresh
end

function _cpem_with_state(f, s)
    _ces_acquire(s)
    try
        return _ces_scope(f, s)
    finally
        _ces_release(s)
    end
end
function _CH.cuda_implicit_em_host_snapshot(st::_CPEM, rows::AbstractVector = st.species)
    _cpem_with_state(st) do
        _cpem_snapshot(st, rows)
    end
end
function _CH.cuda_implicit_em_host_diagnostics(st::_CPEM, rows::AbstractVector = st.species)
    _cpem_with_state(st) do
        _cpem_boundary(st, rows)
        report = st.latest
        defects = if report !== nothing
            k, p, u, j, f = report.work
            (k - p, p - u, u - j, j + f)
        end
        d = (; st.time, st.step, latest = report, defects)
        if st.n_sub > 1
            h = iszero(st.step) ? st.interval.dt : _cpem_fast(st.interval.dt, st.n_sub)
            return (; d..., st.interval, st.n_sub, substep_dt = h)
        end
        return _cpem_variable(st.configuration) ? (; d..., st.interval) : d
    end
end
function _cpem_checked_snapshot(st, rows)
    s = _cpem_snapshot(st, rows)
    _cpem_replay(st, s)
    return s
end
function _CH.save_checkpoint(path::AbstractString, st::_CPEM, rows::AbstractVector = st.species)
    _cpem_with_state(st) do
        _CH._save_checkpoint(path, st, _cpem_checked_snapshot(st, rows))
    end
end
function _CH.archive_run(
    path::AbstractString,
    st::_CPEM,
    rows::AbstractVector = st.species;
    kwargs...,
)
    _cpem_with_state(st) do
        _CH._archive_run(path, st, _cpem_checked_snapshot(st, rows); kwargs...)
    end
end
function _cpem_restore!(st, rows, read_state)
    _cpem_with_state(st) do
        _cpem_storage(st, rows; rebind = true)
        metadata = _CH.SpectralOperators._fourier_metadata(st.g.n, st.g.L)
        all(k -> isequal(map(Array, k), metadata.kvec), (st.g.k, st.g.k_reference)) ||
            throw(ArgumentError("CUDA implicit EM wave numbers changed"))
        temp = _cpem_replay(st, read_state())
        CUDA.synchronize(temp.stream)
        for (ps, p) in zip(st.species, temp.species)
            ps.x, ps.v, ps.weight, ps.id, ps.tag = p.x, p.v, p.weight, p.id, p.tag
        end
        st.fields, st.opening, st.candidate = temp.fields, temp.opening, temp.candidate
        st.interval_opening, st.alternate = temp.interval_opening, temp.alternate
        st.motion, st.bindings = temp.motion, temp.bindings
        st.legacy, st.relaxation = temp.legacy, temp.relaxation
        st.rounded_sum = temp.rounded_sum
        st.vacuum_lines = temp.vacuum_lines
        st.response, st.interval = temp.response, temp.interval
        st.time, st.step, st.latest = temp.time, temp.step, temp.latest
        st.initialized = true
        return st
    end
end
_CH.load_checkpoint!(st::_CPEM, path::AbstractString) = _CH.load_checkpoint!(st, st.species, path)
_CH.load_checkpoint!(st::_CPEM, rows::AbstractVector, path::AbstractString) =
    _cpem_restore!(st, rows, () -> Serialization.deserialize(path))
_CH.load_archive!(st::_CPEM, path::AbstractString) = _CH.load_archive!(st, st.species, path)
_CH.load_archive!(st::_CPEM, rows::AbstractVector, path::AbstractString) =
    _cpem_restore!(st, rows, () -> _CH.load_run(path).state)
