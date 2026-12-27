const _CYP_PAYLOAD = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :time,
    :step,
    :species,
    :fields,
    :previous_fields,
    :previous_motion,
    :last_impulse,
    :ledger,
    :runtime,
)

_cyp_snapshot_fields(f) = (E = map(Array, f.E), B = map(Array, f.B), Q = Array(f.Q))
_cyp_upload_fields(f) =
    _CYPECFields(map(_ch_device_vector, f.E), map(_ch_device_vector, f.B), _ch_device_vector(f.Q))

function _cyp_runtime(st)
    return (;
        julia = string(VERSION),
        cuda = string(Base.pkgversion(CUDA)),
        device_name = CUDA.name(st.device),
        device_capability = string(CUDA.capability(st.device)),
    )
end

function _cyp_host_vector!(arrays, a, type, n)
    _ch_host_vector(a, type, n)
    type === Float64 && _ch_host_supported((a,))
    push!(arrays, a)
    return nothing
end

function _cyp_host_electric!(arrays, E, n; pec = false)
    E isa NTuple{3,Vector{Float64}} ||
        throw(ArgumentError("$_CYP_CONTEXT expected three staggered electric/current vectors"))
    for i = 1:3
        _cyp_host_vector!(arrays, E[i], Float64, i == 1 ? n : n + 1)
        if pec && i != 1
            iszero(first(E[i])) && iszero(last(E[i])) || throw(
                ArgumentError("$_CYP_CONTEXT payload tangential plate coefficient is nonzero"),
            )
        end
    end
    return nothing
end

function _cyp_host_fields!(arrays, fields, n)
    _ch_keys(fields, (:E, :B, :Q))
    _cyp_host_electric!(arrays, fields.E, n; pec = true)
    fields.B isa NTuple{2,Vector{Float64}} ||
        throw(ArgumentError("$_CYP_CONTEXT expected two face magnetic vectors"))
    foreach(a -> _cyp_host_vector!(arrays, a, Float64, n), fields.B)
    _cyp_host_vector!(arrays, fields.Q, Float64, n + 1)
    return nothing
end

function _cyp_host_motion!(arrays, x, v, n, L)
    x isa Vector{Float64} && v isa NTuple{3,Vector{Float64}} ||
        throw(ArgumentError("$_CYP_CONTEXT payload motion must contain ordinary host vectors"))
    foreach(a -> _cyp_host_vector!(arrays, a, Float64, n), (x, v...))
    all(p -> 0 <= p <= L, x) ||
        throw(ArgumentError("$_CYP_CONTEXT payload position lies outside the cavity"))
    return nothing
end

function _cyp_host_validate(saved, st; resize = false)
    cfg = st.configuration
    _ch_keys(saved, _cyp_variable(cfg) ? (_CYP_PAYLOAD..., :interval) : _CYP_PAYLOAD)
    typeof(saved.configuration) === typeof(cfg) ||
        throw(ArgumentError("$_CYP_CONTEXT checkpoint configuration has the wrong layout"))
    if resize
        counts = saved.configuration.counts
        all(>=(0), counts) && sum(BigInt, counts) <= _CH_INDEX_LIMIT || throw(
            ArgumentError("$_CYP_CONTEXT checkpoint population sizes exceed the accumulator range"),
        )
        cfg = (; cfg..., counts)
    end
    saved.integrator === :resident_cuda_pec_yee_pic &&
        saved.schema === _cyp_schema(cfg) &&
        saved.phase === :synchronized_integer &&
        isequal(saved.configuration, cfg) || throw(
        ArgumentError("$_CYP_CONTEXT checkpoint family, phase or fixed configuration differs"),
    )
    _cyp_clock(cfg, saved.time, saved.step, get(saved, :interval, _CYP_ORIGIN)) ||
        throw(ArgumentError("$_CYP_CONTEXT checkpoint has an inconsistent interval clock"))
    _ch_keys(saved.runtime, _CYV_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(saved.runtime)) ||
        throw(ArgumentError("$_CYP_CONTEXT checkpoint runtime provenance must be strings"))
    saved.ledger isa (hasproperty(cfg, :implicit) ? _CYPImplicitLedger : _CYPLedger) ||
        throw(ArgumentError("$_CYP_CONTEXT checkpoint work record has the wrong type"))
    saved.species isa Vector &&
        saved.previous_motion isa Vector &&
        length(saved.species) == length(saved.previous_motion) == length(cfg.counts) ||
        throw(ArgumentError("$_CYP_CONTEXT checkpoint populations differ"))
    n, L = only(cfg.n), only(cfg.L)
    arrays = AbstractArray[]
    _cyp_host_fields!(arrays, saved.fields, n)
    _cyp_host_fields!(arrays, saved.previous_fields, n)
    _cyp_host_electric!(arrays, saved.last_impulse, n)
    for (ps, old, count, (q, m, _)) in
        zip(saved.species, saved.previous_motion, cfg.counts, cfg.factors)
        _ch_keys(ps, _CH_PARTICLE_KEYS)
        _ch_keys(old, (:x, :v))
        ps.x isa Tuple{Vector{Float64}} &&
            ps.q isa Float64 &&
            ps.m isa Float64 &&
            isequal((ps.q, ps.m), (q, m)) ||
            throw(ArgumentError("$_CYP_CONTEXT checkpoint particle factors or axis layout differ"))
        _cyp_host_motion!(arrays, only(ps.x), ps.v, count, L)
        _cyp_host_motion!(arrays, old.x, old.v, count, L)
        _cyp_host_vector!(arrays, ps.weight, Float64, count)
        _cyp_host_vector!(arrays, ps.id, UInt64, count)
        _cyp_host_vector!(arrays, ps.tag, UInt32, count)
        all(>=(0.0), ps.weight) ||
            throw(ArgumentError("$_CYP_CONTEXT checkpoint marker weights must be nonnegative"))
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("$_CYP_CONTEXT checkpoint arrays must be independent"))
    end
    return nothing
end

_CH._validate_checkpoint_state(saved, st::_ResidentCUDAYeePEC) = _cyp_host_validate(saved, st)

function _cyp_check_replay!(
    st,
    saved_step,
    species,
    opening_motion,
    opening,
    current,
    impulse,
    ledger,
    interval,
)
    replay, replay_impulse = st.candidate, st.next_impulse
    if iszero(saved_step)
        _cyp_replay_vectors!(
            st,
            "PEC PIC initial fields",
            _cyp_arrays(opening),
            _cyp_arrays(current),
        )
        for (ps, (x, v)) in zip(species, opening_motion)
            _cyp_replay_vectors!(
                st,
                "PEC PIC opening particle seed",
                (only(ps.x), ps.v...),
                (x, v...),
            )
        end
        foreach(copyto!, Base.tail(replay.E), Base.tail(opening.E))
        foreach(copyto!, replay.B, opening.B)
        measured = _cyp_seed!(st, species, replay, replay_impulse)
    else
        initial = _CHParticle[
            _CH.ParticleSet{1,Float64}((x,), v, ps.weight, ps.id, ps.tag, ps.q, ps.m) for
            (ps, (x, v)) in zip(species, opening_motion)
        ]
        if saved_step == 1
            # Ampere and Gauss leave an additive constant undetermined by
            # the last trajectory. Only this opening is the initial field.
            # The proposal below checks opening.Q against the particles.
            seed = _CYPECFields(replay.E, replay.B, opening.Q)
            _cyp_bootstrap!(st, seed)
            _cyp_replay_vectors!(st, "PEC PIC initial Gauss field", (opening.E[1],), (seed.E[1],))
        end
        cfg = st.configuration
        active = _cyp_variable(cfg) ? _cyp_active(cfg, interval.dt) : cfg
        measured = _cyp_propose!(
            st,
            initial,
            opening,
            replay,
            replay_impulse,
            st.motion,
            saved_step,
            active,
        )
        for (ps, (x, v)) in zip(species, st.motion)
            _cyp_replay_vectors!(st, "PEC PIC replayed endpoint", (only(ps.x), ps.v...), (x, v...))
        end
    end
    _cyp_replay_vectors!(st, "PEC PIC replayed fields", _cyp_arrays(current), _cyp_arrays(replay))
    _cyp_replay_vectors!(st, "PEC PIC replayed current", impulse, replay_impulse)
    isequal(ledger, measured) || throw(
        ArgumentError(
            "$_CYP_CONTEXT checkpoint work, plate charge or contact history did not replay",
        ),
    )
    return nothing
end

function _cyp_snapshot(st, species)
    _cyp_check_replay!(
        st,
        st.step,
        species,
        st.previous_motion,
        st.previous,
        st.fields,
        st.impulse,
        st.ledger,
        st.interval,
    )
    record = (;
        integrator = :resident_cuda_pec_yee_pic,
        schema = _cyp_schema(st.configuration),
        configuration = st.configuration,
        phase = :synchronized_integer,
        time = st.time,
        step = st.step,
        species = map(_ch_host_particle, st.species),
        fields = _cyp_snapshot_fields(st.fields),
        previous_fields = _cyp_snapshot_fields(st.previous),
        previous_motion = [(x = Array(x), v = map(Array, v)) for (x, v) in st.previous_motion],
        last_impulse = map(Array, st.impulse),
        ledger = st.ledger,
        runtime = _cyp_runtime(st),
    )
    return _cyp_variable(st.configuration) ? (; record..., interval = st.interval) : record
end

function _cyp_restore!(st, species, saved; resize)
    _cyp_host_validate(saved, st; resize)
    cfg = saved.configuration
    fields = _cyp_upload_fields(saved.fields)
    previous = _cyp_upload_fields(saved.previous_fields)
    impulse = map(_ch_device_vector, saved.last_impulse)
    motion = _CYPMotion[
        (_ch_device_vector(p.x), map(_ch_device_vector, p.v)) for p in saved.previous_motion
    ]
    loaded = _ch_restore_particles(saved.species)
    # Replay may overwrite scratch space even on failure. Keep the live
    # bindings and all committed arrays untouched until the stream drains.
    trial = if cfg.counts == st.configuration.counts
        st
    else
        _cyp_new_state(cfg, st.layout, loaded, st.context, st.device, st.stream)
    end
    interval = get(saved, :interval, _CYP_ORIGIN)
    _cyp_check_replay!(
        trial,
        saved.step,
        loaded,
        motion,
        previous,
        fields,
        impulse,
        saved.ledger,
        interval,
    )
    binding = map(_ch_binding, loaded)
    CUDA.synchronize(st.stream)
    for (ps, candidate) in zip(species, loaded)
        ps.x, ps.v = candidate.x, candidate.v
        ps.weight, ps.id, ps.tag = candidate.weight, candidate.id, candidate.tag
    end
    st.configuration, st.motion, st.cycles = cfg, trial.motion, trial.cycles
    st.iteration = trial.iteration
    st.binding, st.previous_motion = binding, motion
    st.fields, st.previous, st.impulse = fields, previous, impulse
    st.interval = interval
    st.time, st.step, st.ledger = saved.time, saved.step, saved.ledger
    return st
end

function _CH.cuda_yee_em_host_snapshot(
    st::_ResidentCUDAYeePEC,
    species::AbstractVector = st.species,
)
    return _cyp_operation(() -> _cyp_snapshot(st, species), st, species)
end

function _CH.cuda_yee_em_host_diagnostics(st::_ResidentCUDAYeePEC)
    return _cyp_operation(st, st.species) do
        report = merge((time = st.time, step = st.step), st.ledger)
        _cyp_variable(st.configuration) ? (; report..., interval = st.interval) : report
    end
end

function _CH.save_checkpoint(
    path::AbstractString,
    st::_ResidentCUDAYeePEC,
    species::AbstractVector = st.species,
)
    return _cyp_operation(st, species) do
        _CH._save_checkpoint(path, st, _cyp_snapshot(st, species))
    end
end

_CH.load_checkpoint!(st::_ResidentCUDAYeePEC, path::AbstractString; resize::Bool = false) =
    _CH.load_checkpoint!(st, st.species, path; resize)

function _CH.load_checkpoint!(
    st::_ResidentCUDAYeePEC,
    species::AbstractVector,
    path::AbstractString;
    resize::Bool = false,
)
    return _cyp_operation(st, species) do
        _cyp_restore!(st, species, Serialization.deserialize(path); resize)
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDAYeePEC,
    species::AbstractVector = st.species;
    boundary_desc::AbstractString = "PEC, stationary specular plates",
    kwargs...,
)
    return _cyp_operation(st, species) do
        _CH._archive_run(path, st, _cyp_snapshot(st, species); boundary_desc, kwargs...)
    end
end

_CH.load_archive!(st::_ResidentCUDAYeePEC, path::AbstractString; resize::Bool = false) =
    _CH.load_archive!(st, st.species, path; resize)

function _CH.load_archive!(
    st::_ResidentCUDAYeePEC,
    species::AbstractVector,
    path::AbstractString;
    resize::Bool = false,
)
    return _cyp_operation(st, species) do
        _cyp_restore!(st, species, _CH.load_run(path).state; resize)
    end
end
