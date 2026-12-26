const _MHY_CHECKPOINT_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :velocity_phase,
    :velocity_offset,
    :time,
    :step,
    :species,
    :fields,
    :runtime,
)
const _MHY_VARIABLE_CHECKPOINT_KEYS =
    (_MHY_CHECKPOINT_KEYS..., :interval_policy, :last_dt, :time_before)
const _MHY_INTERVAL_POLICY = :adjacent_half_intervals_v1
const _MHY_FIELD_KEYS = (:n, :ui, :B, :E, :J, :pe, :gradp, :ninv)
const _MHY_FRICTION_KEYS = (:field, :parts, :slips) # only for several resistive species

# Schemas 3 (CIC) and 4 (TSC) bind the Ohmic and hyper-resistive coefficients.
_mhy_schema(::_MES.CIC) = 3
_mhy_schema(::_MES.TSC) = 4
_mhy_ideal_schema(::_MES.CIC) = 1
_mhy_ideal_schema(::_MES.TSC) = 2
_mhy_variable_schema(::_MES.CIC) = 5
_mhy_variable_schema(::_MES.TSC) = 6
_mhy_schema(shape, cfg) = _mhy_schema(shape) + (haskey(cfg, :pressure) ? 4 : 0)
_mhy_variable_schema(shape, cfg) = _mhy_variable_schema(shape) + (haskey(cfg, :pressure) ? 4 : 0)

function _mhy_saved_configuration(schema, saved, cfg, shape)
    expected = if schema === _mhy_schema(shape, cfg)
        cfg
    elseif !haskey(cfg, :pressure) &&
           schema === _mhy_ideal_schema(shape) &&
           iszero(cfg.eta) &&
           iszero(cfg.etaH)
        # The fixed-step ideal writer stored neither coefficient.
        Base.structdiff(cfg, NamedTuple{(:eta, :etaH)})
    else
        throw(ArgumentError("$_MHY_CONTEXT checkpoint schema differs"))
    end
    typeof(saved) === typeof(expected) && isequal(saved, expected) ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint configuration differs"))
    return nothing
end

function _mhy_validate_host_fields(f, cfg)
    _mvm_checkpoint_record(f, _MHY_FIELD_KEYS; owner = _MHY_CONTEXT)
    f.ui isa NTuple{3,Vector{Float32}} &&
        f.B isa NTuple{3,Vector{Float32}} &&
        f.E isa NTuple{3,Vector{Float32}} &&
        f.J isa NTuple{3,Vector{Float32}} ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint vector field inventory differs"))
    arrays = _mhy_fields_arrays(f)
    _mes_host_physical(arrays, only(cfg.n); owner = _MHY_CONTEXT)
    all(>=(cfg.nfloor), f.n) &&
        all(>(0), f.ninv) &&
        all(>=(0), f.pe) &&
        all(==(first(f.B[1])), f.B[1]) &&
        all(iszero, f.J[1]) ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint physical field domain differs"))
    return arrays
end

function _mhy_validate_host_friction(f, cfg)
    _mvm_checkpoint_record(f, _MHY_FRICTION_KEYS; owner = _MHY_CONTEXT)
    f.field isa NTuple{3,Vector{Float32}} &&
        f.parts isa Vector{Vector{Float32}} &&
        f.slips isa Vector{NTuple{3,Vector{Float32}}} &&
        length(f.parts) == length(f.slips) == length(cfg.species) &&
        all(part -> all(>(0), part), f.parts) ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint friction inventory differs"))
    arrays = _mhy_friction_arrays(f)
    _mes_host_physical(arrays, only(cfg.n); owner = _MHY_CONTEXT)
    return arrays
end

function _mhy_checkpoint_history(s, st, variable)
    cfg = st.configuration
    if variable
        st.variable_dt &&
            s.schema === _mhy_variable_schema(st.shape, cfg) &&
            s.interval_policy === _MHY_INTERVAL_POLICY ||
            throw(ArgumentError("$_MHY_CONTEXT checkpoint interval policy differs"))
        _mhy_saved_configuration(_mhy_schema(st.shape, cfg), s.configuration, cfg, st.shape)
        _mhy_variable_phase(s.time, s.step, s.last_dt, s.time_before)
        if !iszero(s.step) && !isequal(s.last_dt, cfg.dt)
            _mhy_half_kicks(cfg.species, s.last_dt)
            _mhy_tableau(s.last_dt, cfg.NB)
        end
        return s.last_dt, s.time_before
    end
    _mhy_saved_configuration(s.schema, s.configuration, cfg, st.shape)
    _mhy_phase(cfg, s.time, s.step)
    last = iszero(s.step) ? 0.0f0 : cfg.dt
    before = iszero(s.step) ? 0.0f0 : _MES._fixed_step_replayed_time(cfg.dt, s.step - 1)
    expected = before + last
    (iszero(s.step) || expected > before) && isequal(s.time, expected) ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint clock differs from its fixed step history"))
    return last, before
end

function _mhy_validate_checkpoint(s, st)
    cfg = st.configuration
    rubbing = !iszero(_mhy_friction_count(cfg))
    variable = s isa NamedTuple && haskey(s, :interval_policy)
    expected = variable ? _MHY_VARIABLE_CHECKPOINT_KEYS : _MHY_CHECKPOINT_KEYS
    rubbing && (expected = (expected..., :friction))
    _mvm_checkpoint_record(s, expected; owner = _MHY_CONTEXT)
    s.integrator === :metal_hybrid_d1 ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint family differs"))
    last, before = _mhy_checkpoint_history(s, st, variable)
    phase = iszero(s.step) ? :loaded_integer : :integer_fields_half_velocity
    offset = iszero(s.step) ? 0.0f0 : -last / 2.0f0
    s.velocity_phase === phase && isequal(s.velocity_offset, offset) ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint velocity phase differs"))
    _mvm_checkpoint_record(
        s.runtime,
        (:julia, :metal, :spectraloperators, :device);
        owner = _MHY_CONTEXT,
    )
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint requires runtime provenance"))

    arrays = AbstractArray[_mhy_validate_host_fields(s.fields, cfg)...]
    rubbing && append!(arrays, _mhy_validate_host_friction(s.friction, cfg))
    s.species isa Vector && length(s.species) == length(cfg.species) ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint population inventory differs"))
    positive_weight = false
    for (i, p) in enumerate(s.species)
        _mvm_checkpoint_record(p, _MES_PARTICLE_KEYS; owner = _MHY_CONTEXT)
        p.q isa Float32 && p.m isa Float32 && isequal((p.q, p.m), cfg.species[i]) ||
            throw(ArgumentError("$_MHY_CONTEXT saved original particle factors differ"))
        p.x isa Tuple{Vector{Float32}} &&
            p.v isa NTuple{3,Vector{Float32}} &&
            p.weight isa Vector{Float32} ||
            throw(ArgumentError("$_MHY_CONTEXT checkpoint requires ordinary CPU particle vectors"))
        count = length(p.weight)
        count <= _MES_PARTICLE_LIMIT ||
            throw(ArgumentError("$_MHY_CONTEXT checkpoint particle count exceeds its index range"))
        content = (p.x..., p.v..., p.weight)
        _mes_host_physical(content, count; owner = _MHY_CONTEXT)
        _mes_host_vector(p.id, UInt64, count)
        _mes_host_vector(p.tag, UInt32, count)
        all(x -> 0 <= x < only(cfg.L), only(p.x)) && all(>=(0), p.weight) ||
            throw(ArgumentError("$_MHY_CONTEXT checkpoint positions or weights differ"))
        positive_weight |= any(>(0), p.weight)
        append!(arrays, (content..., p.id, p.tag))
    end
    positive_weight ||
        throw(ArgumentError("$_MHY_CONTEXT checkpoint needs positive ion inventory"))
    for i in eachindex(arrays), j = 1:(i-1)
        _MES._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("$_MHY_CONTEXT checkpoint physical storage overlaps"))
    end
    return last, before
end

function _MES._validate_checkpoint_state(s, st::_ResidentMetalHybrid)
    _mhy_validate_checkpoint(s, st)
    return nothing
end

function _mhy_snapshot_locked(st)
    st.initialized || throw(ArgumentError("$_MHY_CONTEXT requires an initialized completed phase"))
    cfg, f = st.configuration, st.fields
    if st.variable_dt
        _mhy_variable_phase(st.time, st.step, st.last_dt, st.time_before)
    else
        _mhy_phase(cfg, st.time, st.step)
    end
    fill!(st.flag, UInt32(0))
    _mes_validate_particles(st, st.species)
    _mhy_validate_fields!(st, f)
    _mes_ready!(st, "snapshot state"; owner = _MHY_CONTEXT)
    metal, spectral = Base.pkgversion(Metal), Base.pkgversion(_MES.SpectralOperators)
    metal isa VersionNumber && spectral isa VersionNumber ||
        throw(ArgumentError("$_MHY_CONTEXT runtime provenance is unavailable"))
    last = st.variable_dt ? st.last_dt : cfg.dt
    saved = (
        integrator = :metal_hybrid_d1,
        schema = st.variable_dt ? _mhy_variable_schema(st.shape, cfg) : _mhy_schema(st.shape, cfg),
        configuration = cfg,
        velocity_phase = iszero(st.step) ? :loaded_integer : :integer_fields_half_velocity,
        velocity_offset = iszero(st.step) ? 0.0f0 : -last / 2.0f0,
        time = st.time,
        step = st.step,
        species = [_mes_snapshot_particle(ps) for ps in st.species],
        fields = (
            n = Array(f.n),
            ui = map(Array, f.ui),
            B = map(Array, f.B),
            E = map(Array, f.E),
            J = map(Array, f.J),
            pe = Array(f.pe),
            gradp = Array(f.gradp),
            ninv = Array(f.ninv),
        ),
        runtime = (
            julia = string(VERSION),
            metal = string(metal),
            spectraloperators = string(spectral),
            device = string(st.device),
        ),
    )
    if st.variable_dt
        saved = merge(
            saved,
            (interval_policy = _MHY_INTERVAL_POLICY, last_dt = last, time_before = st.time_before),
        )
    end
    if f.friction !== nothing
        (; field, parts, slips) = f.friction
        friction = (
            field = map(Array, field),
            parts = map(Array, parts),
            slips = [map(Array, slip) for slip in slips],
        )
        saved = merge(saved, (; friction))
    end
    _MES._validate_checkpoint_state(saved, st)
    return saved
end

function _MES.metal_hybrid_host_snapshot(
    st::_ResidentMetalHybrid,
    species::AbstractVector = st.species,
)
    return _mhy_operation(st, species) do
        _mhy_snapshot_locked(st)
    end
end

function _MES.metal_hybrid_host_diagnostics(
    st::_ResidentMetalHybrid,
    species::AbstractVector = st.species,
)
    s = _MES.metal_hybrid_host_snapshot(st, species)
    cfg, f = s.configuration, s.fields
    particles = _MES.ParticleSet{1,Float32}[
        _MES.ParticleSet{1,Float32}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m) for p in s.species
    ]
    grid = _MES.FourierGrid(cfg.n, cfg.L)
    divergence = zeros(Float32, cfg.n)
    _MES.divergence!(divergence, f.B, grid)
    pressure = get(cfg, :pressure, nothing)
    closure = if pressure === nothing
        _MES.IsothermalElectrons(cfg.Te)
    else
        _MES.PolytropicElectrons(pressure.pe0, pressure.n0, pressure.gamma)
    end
    diagnostics = (
        energy = _MES.energy_budget(particles, f.B, f.n, closure, grid),
        momentum = _MES.momentum_budget(particles, f.B, grid),
        divergence_max = maximum(abs, divergence),
        minimum_density = minimum(f.n),
        time = s.time,
        step = s.step,
        velocity_phase = s.velocity_phase,
        velocity_offset = s.velocity_offset,
    )
    if pressure !== nothing
        represented = _MES._exact_rational(only(cfg.dx)) * _MES._exact_float_sum(f.pe)
        diagnostics = merge(
            diagnostics,
            (represented_electron_internal = _MES._from_exact(Float32, represented),),
        )
    end
    hasproperty(s, :last_dt) || return diagnostics
    return merge(diagnostics, (last_dt = s.last_dt, time_before = s.time_before))
end

function _mhy_restore!(st, s)
    last, before = _mhy_validate_checkpoint(s, st)
    prepared = _MESParticle[
        _MES.ParticleSet{1,Float32}(
            map(_mes_upload, p.x),
            map(_mes_upload, p.v),
            _mes_upload(p.weight),
            _mes_upload(p.id),
            _mes_upload(p.tag),
            p.q,
            p.m,
        ) for p in s.species
    ]
    motion = _MHYMotion[_mhy_motion(length(p.weight)) for p in prepared]
    f = s.fields
    friction = if haskey(s, :friction)
        _MHYFriction((
            map(_mes_upload, s.friction.field),
            _mes_float(only(st.configuration.n)), # filled by every deposit
            _MESF[_mes_upload(part) for part in s.friction.parts],
            _MHYVector[map(_mes_upload, slip) for slip in s.friction.slips],
        ))
    else
        nothing
    end
    fields = (
        n = _mes_upload(f.n),
        ui = map(_mes_upload, f.ui),
        B = map(_mes_upload, f.B),
        E = map(_mes_upload, f.E),
        J = map(_mes_upload, f.J),
        pe = _mes_upload(f.pe),
        gradp = _mes_upload(f.gradp),
        ninv = _mes_upload(f.ninv),
        friction = friction,
    )
    fill!(st.flag, UInt32(0))
    _mes_validate_particles(st, prepared)
    _mhy_validate_fields!(st, fields)
    # Recheck the force on the stored moments without repeating the original
    # atomic particle scatter. The saved half-velocity and fields are retained.
    replay, n = st.candidate, only(st.configuration.n)
    _mhy_prepare_pressure!(st, replay, fields.n)
    _mhy_ohm_fields!(st, merge(replay, (; friction)), fields.B, fields.ui)
    for (a, b) in zip(
        (fields.E..., fields.J..., fields.pe, fields.gradp, fields.ninv),
        (replay.E..., replay.J..., replay.pe, replay.gradp, replay.ninv),
    )
        _mes_launch!(st, _mes_check_field_phase!, n, a, b)
    end
    binding = map(_mes_binding, prepared)
    _mes_ready!(st, "restored hybrid field and particle phase"; owner = _MHY_CONTEXT)
    return _mhy_publish!(st, fields, binding, motion, s.time, s.step, last, before)
end

function _MES.save_checkpoint(
    path::AbstractString,
    st::_ResidentMetalHybrid,
    species::AbstractVector = st.species,
)
    return _mhy_operation(st, species) do
        _MES._save_checkpoint(path, st, _mhy_snapshot_locked(st))
    end
end

function _MES.archive_run(
    path::AbstractString,
    st::_ResidentMetalHybrid,
    species::AbstractVector = st.species;
    kwargs...,
)
    return _mhy_operation(st, species) do
        _MES._archive_run(path, st, _mhy_snapshot_locked(st); kwargs...)
    end
end

_MES.load_checkpoint!(st::_ResidentMetalHybrid, path::AbstractString) =
    _MES.load_checkpoint!(st, st.species, path)

function _MES.load_checkpoint!(
    st::_ResidentMetalHybrid,
    species::AbstractVector,
    path::AbstractString,
)
    return _mhy_operation(st, species; bound = false) do
        _mhy_restore!(st, Serialization.deserialize(path))
    end
end

_MES.load_archive!(st::_ResidentMetalHybrid, path::AbstractString) =
    _MES.load_archive!(st, st.species, path)

function _MES.load_archive!(st::_ResidentMetalHybrid, species::AbstractVector, path::AbstractString)
    return _mhy_operation(st, species; bound = false) do
        _mhy_restore!(st, _MES.load_run(path).state)
    end
end
