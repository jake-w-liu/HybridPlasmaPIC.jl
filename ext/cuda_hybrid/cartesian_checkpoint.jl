# Explicit transfer boundary. The carried predictor moments depend on atomic
# scatter order. Replay the deterministic constitutive map from those moments.
function _ch_checkpoint_scatter!(st::_CartesianHybrid, label, ps, raw = st.work.raw)
    _ch_enqueue!(
        st,
        label,
        _cx_deposit!,
        length(ps.weight),
        raw,
        ps.x,
        ps.v,
        ps.weight,
        st.g.dx,
        st.g.n,
        _cx_kernel_shape(st),
    )
end

function _cx_replay_charges!(st, species, f, legacy = st.legacy_recoil)
    f.friction === nothing && return _ch_replay_density!(st, species, f, st.g.volume)
    return _ch_replay_friction!(st, species, f, st.g.volume, st.configuration.charge_ratios, legacy)
end

# Policy 2 scales the temperature cross products before cancellation.
# Policy 3 also retains both determinants for a cancelling transverse
# projection. Replay each older interval with its original arithmetic.
_cx_temperature_policy(st::_CartesianHybrid{D,T}) where {D,T} =
    T === Float64 && st.g.heat !== nothing ? 2 : _CH_POLICY

function _cx_transverse_policy(st)
    if length(st.g.n) > 1 && st.g.heat !== nothing
        a = st.configuration.adiabatic
        a.perpendicular > a.parallel && return 3
    end
    return _cx_temperature_policy(st)
end

# Policy 4 also expands cancellation between the weaker isotropic
# contribution and the projected contrast.
function _cx_policy(st)
    # Policy 1 remains readable for the last Ohmic interval. The next
    # accepted interval uses the expanded pressure rate.
    _cx_pressure_carry(st.configuration) && return _CX_OHMIC_RATE_POLICY
    _cx_cgl(st.configuration) && return 3
    if length(st.g.n) > 1 && st.g.heat !== nothing
        a = st.configuration.adiabatic
        min(a.parallel, a.perpendicular) > 0 && a.perpendicular != a.parallel && return 4
    end
    return _cx_transverse_policy(st)
end

function _cx_replay!(st, f, h, policy, rates, legacy = st.legacy_recoil)
    w = st.work
    if f.opening !== nothing
        _cx_replay_pressure!(st, f, h, policy, rates)
        copyto!(w.pe, f.pe)
    end
    if f.gyrotropic === nothing
        _cx_pressure!(st, w, f.n)
    else
        _cx_cgl_replay!(st, f, h, policy)
        _cx_cgl_force!(st, w, f.n, f.B, policy)
    end
    # A small predictor change can alter the force while the total E
    # still rounds to the same resistive field.
    force = legacy || f.Eforce === nothing ? nothing : w.trial
    _cx_ohm!(st, w, f.B, f.ui, f.friction, force, legacy)
    if force !== nothing
        _ch_launch!(st, "ideal force replay", _cye_replay_fields!, length(f.n), force, f.Eforce)
    end
    checks(g) = (g.pe, g.ninv, g.gradp..., g.E..., g.J..., _cx_cgl_pair(g.gyrotropic)...)
    _ch_launch!(
        st,
        "Cartesian constitutive replay",
        _cye_replay_fields!,
        length(f.n),
        checks(w),
        checks(f),
    )
end

function _cx_metadata(st)
    m = _CH.SpectralOperators._fourier_metadata(st.g.n, st.g.L)
    isequal(map(Array, st.g.ik), m.ik) ||
        throw(ArgumentError("CUDA hybrid Fourier metadata changed"))
    st.g.full === nothing ||
        isequal(map(Array, st.g.full), m.kfull) ||
        throw(ArgumentError("CUDA hybrid Laplacian metadata changed"))
    return m
end

function _cx_host_particles(species, c, ::Val{D}, ::Type{T}) where {D,T}
    species isa Vector && length(species) == length(c.scalars) ||
        throw(ArgumentError("Cartesian CUDA population count differs"))
    arrays = AbstractArray[]
    for (r, pair) in zip(species, c.scalars)
        _ch_keys(r, _CH_PARTICLE_KEYS)
        (r.q, r.m) === pair &&
            r.x isa NTuple{D,Vector{T}} &&
            r.v isa NTuple{3,Vector{T}} &&
            r.weight isa Vector{T} &&
            length(r.weight) <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("invalid Cartesian CUDA population record"))
        count = length(r.weight)
        _ch_host_vector(r.id, UInt64, count)
        _ch_host_vector(r.tag, UInt32, count)
        physical = (r.x..., r.v..., r.weight)
        foreach(a -> _ch_host_vector(a, T, count), physical)
        _ch_host_supported(physical)
        all(>=(0), r.weight) && all(d -> all(x -> 0 <= x < c.L[d], r.x[d]), 1:D) ||
            throw(ArgumentError("invalid Cartesian CUDA position or weight"))
        append!(arrays, (physical..., r.id, r.tag))
    end
    return arrays
end

function _cx_host_state(s, st::_CartesianHybrid{D,T}; cyclic = false) where {D,T}
    c = st.configuration
    keys = _cx_diffusive(c) ? _CH_DISSIPATIVE_SNAPSHOT_KEYS : _CH_SNAPSHOT_KEYS
    if _cx_live(c)
        keys = (_CH_SNAPSHOT_KEYS..., :opening)
        _cx_pressure_carry(c) && (keys = (keys..., :pressure_error, :Eforce))
        _cx_diffusive(c) && (keys = (keys..., :last_dissipation))
    end
    direct =
        _cx_prescribed_recoil(c) &&
        s isa NamedTuple &&
        get(s, :configuration, nothing) isa NamedTuple &&
        haskey(s.configuration, :recoil)
    _cx_cgl(c) && (keys = (_CH_SNAPSHOT_KEYS..., :gyrotropic))
    _cx_mixture(c) && (keys = _CH_FRICTION_SNAPSHOT_KEYS)
    direct && (keys = (keys..., :Eforce))
    _cx_compensated(c) && !_cx_cgl(c) && (keys = (keys..., :offsets))
    _ch_keys(s, keys)
    # The direct recoil rule postdates both arithmetic tags.
    legacy = _ch_saved_fourier(s)
    direct &&
        (legacy || _cx_saved_ngp(st, s)) &&
        throw(ArgumentError("Cartesian direct recoil requires its Fourier and particle policies"))
    legacy &&
        _cx_transport(c) &&
        throw(ArgumentError("CUDA transport requires its Fourier checkpoint policy"))
    configuration = _cx_recoil_configuration(
        st,
        _cx_ngp_configuration(st, _ch_fft_configuration(st, legacy), _cx_saved_ngp(st, s)),
        !haskey(s.configuration, :recoil),
    )
    s.integrator === (cyclic ? :cuda_camcl_cartesian_core : :cuda_hybrid_cartesian) &&
        s.schema === _cx_schema(c) &&
        (
            s.policy === _CH_POLICY ||
            (_cx_cgl(c) && s.policy === 2) ||
            s.policy === _cx_temperature_policy(st) ||
            s.policy === _cx_transverse_policy(st) ||
            s.policy === _cx_policy(st)
        ) &&
        typeof(s.configuration) === typeof(configuration) &&
        isequal(s.configuration, configuration) &&
        s.interval_policy === _CH_INTERVAL_POLICY &&
        s.floor_count === 0 ||
        throw(ArgumentError("CUDA hybrid Cartesian checkpoint configuration or schema differs"))
    m = _CH.SpectralOperators._fourier_metadata(c.n, c.L)
    typeof(s.metadata) === typeof(m) && isequal(s.metadata, m) ||
        throw(ArgumentError("CUDA hybrid Cartesian Fourier metadata differs"))
    _ch_keys(s.runtime, _CH_RUNTIME_KEYS)
    all(v -> v isa String && !isempty(v), values(s.runtime)) ||
        throw(ArgumentError("invalid Cartesian CUDA provenance"))
    s.initialized === true && s.time isa T && s.primed isa Bool ||
        throw(ArgumentError("invalid Cartesian hybrid clock"))
    _cx_phase(s.time, s.step, s.last_dt, s.primed)
    if !cyclic
        _ch_rk4_clock(s.time, s.step, s.last_dt, c.NB)
        s.primed && _cx_interval(T, s.last_dt, c.NB)
    end
    _cx_check_rates(st, s.step, s.last_dt, get(s, :last_dissipation, nothing))
    s.velocity_phase === (s.primed ? :integer_fields_half_velocity : :loaded_integer) &&
        s.velocity_offset === (s.primed ? -s.last_dt / 2 : zero(T)) ||
        throw(ArgumentError("invalid Cartesian hybrid velocity phase"))
    arrays = _cx_host_particles(s.species, c, Val(D), T)
    any(r -> any(>(0), r.weight), s.species) ||
        throw(ArgumentError("CUDA hybrid requires positive weight"))
    f = s.fields
    _ch_keys(f, _CH_FIELD_KEYS)
    components = _cx_cgl(c) ? 3 : D
    all(a -> a isa NTuple{3,Array{T,D}}, (f.ui, f.B, f.E, f.J)) &&
        f.gradp isa NTuple{components,Array{T,D}} ||
        throw(ArgumentError("invalid CUDA hybrid vector fields"))
    fields = _ch_field_arrays(f)
    all(a -> a isa Array{T,D} && size(a) == c.n, fields) ||
        throw(ArgumentError("invalid CUDA hybrid field storage"))
    _ch_host_supported(fields)
    minimum(f.n) >= c.nfloor && minimum(f.ninv) > 0 && minimum(f.pe) >= 0 ||
        throw(ArgumentError("invalid CUDA hybrid density or pressure"))
    append!(arrays, fields)
    if direct || _cx_pressure_carry(c)
        s.Eforce isa NTuple{3,Array{T,D}} && all(a -> size(a) == c.n, s.Eforce) ||
            throw(ArgumentError("invalid Cartesian ideal force"))
        _ch_host_supported(s.Eforce)
        append!(arrays, s.Eforce)
    end
    _cx_cgl(c) && _cx_cgl_validate!(arrays, s, c, T, D)
    if _cx_compensated(c) && !_cx_cgl(c)
        _cx_host_offsets!(arrays, s.offsets, s.species, c.L, s.primed, Val(D))
    end
    if _cx_live(c)
        r = s.opening
        if _cx_pressure_carry(c)
            _ch_keys(r, (:B, :pe, :n, :ui, :pressure_error))
            r.pressure_error isa Array{Float64,D} &&
                s.pressure_error isa Array{Float64,D} &&
                size(s.pressure_error) == c.n ||
                throw(ArgumentError("invalid Cartesian pressure accumulators"))
            _ch_host_supported((s.pressure_error,))
            push!(arrays, s.pressure_error)
        else
            _ch_keys(r, (:B, :pe, :n, :ui))
        end
        r.B isa NTuple{3,Array{T,D}} &&
            r.ui isa NTuple{3,Array{T,D}} &&
            r.n isa Array{T,D} &&
            r.pe isa Array{T,D} || throw(ArgumentError("invalid Cartesian pressure history"))
        opening = _cx_opening_arrays(r)
        all(a -> size(a) == c.n, opening) && minimum(r.n) >= c.nfloor && minimum(r.pe) >= 0 ||
            throw(ArgumentError("invalid opening moments or pressure"))
        _ch_host_supported(opening)
        # The original pressure was loaded at grid precision. No integration
        # has contributed low bits to the opening of the very first step.
        if _cx_pressure_carry(c) && s.step <= 1
            all(isequal(0.0), r.pressure_error) ||
                throw(ArgumentError("invalid initial Cartesian pressure accumulator"))
        end
        append!(arrays, opening)
    end
    if _cx_mixture(c)
        r = s.friction
        _ch_keys(r, (:field, :parts, :slips))
        m = length(c.scalars)
        r.field isa NTuple{3,Array{T,D}} &&
            r.parts isa NTuple{m,Array{T,D}} &&
            r.slips isa NTuple{m,NTuple{3,Array{T,D}}} ||
            throw(ArgumentError("invalid Cartesian CUDA species drag"))
        drag = _cx_drag_arrays(r)
        all(a -> size(a) == c.n, drag) && all(a -> all(>(zero(T)), a), r.parts) ||
            throw(ArgumentError("invalid Cartesian CUDA drag storage or share"))
        _ch_host_supported(drag)
        append!(arrays, drag)
    end
    _CH._particle_arrays_overlap(arrays) &&
        throw(ArgumentError("CUDA hybrid checkpoint arrays overlap"))
    return nothing
end

# Replay charge from the same chart as production, including when a
# restore replaces every array with a different particle count.
function _cx_checkpoint_rows(st, species, motion)
    _cx_compensated(st.configuration) || return species
    return map(species, motion) do ps, m
        (; x = _cx_chart(st, ps.x, m, :accepted), ps.v, ps.weight, ps.q)
    end
end

_CH._validate_checkpoint_state(s, st::_CartesianHybrid) = _cx_host_state(s, st)
function _CH._checkpoint_state(st::_CartesianHybrid, species::AbstractVector)
    saved = _ch_snapshot_locked(st, species)
    _ch_scope(st) do
        rows = _cx_checkpoint_rows(st, species, st.motion)
        _cx_replay_charges!(st, rows, st.fields)
        st.primed || _ch_replay_initial_velocity!(st, rows, st.fields, st.g.volume)
    end
    return saved
end

function _ch_snapshot_locked(st::_CartesianHybrid, species; cyclic_B = nothing)
    return _ch_scope(st) do
        cyclic = cyclic_B !== nothing
        _cx_boundary(st, species; cyclic)
        # CAM-CL permits a pending edit to public B. Its carried force
        # still belongs to the last published cyclic pair average.
        fields = cyclic ? (; st.fields..., B = cyclic_B) : st.fields
        _cx_replay!(st, fields, st.last_dt, st.last_policy, st.last_dissipation)
        metadata = _cx_metadata(st)
        saved = (
            integrator = cyclic ? :cuda_camcl_cartesian_core : :cuda_hybrid_cartesian,
            schema = _cx_schema(st.configuration),
            policy = st.last_policy,
            configuration = _cx_recoil_configuration(
                st,
                _cx_ngp_configuration(st, _ch_fft_configuration(st)),
            ),
            metadata = metadata,
            initialized = st.initialized,
            primed = st.primed,
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            interval_policy = _CH_INTERVAL_POLICY,
            velocity_phase = st.primed ? :integer_fields_half_velocity : :loaded_integer,
            velocity_offset = st.primed ? -st.last_dt / 2 : zero(st.dt),
            species = map(_ch_host_particle, st.species),
            fields = _ch_host_fields(st.fields),
            floor_count = 0,
            runtime = _ch_runtime(st),
        )
        if _cx_live(st.configuration)
            a = st.fields.opening
            opening = (B = map(Array, a.B), pe = Array(a.pe), n = Array(a.n), ui = map(Array, a.ui))
            saved = (; saved..., opening)
            if haskey(a, :pressure_error)
                opening = (; opening..., pressure_error = Array(a.pressure_error))
                saved = (;
                    saved...,
                    opening,
                    pressure_error = Array(st.fields.pressure_error),
                    Eforce = map(Array, st.fields.Eforce),
                )
            end
        elseif _cx_cgl(st.configuration)
            saved = (; saved..., gyrotropic = _cx_cgl_host(st))
        end
        if _cx_diffusive(st.configuration)
            saved = (; saved..., last_dissipation = st.last_dissipation)
        end
        if _cx_mixture(st.configuration)
            r = st.fields.friction
            friction = (
                field = map(Array, r.field),
                parts = map(Array, r.parts),
                slips = map(slip -> map(Array, slip), r.slips),
            )
            saved = (; saved..., friction)
        end
        if _cx_prescribed_recoil(st.configuration) && !st.legacy_recoil
            saved = (; saved..., Eforce = map(Array, st.fields.Eforce))
        end
        if _cx_compensated(st.configuration) && !_cx_cgl(st.configuration)
            offsets = map(m -> map(Array, m.offsets.accepted), st.motion)
            saved = (; saved..., offsets)
        end
        _cx_host_state(saved, st; cyclic)
        return saved
    end
end

_CH._restore_checkpoint_state!(st::_CartesianHybrid, species::AbstractVector, s) =
    _cx_restore!(st, species, s)

function _cx_restore!(
    st::_CartesianHybrid{D,T,P},
    species::AbstractVector,
    s;
    cyclic_B = nothing,
) where {D,T,P}
    legacy = _ch_saved_fourier(s)
    prepared = _ch_fourier_scope(st, legacy) do
        _cx_storage(st, species)
        _cx_metadata(st)
        _cx_host_state(s, st; cyclic = cyclic_B !== nothing)
        rows = P[
            _CH.ParticleSet{D,T}(
                map(_ch_device_vector, r.x),
                map(_ch_device_vector, r.v),
                _ch_device_vector(r.weight),
                _ch_device_vector(r.id),
                _ch_device_vector(r.tag),
                r.q,
                r.m,
            ) for r in s.species
        ]
        _cx_values(st, rows)
        motion = [_cx_motion(Val(D), T, length(ps.weight), st.configuration) for ps in rows]
        if T === Float32 && (_cx_cgl(st.configuration) || _cx_compensated(st.configuration))
            parts = _cx_cgl(st.configuration) ? s.gyrotropic.offsets : s.offsets
            for (m, offsets) in zip(motion, parts)
                foreach(copyto!, m.offsets.accepted, offsets)
            end
        end
        foreach(copyto!, _ch_field_arrays(st.candidate), _ch_field_arrays(s.fields))
        if _cx_mixture(st.configuration)
            foreach(copyto!, _cx_drag_arrays(st.candidate.friction), _cx_drag_arrays(s.friction))
        end
        if _cx_cgl(st.configuration)
            foreach(copyto!, _cx_cgl_arrays(st.candidate.gyrotropic), _cx_cgl_arrays(s.gyrotropic))
        end
        _cx_field_values(st, st.candidate)
        populations = _cx_checkpoint_rows(st, rows, motion)
        old = _cx_prescribed_recoil(st.configuration) && !haskey(s.configuration, :recoil)
        _cx_ngp_scope(st, _cx_saved_ngp(st, s)) do
            _cx_replay_charges!(st, populations, st.candidate, old)
            s.primed || _ch_replay_initial_velocity!(st, populations, st.candidate, st.g.volume)
        end
        if _cx_live(st.configuration)
            foreach(copyto!, _cx_opening_arrays(st.candidate.opening), _cx_opening_arrays(s.opening))
            if haskey(st.candidate, :pressure_error)
                copyto!(st.candidate.pressure_error, s.pressure_error)
            end
        end
        haskey(s, :Eforce) && foreach(copyto!, st.candidate.Eforce, s.Eforce)
        fields = cyclic_B === nothing ? st.candidate : (; st.candidate..., B = cyclic_B)
        _cx_replay!(st, fields, s.last_dt, s.policy, get(s, :last_dissipation, nothing), old)
        CUDA.synchronize(st.stream)
        (
            rows,
            Tuple[_cx_binding(ps) for ps in rows],
            motion,
            s.time,
            s.step,
            s.last_dt,
            get(s, :last_dissipation, nothing),
            s.policy,
        )
    end
    st.rounded_ngp = _cx_saved_ngp(st, s)
    st.legacy_recoil = _cx_prescribed_recoil(st.configuration) && !haskey(s.configuration, :recoil)
    st.fourier.legacy[] = legacy
    return _cx_commit!(st, prepared...)
end
