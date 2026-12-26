const _MYE_CHECKPOINT_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :time,
    :step,
    :species,
    :fields,
    :previous,
    :previous_velocity,
    :last_impulse,
    :runtime,
)

_mye_schema(::_MES.CIC) = 1
_mye_schema(::_MES.TSC) = 2
_mye_schema(::_MES.PCS) = 3
_mye_schema(st::_ResidentMetalYeeEM) = _mye_schema(st.shape) + (st.cycles === nothing ? 0 : 3)

function _mye_validate_host_fields(f, n)
    _mvm_checkpoint_record(f, (:E, :B, :rho); owner = _MYE_CONTEXT)
    f.E isa NTuple{3,Vector{Float32}} && f.B isa NTuple{2,Vector{Float32}} ||
        throw(ArgumentError("$_MYE_CONTEXT checkpoint field inventory differs"))
    arrays = (f.E..., f.B..., f.rho)
    _mes_host_physical(arrays, n; owner = _MYE_CONTEXT)
    return arrays
end

function _mye_host_impulse(impulse, n)
    impulse isa NTuple{3,Vector{Float32}} ||
        throw(ArgumentError("$_MYE_CONTEXT checkpoint requires three ordinary impulse vectors"))
    _mes_host_physical(impulse, n; owner = _MYE_CONTEXT)
    return nothing
end

function _MES._validate_checkpoint_state(s, st::_ResidentMetalYeeEM)
    keys =
        st.cycles === nothing ? _MYE_CHECKPOINT_KEYS : (_MYE_CHECKPOINT_KEYS..., :subcycle_history)
    _mvm_checkpoint_record(s, keys; owner = _MYE_CONTEXT)
    s.integrator === :metal_yee_em_d1 &&
        s.schema === _mye_schema(st) &&
        s.phase === :synchronized_integer ||
        throw(ArgumentError("$_MYE_CONTEXT checkpoint family, schema or phase differs"))
    cfg = st.configuration
    typeof(s.configuration) === typeof(cfg) && isequal(s.configuration, cfg) ||
        throw(ArgumentError("$_MYE_CONTEXT checkpoint fixed configuration differs"))
    _MES._validate_checkpoint_clock_state(s, Float32)
    isequal(s.time, _MES._fixed_step_replayed_time(cfg.dt, s.step)) ||
        throw(ArgumentError("$_MYE_CONTEXT checkpoint clock differs from its fixed step history"))
    _mvm_checkpoint_record(s.runtime, (:julia, :metal, :device); owner = _MYE_CONTEXT)
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("$_MYE_CONTEXT checkpoint requires runtime provenance strings"))
    n = only(cfg.n)
    _mye_host_impulse(s.last_impulse, n)
    arrays = AbstractArray[
        _mye_validate_host_fields(s.fields, n)...,
        _mye_validate_host_fields(s.previous, n)...,
        s.last_impulse...,
    ]
    if st.cycles !== nothing
        _yee_validate_fine!(
            arrays,
            s,
            _mye_validate_host_fields,
            _mye_host_impulse,
            _mes_supported,
            _MYE_CONTEXT,
        )
    end
    s.species isa Vector &&
        s.previous_velocity isa Vector &&
        length(s.species) == length(s.previous_velocity) == length(cfg.species) ||
        throw(ArgumentError("$_MYE_CONTEXT checkpoint population inventory differs"))
    for (i, p) in enumerate(s.species)
        _mvm_checkpoint_record(p, _MES_PARTICLE_KEYS; owner = _MYE_CONTEXT)
        p.q isa Float32 && p.m isa Float32 && isequal((p.q, p.m), cfg.species[i]) ||
            throw(ArgumentError("$_MYE_CONTEXT saved original particle factors differ"))
        prior = s.previous_velocity[i]
        p.x isa Tuple{Vector{Float32}} &&
            p.v isa NTuple{3,Vector{Float32}} &&
            p.weight isa Vector{Float32} &&
            prior isa NTuple{3,Vector{Float32}} ||
            throw(ArgumentError("$_MYE_CONTEXT checkpoint requires ordinary CPU particle vectors"))
        count = length(p.weight)
        0 <= count <= _MES_PARTICLE_LIMIT || throw(
            ArgumentError("$_MYE_CONTEXT checkpoint particle count exceeds the Metal index range"),
        )
        physical = (p.x..., p.v..., p.weight, prior...)
        _mes_host_physical(physical, count; owner = _MYE_CONTEXT)
        _mes_host_vector(p.id, UInt64, count)
        _mes_host_vector(p.tag, UInt32, count)
        all(x -> 0 <= x < only(cfg.L), only(p.x)) && all(>=(0), p.weight) ||
            throw(ArgumentError("$_MYE_CONTEXT checkpoint positions or weights are invalid"))
        if iszero(s.step)
            isequal(p.v, prior) ||
                throw(ArgumentError("$_MYE_CONTEXT initial velocity history differs"))
        end
        append!(arrays, (physical..., p.id, p.tag))
    end
    if iszero(s.step)
        isequal(s.fields, s.previous) && all(a -> all(iszero, a), s.last_impulse) ||
            throw(ArgumentError("$_MYE_CONTEXT initial field history or source impulse differs"))
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _MES._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("$_MYE_CONTEXT checkpoint physical storage overlaps"))
    end
    return nothing
end

_mye_download(f) = (E = map(Array, f.E), B = map(Array, f.B), rho = Array(f.rho))
_mye_upload(f) = _MetalYeeEMFields(map(_mes_upload, f.E), map(_mes_upload, f.B), _mes_upload(f.rho))

function _mye_snapshot_locked(st)
    _mye_validate_clock(st)
    return _mes_batch() do
        version = Base.pkgversion(Metal)
        version isa VersionNumber ||
            throw(ArgumentError("$_MYE_CONTEXT runtime provenance is unavailable"))
        saved = (
            integrator = :metal_yee_em_d1,
            schema = _mye_schema(st),
            configuration = st.configuration,
            phase = :synchronized_integer,
            time = st.time,
            step = st.step,
            species = [_mes_snapshot_particle(ps) for ps in st.species],
            fields = _mye_download(st.fields),
            previous = _mye_download(st.previous),
            previous_velocity = [map(Array, v) for v in st.previous_velocity],
            last_impulse = map(Array, st.last_impulse),
            runtime = (
                julia = string(VERSION),
                metal = string(version),
                device = string(st.device),
            ),
        )
        if st.cycles !== nothing
            fine = _yee_download_fine(st.cycles.accepted, st.step, _mye_download)
            saved = merge(saved, (subcycle_history = fine,))
        end
        _MES._validate_checkpoint_state(saved, st)
        return saved
    end
end

"""
    metal_yee_em_host_snapshot(st)

Explicitly copy the completed fields, particles, preceding fields and
velocities, and the accepted integrated trajectory current to detached CPU
storage. The constant axial magnetic field is in the configuration.
"""
function _MES.metal_yee_em_host_snapshot(st::_ResidentMetalYeeEM)
    return _mye_operation(st) do
        _mye_snapshot_locked(st)
    end
end

"""
    metal_yee_em_host_diagnostics(st)

Measure Gauss, trajectory continuity, longitudinal Ampère consistency and
the work/energy accounts from one explicit host snapshot.
"""
function _MES.metal_yee_em_host_diagnostics(st::_ResidentMetalYeeEM)
    s = _MES.metal_yee_em_host_snapshot(st)
    cfg, f, previous, I = s.configuration, s.fields, s.previous, s.last_impulse
    Q = _MES._exact_rational
    n, dx = only(cfg.n), Q(only(cfg.dx))
    mean_charge = _MES._exact_float_sum(f.rho) / n
    previous_mean_charge = _MES._exact_float_sum(previous.rho) / n
    gauss = continuity = ampere = zero(Rational{BigInt})
    for i in eachindex(f.rho)
        j = _mes_previous(i, n)
        impulse, Ex = Q(I[1][i]), Q(f.E[1][i])
        gauss = max(gauss, abs((Ex - Q(f.E[1][j])) / dx - Q(f.rho[i]) + mean_charge))
        continuity =
            max(continuity, abs(Q(f.rho[i]) - Q(previous.rho[i]) + (impulse - Q(I[1][j])) / dx))
        ampere = max(ampere, abs(Ex - Q(previous.E[1][i]) + impulse))
    end
    particles = _MES.ParticleSet{1,Float32}[
        _MES.ParticleSet{1,Float32}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m) for p in s.species
    ]
    old_particles = _MES.ParticleSet{1,Float32}[
        _MES.ParticleSet{1,Float32}(p.x, v, p.weight, p.id, p.tag, p.q, p.m) for
        (p, v) in zip(s.species, s.previous_velocity)
    ]
    kinetic = _MES._kinetic_energy_rational(particles)
    delta_kinetic = kinetic - _MES._kinetic_energy_rational(old_particles)
    c2 = Q(cfg.c)^2
    axial_square = n * Q(cfg.Bx)^2
    E2, B2 = _MES._field_square_sum_exact(f.E), _MES._field_square_sum_exact(f.B) + axial_square
    old_E2 = _MES._field_square_sum_exact(previous.E)
    old_B2 = _MES._field_square_sum_exact(previous.B) + axial_square
    field = dx * (E2 + c2 * B2) / 2
    delta_field = dx * ((E2 - old_E2) + c2 * (B2 - old_B2)) / 2
    modified = _mvm_modified_energy(E2, B2, (f.E[2], f.E[3]), cfg)
    old_modified = _mvm_modified_energy(old_E2, old_B2, (previous.E[2], previous.E[3]), cfg)
    fine = st.cycles === nothing ? nothing : _yee_fine_report(s, Q, _MES._yee_source_work_rational)
    work =
        fine === nothing ? _MES._yee_source_work_rational(previous.E, f.E, I, only(cfg.dx)) :
        fine.last_fine_source_work
    result = (
        time = s.time,
        step = s.step,
        phase = s.phase,
        kinetic_energy = kinetic,
        field_energy = field,
        total_energy = kinetic + field,
        modified_field_energy = modified,
        represented_raw_charge = dx * n * mean_charge,
        unresolved_mean_charge = mean_charge,
        last_raw_charge_change = dx * n * (mean_charge - previous_mean_charge),
        projected_gauss_error = gauss,
        last_charge_continuity_error = continuity,
        last_longitudinal_ampere_error = ampere,
        last_source_work = work,
        last_field_change = delta_field,
        last_kinetic_change = delta_kinetic,
        last_field_work_residual = delta_field + work,
        last_modified_field_work_residual = modified - old_modified + work,
        last_particle_work_residual = delta_kinetic - work,
        last_total_energy_change = delta_field + delta_kinetic,
    )
    fine === nothing || (result = merge(result, fine))
    st.shape isa _MES.CIC && return result
    return (; result..., shape = _mye_shape_tag(st.shape))
end

function _mye_check_substep!(st, previous, fields, impulse, n)
    replay = st.candidate
    _mye_field_step!(st, replay, impulse, previous)
    for (accepted, candidate) in zip((fields.E..., fields.B...), (replay.E..., replay.B...))
        _mes_launch!(st, _mes_check_field_phase!, n, accepted, candidate)
    end
    return nothing
end

function _mye_restore_locked!(st, s)
    _MES._validate_checkpoint_state(s, st)
    prepared = _mes_batch() do
        particles = _MESParticle[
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
        counts = Int[length(p.weight) for p in particles]
        motion = map(_mye_motion, counts)
        cycles = _yee_restore_cycles(
            st.cycles,
            s,
            counts,
            _mye_upload,
            _mes_upload,
            _mye_position_velocity,
        )
        previous_velocity = _MYEVector[map(_mes_upload, v) for v in s.previous_velocity]
        fields, previous = _mye_upload(s.fields), _mye_upload(s.previous)
        impulse = map(_mes_upload, s.last_impulse)
        n = only(st.configuration.n)
        fill!(st.flag, UInt32(0))
        _mye_validate_phase_particles!(st, particles)
        _mes_launch!(
            st,
            _mes_validate_fields!,
            n,
            (_mye_arrays(fields)..., _mye_arrays(previous)..., impulse...),
        )
        for v in previous_velocity
            _mes_launch!(st, _mes_validate_fields!, length(v[1]), v)
        end
        # The seed and the first completed interval retain the initial
        # field. Reuse the saved charge to avoid repeating atomic deposits.
        if s.step <= 1
            replay = st.candidate.E[1]
            _mye_initial_Ex!(st, replay, previous.rho)
            _mes_launch!(st, _mes_check_field_phase!, n, previous.E[1], replay)
        end
        if !iszero(s.step) && cycles !== nothing
            opening = previous
            for (k, fine_impulse) in enumerate(cycles.accepted.impulses)
                closing = k == st.configuration.subcycles ? fields : cycles.accepted.fields[k]
                _mye_check_substep!(st, opening, closing, fine_impulse, n)
                opening = closing
            end
        elseif !iszero(s.step)
            _mye_check_substep!(st, previous, fields, impulse, n)
        end
        _mes_ready!(st, "restored synchronized phase"; owner = _MYE_CONTEXT)
        binding = _MESBinding[_mes_binding(p) for p in particles]
        (;
            fields,
            previous,
            candidate = st.fields,
            previous_velocity,
            motion,
            binding,
            impulse,
            cycles,
            time = s.time,
            step = s.step,
        )
    end
    return _mye_publish!(st, prepared)
end

function _MES.save_checkpoint(path::AbstractString, st::_ResidentMetalYeeEM)
    return _mye_operation(st) do
        _MES._save_checkpoint(path, st, _mye_snapshot_locked(st))
    end
end

function _MES.load_checkpoint!(st::_ResidentMetalYeeEM, path::AbstractString)
    return _mye_operation(st) do
        _mye_restore_locked!(st, Serialization.deserialize(path))
    end
end

function _MES.archive_run(
    path::AbstractString,
    st::_ResidentMetalYeeEM;
    normalization::AbstractString = "epsilon0=1, mu0=1/c^2",
    kwargs...,
)
    return _mye_operation(st) do
        _MES._archive_run(path, st, _mye_snapshot_locked(st); normalization, kwargs...)
    end
end

function _MES.load_archive!(st::_ResidentMetalYeeEM, path::AbstractString)
    return _mye_operation(st) do
        _mye_restore_locked!(st, _MES.load_run(path).state)
    end
end
