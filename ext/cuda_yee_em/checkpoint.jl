include("charge_replay.jl")

const _CYE_PAYLOAD_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :gauss_multiplier,
    :phase,
    :initialized,
    :time,
    :step,
    :last_dt,
    :species,
    :fields,
    :previous,
    :previous_velocity,
    :last_impulse,
    :runtime,
)

function _cye_device_multiplier(st)
    expected = _cye_gauss_multiplier(only(st.g.n), only(st.g.dx))
    isequal(Array(st.g.ik), expected) && st.g.gain == maximum(abs, expected) ||
        throw(ArgumentError("CUDA Yee EM resident Gauss multiplier differs from its configuration"))
    return expected
end

function _cye_host_field_arrays(fields, n, T = Float64)
    _ch_keys(fields, (:E, :B, :rho))
    fields.E isa NTuple{3,Vector{T}} && fields.B isa NTuple{3,Vector{T}} ||
        throw(ArgumentError("CUDA Yee EM checkpoint fields require three ordinary CPU vectors"))
    arrays = (fields.E..., fields.B..., fields.rho)
    foreach(a -> _ch_host_vector(a, T, n), arrays)
    _ch_host_supported(arrays)
    all(==(first(fields.B[1])), fields.B[1]) ||
        throw(ArgumentError("CUDA Yee EM checkpoint longitudinal B is nonconstant"))
    return arrays
end

function _cye_validate_field_stage(previous, fields, impulse, cfg, n)
    old_e, old_b = previous.E, previous.B
    new_e, new_b = fields.E, fields.B
    magnetic, electric = cfg.magnetic_factor, cfg.electric_factor
    isequal(new_b[1], old_b[1]) ||
        throw(ArgumentError("CUDA Yee EM stored Bx changes across a completed step"))

    # Same separately rounded operations as the device rows. Carry the
    # previous centered B pair through the ring to replay without scratch.
    previous_y = old_b[2][n] + magnetic * (old_e[3][1] - old_e[3][n])
    previous_z = old_b[3][n] - magnetic * (old_e[2][1] - old_e[2][n])
    for i in eachindex(new_e[1])
        j = _cye_next(i, n)
        centered_y = old_b[2][i] + magnetic * (old_e[3][j] - old_e[3][i])
        centered_z = old_b[3][i] - magnetic * (old_e[2][j] - old_e[2][i])
        x = _ch_zero(impulse[1][i]) ? old_e[1][i] : old_e[1][i] - impulse[1][i]
        y = (old_e[2][i] - electric * (centered_z - previous_z)) - impulse[2][i]
        z = (old_e[3][i] + electric * (centered_y - previous_y)) - impulse[3][i]
        isequal((x, y, z), (new_e[1][i], new_e[2][i], new_e[3][i])) || throw(
            ArgumentError(
                "CUDA Yee EM electric receipt differs from the stored impulse and prior fields",
            ),
        )
        by = centered_y + magnetic * (new_e[3][j] - new_e[3][i])
        bz = centered_z - magnetic * (new_e[2][j] - new_e[2][i])
        isequal((by, bz), (new_b[2][i], new_b[3][i])) || throw(
            ArgumentError(
                "CUDA Yee EM magnetic receipt differs from the two stored electric phases",
            ),
        )
        previous_y, previous_z = centered_y, centered_z
    end
    return nothing
end

function _cye_validate_field_receipt(s, n)
    if iszero(s.step)
        isequal(s.fields, s.previous) && all(a -> all(iszero, a), s.last_impulse) || throw(
            ArgumentError("unstepped CUDA Yee EM requires matching prior fields and zero impulse"),
        )
    elseif hasproperty(s, :subcycle_history)
        previous = s.previous
        for (k, impulse) in enumerate(s.subcycle_history.impulses)
            fields = k == s.configuration.subcycles ? s.fields : s.subcycle_history.fields[k]
            _cye_validate_field_stage(previous, fields, impulse, s.configuration, n)
            previous = fields
        end
    else
        _cye_validate_field_stage(s.previous, s.fields, s.last_impulse, s.configuration, n)
    end
    return nothing
end

function _cye_host_impulse(impulse, n, T = Float64)
    impulse isa NTuple{3,Vector{T}} ||
        throw(ArgumentError("CUDA Yee EM checkpoint requires three CPU impulse vectors"))
    foreach(a -> _ch_host_vector(a, T, n), impulse)
    _ch_host_supported(impulse)
    return nothing
end

_cye_schema(::_CH.CIC) = 1
_cye_schema(::_CH.TSC) = 2
_cye_schema(::_CH.PCS) = 3
_cye_schema(st::_ResidentCUDAYeeEM) =
    _cye_schema(st.shape) +
    (st.cycles === nothing ? 0 : 3) +
    (_cye_rel_policy(st.configuration) === nothing ? 0 : 6) +
    (st.projection === nothing ? 0 : 12) +
    (_cye_particle_certificate(st.configuration) ? 24 : 0) +
    (st.dt isa Float32 ? 48 : 0)

function _cye_host_subluminal(v, c)
    for i in eachindex(v[1])
        vx, vy, vz = v[1][i], v[2][i], v[3][i]
        max(abs(vx), abs(vy), abs(vz)) < c ||
            throw(ArgumentError("CUDA Yee EM checkpoint velocity is outside the subluminal cone"))
        x, y, z = vx / c, vy / c, vz / c
        (x * x + y * y) + z * z <= _CYE_MAX_BETA2 ||
            throw(ArgumentError("CUDA Yee EM checkpoint velocity cannot resolve a subluminal gap"))
    end
    return nothing
end

function _cye_host_state(s, st)
    T = typeof(st.dt)
    keys = st.cycles === nothing ? _CYE_PAYLOAD_KEYS : (_CYE_PAYLOAD_KEYS..., :subcycle_history)
    relativistic = _cye_rel_policy(st.configuration) !== nothing
    replay = _cye_orbit_replay(st.configuration)
    replay && (keys = (keys..., :previous_position))
    T === Float32 && (keys = (keys..., :offsets, :previous_offsets))
    st.projection === nothing || (keys = (keys..., :raw_longitudinal))
    _ch_keys(s, keys)
    s.integrator === :cuda_yee_em_d1 &&
        s.schema === _cye_schema(st) &&
        s.phase === :synchronized_integer ||
        throw(ArgumentError("unsupported CUDA Yee EM checkpoint family, schema or phase"))
    typeof(s.configuration) === typeof(st.configuration) &&
        isequal(s.configuration, st.configuration) ||
        throw(ArgumentError("CUDA Yee EM checkpoint fixed configuration differs"))
    n = only(st.g.n)
    _ch_host_vector(s.gauss_multiplier, ComplexF64, n)
    isequal(s.gauss_multiplier, _cye_gauss_multiplier(n, only(st.g.dx))) ||
        throw(ArgumentError("CUDA Yee EM checkpoint staggered Gauss metadata differs"))
    _cye_phase(s.initialized, s.time, s.step, s.last_dt, st.dt)
    _ch_keys(s.runtime, _CH_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("CUDA Yee EM checkpoint runtime provenance must be strings"))
    s.species isa Vector &&
        s.previous_velocity isa Vector &&
        length(s.species) == length(s.previous_velocity) == length(st.species) ||
        throw(ArgumentError("CUDA Yee EM checkpoint ordered populations differ"))
    if replay
        s.previous_position isa Vector && length(s.previous_position) == length(s.species) ||
            throw(ArgumentError("CUDA Yee EM checkpoint opening population layout differs"))
    end
    if T === Float32
        for rows in (s.offsets, s.previous_offsets)
            rows isa Vector{Vector{Float64}} && length(rows) == length(s.species) ||
                throw(ArgumentError("CUDA Yee EM checkpoint displacement layout differs"))
        end
    end
    fields = _cye_host_field_arrays(s.fields, n, T)
    previous = _cye_host_field_arrays(s.previous, n, T)
    _cye_host_impulse(s.last_impulse, n, T)
    arrays = AbstractArray[fields..., previous..., s.last_impulse..., s.gauss_multiplier]
    if st.cycles !== nothing
        _yee_validate_fine!(
            arrays,
            s,
            (f, k) -> _cye_host_field_arrays(f, k, T),
            (j, k) -> _cye_host_impulse(j, k, T),
            _ch_supported,
            "CUDA Yee EM",
        )
    end
    st.projection === nothing || _cye_projection_history!(arrays, s, n)
    _cye_validate_field_receipt(s, n)
    for (i, ps) in enumerate(s.species)
        _ch_keys(ps, _CH_PARTICLE_KEYS)
        q, m, _ = st.configuration.factors[i]
        ps.q isa T && ps.m isa T && isequal((ps.q, ps.m), (q, m)) ||
            throw(ArgumentError("CUDA Yee EM checkpoint original particle factors differ"))
        ps.weight isa Vector{T} ||
            throw(ArgumentError("CUDA Yee EM checkpoint weights require ordinary CPU vectors"))
        count = length(ps.weight)
        0 <= count <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA Yee EM checkpoint particle count exceeds its index range"))
        old = s.previous_velocity[i]
        ps.x isa Tuple{Vector{T}} && ps.v isa NTuple{3,Vector{T}} && old isa NTuple{3,Vector{T}} ||
            throw(
                ArgumentError(
                    "CUDA Yee EM checkpoint particle coordinates require ordinary CPU vectors",
                ),
            )
        physical = (ps.x..., ps.v..., ps.weight, old...)
        foreach(a -> _ch_host_vector(a, T, count), physical)
        _ch_host_vector(ps.id, UInt64, count)
        _ch_host_vector(ps.tag, UInt32, count)
        _ch_host_supported(physical)
        all(x -> 0 <= x < only(st.g.L), only(ps.x)) && all(>=(0), ps.weight) ||
            throw(ArgumentError("CUDA Yee EM checkpoint positions or weights are invalid"))
        if replay
            opening = s.previous_position[i]
            _ch_host_vector(opening, T, count)
            _ch_host_supported((opening,))
            all(x -> 0 <= x < only(st.g.L), opening) ||
                throw(ArgumentError("CUDA Yee EM checkpoint opening position is outside the grid"))
            if relativistic
                _cye_host_subluminal(ps.v, st.c)
                _cye_host_subluminal(old, st.c)
            end
            iszero(s.step) &&
                !isequal(opening, only(ps.x)) &&
                throw(ArgumentError("CUDA Yee EM checkpoint opening position differs from seed"))
            if T === Float32
                for (x, low, primed) in (
                    (only(ps.x), s.offsets[i], s.step > 0),
                    (opening, s.previous_offsets[i], s.step > 1),
                )
                    _ch_host_vector(low, Float64, count)
                    all(j -> _cx_offset_valid(x[j], low[j], only(st.g.L), primed), eachindex(x)) ||
                        throw(ArgumentError("CUDA Yee EM invalid checkpoint displacement"))
                    push!(arrays, low)
                end
            end
            push!(arrays, opening)
        end
        if iszero(s.step)
            isequal(ps.v, old) ||
                throw(ArgumentError("unstepped CUDA Yee EM velocities differ from seed"))
        end
        append!(arrays, (physical..., ps.id, ps.tag))
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("CUDA Yee EM checkpoint arrays must be independent"))
    end
    return nothing
end

_CH._validate_checkpoint_state(s, st::_ResidentCUDAYeeEM) = _cye_host_state(s, st)

_cye_snapshot_fields(f) = (E = map(Array, f.E), B = map(Array, f.B), rho = Array(f.rho))

function _cye_snapshot_locked(st, species; for_write = false)
    return _ces_scope(st) do
        _cye_boundary(st, species)
        multiplier = _cye_device_multiplier(st)
        saved = (
            integrator = :cuda_yee_em_d1,
            schema = _cye_schema(st),
            configuration = st.configuration,
            gauss_multiplier = multiplier,
            phase = :synchronized_integer,
            initialized = st.initialized,
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            species = [_ch_host_particle(ps) for ps in species],
            fields = _cye_snapshot_fields(st.fields),
            previous = _cye_snapshot_fields(st.previous),
            previous_velocity = [map(Array, v) for v in st.previous_velocity],
            last_impulse = map(Array, st.last_impulse),
            runtime = _ch_runtime(st),
        )
        if st.cycles !== nothing
            fine = _yee_download_fine(st.cycles.accepted, st.step, _cye_snapshot_fields)
            saved = merge(saved, (subcycle_history = fine,))
        end
        if st.opening_position !== nothing
            saved = merge(saved, (previous_position = map(Array, st.opening_position.accepted),))
        end
        if st.offsets !== nothing
            saved = merge(
                saved,
                (;
                    offsets = map(Array, st.offsets.accepted),
                    previous_offsets = map(Array, st.offsets.previous),
                ),
            )
        end
        if st.projection !== nothing
            raw = iszero(st.step) ? Vector{typeof(st.dt)}[] : map(Array, st.projection.accepted)
            saved = merge(saved, (raw_longitudinal = raw,))
        end
        _cye_host_state(saved, st)
        if for_write
            _cye_replay_history!(
                st,
                saved,
                species,
                st.motion,
                st.opening_position,
                st.offsets,
                st.previous_velocity,
                st.previous,
                st.fields,
                st.last_impulse,
                st.cycles,
            )
            CUDA.synchronize(st.stream)
        end
        saved
    end
end

"""
    cuda_yee_em_host_snapshot(st, species=st.species)

Explicitly transfer the completed resident particle and field phase and the
accepted prior field, velocity and impulse data used for diagnostics.
"""
function _CH.cuda_yee_em_host_snapshot(st::_ResidentCUDAYeeEM, species::AbstractVector = st.species)
    _ces_acquire(st)
    try
        return _cye_snapshot_locked(st, species)
    finally
        _ces_release(st)
    end
end

"""
    cuda_yee_em_host_diagnostics(st, species=st.species)

Report Gauss, represented charge continuity and longitudinal Ampère errors,
and the exact stored particle, field, and source-work accounts from one
explicit host snapshot. No energy constraint or projection is applied.
"""
function _CH.cuda_yee_em_host_diagnostics(
    st::_ResidentCUDAYeeEM,
    species::AbstractVector = st.species,
)
    s = _CH.cuda_yee_em_host_snapshot(st, species)
    Q = _CH._exact_rational
    f, previous, impulse = s.fields, s.previous, s.last_impulse
    n, dx = only(s.configuration.n), Q(only(s.configuration.dx))
    mean_charge = _CH._exact_float_sum(f.rho) / n
    previous_mean_charge = _CH._exact_float_sum(previous.rho) / n
    gauss = continuity = ampere = zero(Rational{BigInt})
    for i in eachindex(f.rho)
        j = _cye_previous(i, n)
        current = Q(impulse[1][i])
        edge = Q(f.E[1][i])
        gauss = max(gauss, abs((edge - Q(f.E[1][j])) / dx - Q(f.rho[i]) + mean_charge))
        continuity = max(
            continuity,
            abs(Q(f.rho[i]) - Q(previous.rho[i]) + (current - Q(impulse[1][j])) / dx),
        )
        ampere = max(ampere, abs(edge - Q(previous.E[1][i]) + current))
    end
    T = typeof(st.dt)
    populations = _CH.ParticleSet{1,T}[
        _CH.ParticleSet{1,T}(r.x, r.v, r.weight, r.id, r.tag, r.q, r.m) for r in s.species
    ]
    previous_populations = _CH.ParticleSet{1,T}[
        _CH.ParticleSet{1,T}(r.x, old, r.weight, r.id, r.tag, r.q, r.m) for
        (r, old) in zip(s.species, s.previous_velocity)
    ]
    relativistic = _cye_rel_policy(s.configuration) !== nothing
    particle_momentum = nothing
    kinetic, delta_kinetic = if relativistic
        c = s.configuration.c
        stored, momentum = _CH._relativistic_particle_moments(populations, c)
        change = _CH._relativistic_moment_exact(
            populations,
            c,
            Val(0),
            zero(Rational{BigInt}),
            previous_populations,
        )
        all(isfinite, (stored, change, momentum...)) || throw(
            ArgumentError(
                "CUDA Yee EM relativistic particle diagnostics exceed Float64 moment range",
            ),
        )
        particle_momentum = momentum
        Q(stored), Q(change)
    else
        stored = _CH._kinetic_energy_rational(populations)
        stored, stored - _CH._kinetic_energy_rational(previous_populations)
    end
    coefficient = Q(s.configuration.c)^2
    field = _CH._field_energy_rational(f.E, f.B, coefficient, s.configuration.dx)
    delta_field =
        field - _CH._field_energy_rational(previous.E, previous.B, coefficient, s.configuration.dx)
    fine = st.cycles === nothing ? nothing : _yee_fine_report(s, Q, _CH._yee_source_work_rational)
    work =
        fine === nothing ?
        _CH._yee_source_work_rational(previous.E, f.E, impulse, only(s.configuration.dx)) :
        fine.last_fine_source_work
    diagnostics = (
        time = s.time,
        step = s.step,
        phase = s.phase,
        kinetic_energy = kinetic,
        field_energy = field,
        total_energy = kinetic + field,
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
        last_particle_work_residual = delta_kinetic - work,
        last_total_energy_change = delta_field + delta_kinetic,
    )
    fine === nothing || (diagnostics = merge(diagnostics, fine))
    if relativistic
        diagnostics =
            merge(diagnostics, (relativistic = true, particle_momentum = particle_momentum))
    end
    if hasproperty(s, :raw_longitudinal)
        diagnostics = merge(diagnostics, _cye_projection_report(s))
    end
    st.shape isa _CH.CIC && return diagnostics
    return merge(diagnostics, (shape = s.configuration.shape,))
end

_cye_upload_fields(f) =
    _CYEFields(map(_ch_device_vector, f.E), map(_ch_device_vector, f.B), _ch_device_vector(f.rho))

function _cye_replay_fields!(status, actual, expected, count)
    i = _ch_index()
    if i <= count
        @inbounds for d in eachindex(actual)
            isequal(actual[d][i], expected[d][i]) || _ch_flag!(status, 8, i, d)
        end
    end
    return nothing
end

function _cye_check_substep!(st, previous, fields, impulse, n)
    replay = st.candidate
    _cye_field_step!(st, n, previous, replay, impulse)
    _ch_launch!(
        st,
        "Yee EM fine Maxwell replay",
        _cye_replay_fields!,
        n,
        (replay.E..., replay.B...),
        (fields.E..., fields.B...),
    )
    return nothing
end

# Replay physical velocity and position against the accepted field history.
# Maxwell replay binds the stored impulses. Atomic deposition order is not a
# reproducible witness, so the particle replay reads those field stages.
function _cye_replay_particles!(
    st,
    saved,
    restored,
    motion,
    opening,
    offsets,
    velocity,
    old,
    new,
    cycles,
)
    nsteps = get(st.configuration, :subcycles, 1)
    fine = get(st.configuration, :fine_dt, st.dt)
    L, dx = only(st.g.L), only(st.g.dx)
    before = old
    bad_stage, bad_node = 0, 0
    # Reuse one host vector per population for all intermediate deposits.
    positions = nsteps > 1 ? map(similar, saved.previous_position) : nothing
    for k = 1:nsteps
        after = k == nsteps ? new : cycles.accepted.fields[k]
        for (i, w) in enumerate(motion)
            x, v = k == 1 ? (opening[i], velocity[i]) : (w.x, w.v)
            count = length(x)
            if k == 1 || !_ch_zero(st.factors[i].q)
                _cye_kick!(st, w, v, x, before, i, fine)
            end
            _ch_launch!(
                st,
                "Yee EM position replay",
                _cye_replay_drift!,
                count,
                w.x,
                x,
                w.v[1],
                fine,
                L,
                dx,
                _cye_stage_offsets(offsets, i, k; replay = true),
            )
            _ch_zero(st.factors[i].q) || _cye_kick!(st, w, w.v, w.x, after, i, fine)
        end
        if k < nsteps && iszero(bad_node)
            for (x, w) in zip(positions, motion)
                copyto!(x, w.x)
            end
            rho = saved.subcycle_history.fields[k].rho
            bad_node = _cye_charge_mismatch(saved, st, positions, rho)
            iszero(bad_node) || (bad_stage = k)
        end
        before = after
    end
    # Keep an inconsistent trajectory distinguishable from a charge-only edit.
    for (ps, w) in zip(restored, motion)
        _ch_launch!(
            st,
            "Yee EM endpoint replay",
            _cye_replay_fields!,
            length(w.x),
            (w.x, w.v...),
            (only(ps.x), ps.v...),
        )
    end
    if offsets !== nothing
        final = isodd(nsteps) ? offsets.odd : offsets.even
        for (actual, expected) in zip(final, offsets.accepted)
            _ch_launch!(
                st,
                "Yee EM displacement replay",
                _cye_replay_fields!,
                length(actual),
                (actual,),
                (expected,),
            )
        end
    end
    iszero(bad_node) || throw(
        ArgumentError("CUDA Yee EM charge replay disagrees at stage $bad_stage, node $bad_node"),
    )
    return nothing
end

# The writer uses the owner's spare arrays. The reader has new particle
# storage and the same grid scratch. Neither publishes the replay results.
function _cye_replay_history!(
    st,
    saved,
    species,
    motion,
    opening_position,
    offsets,
    previous_velocity,
    previous,
    fields,
    last_impulse,
    cycles,
)
    n = only(st.g.n)
    # Validate the seed deposit before its transform, even near overflow.
    # With a retained orbit, diagnose a bad trajectory before its charges.
    iszero(saved.step) && _cye_validate_saved_charge(saved, st)
    if st.projection !== nothing
        _cye_restore_projection!(st, saved, previous, fields, last_impulse, cycles)
    end
    # The seed and the first completed step both retain the initial
    # field. Replay from stored charge without repeating atomic deposits.
    if saved.step <= 1
        replay = st.candidate
        copyto!(replay.rho, previous.rho)
        _cye_explicit_seed!(st, replay)
        _ch_launch!(
            st,
            "Yee EM initial Gauss replay",
            _cye_replay_fields!,
            n,
            (replay.E[1],),
            (previous.E[1],),
        )
    end
    replay_single = opening_position !== nothing || st.projection !== nothing
    if !iszero(saved.step) && cycles !== nothing
        opening = previous
        for (k, impulse) in enumerate(cycles.accepted.impulses)
            closing = k == st.configuration.subcycles ? fields : cycles.accepted.fields[k]
            _cye_check_substep!(st, opening, closing, impulse, n)
            opening = closing
        end
    elseif !iszero(saved.step) && replay_single
        _cye_check_substep!(st, previous, fields, last_impulse, n)
    end
    if _cye_rel_policy(st.configuration) === nothing
        for v in previous_velocity
            _ch_launch!(st, "Yee EM previous velocity", _ch_vector_values!, length(v[1]), v)
        end
    else
        for v in previous_velocity
            _ch_launch!(
                st,
                "Yee EM previous subluminal velocity",
                _cye_rel_velocities!,
                length(v[1]),
                v,
                st.c,
            )
        end
    end
    if opening_position !== nothing
        iszero(saved.step) || _cye_replay_particles!(
            st,
            saved,
            species,
            motion,
            opening_position.accepted,
            offsets,
            previous_velocity,
            previous,
            fields,
            cycles,
        )
    end
    iszero(saved.step) || _cye_validate_saved_charge(saved, st)
    return nothing
end

_cye_restore_particles(::Type{Float64}, records) = _ch_restore_particles(records)
function _cye_restore_particles(::Type{Float32}, records)
    return _CXParticle{1,Float32}[
        _CH.ParticleSet{1,Float32}(
            map(_ch_device_vector, r.x),
            map(_ch_device_vector, r.v),
            _ch_device_vector(r.weight),
            _ch_device_vector(r.id),
            _ch_device_vector(r.tag),
            r.q,
            r.m,
        ) for r in records
    ]
end

function _cye_restore!(st, species, saved)
    prepared = _ces_scope(st) do
        _cye_storage(st, species; bound = false)
        # The two callers decode a private payload. Validate its original
        # aliases once, then upload to independent device allocations.
        _cye_host_state(saved, st)
        _cye_device_multiplier(st)
        T = typeof(st.dt)
        restored = _cye_restore_particles(T, saved.species)
        counts = Int[length(ps.weight) for ps in restored]
        motion = map(n -> _cye_motion(n, st.configuration), counts)
        offsets = _cye_offsets(st.configuration, counts, saved)
        opening_position = if !_cye_orbit_replay(st.configuration)
            nothing
        else
            _CUDAYeeOpeningPosition(
                map(_ch_device_vector, saved.previous_position),
                map(n -> _cx_array(T, (n,)), counts),
            )
        end
        previous_velocity = [map(_ch_device_vector, v) for v in saved.previous_velocity]
        fields, previous = _cye_upload_fields(saved.fields), _cye_upload_fields(saved.previous)
        last_impulse = map(_ch_device_vector, saved.last_impulse)
        cycles = _yee_restore_cycles(
            st.cycles,
            saved,
            counts,
            _cye_upload_fields,
            _ch_device_vector,
            n -> _cye_position_velocity(n, T),
        )
        arrays = Any[
            _cye_owned(st)...,
            _cye_offset_arrays(offsets)...,
            _cye_arrays(fields)...,
            _cye_arrays(previous)...,
            last_impulse...,
        ]
        for (ps, v, w) in zip(restored, previous_velocity, motion)
            append!(arrays, _cx_binding(ps))
            append!(arrays, v)
            append!(arrays, _cye_arrays(w))
        end
        if cycles !== nothing
            if !iszero(saved.step)
                append!(arrays, _yee_cycle_grid_arrays(cycles.accepted))
            end
            for (x, v) in cycles.alternate
                append!(arrays, (x, v...))
            end
        end
        if opening_position !== nothing
            append!(arrays, opening_position.accepted)
            append!(arrays, opening_position.candidate)
        end
        _ch_independent(arrays)
        _cye_particle_values(st, restored)
        if st.shape isa _CH.PCS
            for ps in restored
                x = only(ps.x)
                _ch_launch!(
                    st,
                    "restored Yee EM PCS chart",
                    _cye_pcs_locations!,
                    length(x),
                    x,
                    only(st.g.L),
                    only(st.g.dx),
                    only(st.g.n),
                )
            end
        end
        _cye_field_values(st, fields)
        _cye_field_values(st, previous)
        n = only(st.g.n)
        _ch_launch!(st, "restored Yee EM impulse", _ch_vector_values!, n, last_impulse)
        _cye_replay_history!(
            st,
            saved,
            restored,
            motion,
            opening_position,
            offsets,
            previous_velocity,
            previous,
            fields,
            last_impulse,
            cycles,
        )
        binding = [_cx_binding(ps) for ps in restored]
        CUDA.synchronize(st.stream)
        (;
            fields,
            previous,
            candidate = st.fields,
            previous_velocity,
            motion,
            last_impulse,
            cycles,
            opening_position,
            offsets,
            counts,
            binding,
            time = saved.time,
            step = saved.step,
            last_dt = saved.last_dt,
        )
    end
    return _cye_commit!(st, prepared)
end

function _CH.save_checkpoint(
    path::AbstractString,
    st::_ResidentCUDAYeeEM,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        return _CH._save_checkpoint(path, st, _cye_snapshot_locked(st, species; for_write = true))
    finally
        _ces_release(st)
    end
end

_CH.load_checkpoint!(st::_ResidentCUDAYeeEM, path::AbstractString) =
    _CH.load_checkpoint!(st, st.species, path)

function _CH.load_checkpoint!(st::_ResidentCUDAYeeEM, species::AbstractVector, path::AbstractString)
    _ces_acquire(st)
    try
        return _cye_restore!(st, species, Serialization.deserialize(path))
    finally
        _ces_release(st)
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDAYeeEM,
    species::AbstractVector = st.species;
    kwargs...,
)
    _ces_acquire(st)
    try
        return _CH._archive_run(
            path,
            st,
            _cye_snapshot_locked(st, species; for_write = true);
            kwargs...,
        )
    finally
        _ces_release(st)
    end
end

_CH.load_archive!(st::_ResidentCUDAYeeEM, path::AbstractString) =
    _CH.load_archive!(st, st.species, path)

function _CH.load_archive!(st::_ResidentCUDAYeeEM, species::AbstractVector, path::AbstractString)
    _ces_acquire(st)
    try
        return _cye_restore!(st, species, _CH.load_run(path).state)
    finally
        _ces_release(st)
    end
end

include("vacuum_checkpoint.jl")
