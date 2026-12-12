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

function _cye_host_field_arrays(fields, n)
    _ch_keys(fields, (:E, :B, :rho))
    fields.E isa NTuple{3,Vector{Float64}} && fields.B isa NTuple{3,Vector{Float64}} ||
        throw(ArgumentError("CUDA Yee EM checkpoint fields require three ordinary CPU vectors"))
    arrays = (fields.E..., fields.B..., fields.rho)
    foreach(a -> _ch_host_vector(a, Float64, n), arrays)
    _ch_host_supported(arrays)
    all(==(first(fields.B[1])), fields.B[1]) ||
        throw(ArgumentError("CUDA Yee EM checkpoint longitudinal B is nonconstant"))
    return arrays
end

function _cye_validate_field_receipt(s, n)
    if iszero(s.step)
        isequal(s.fields, s.previous) && all(a -> all(iszero, a), s.last_impulse) || throw(
            ArgumentError("unstepped CUDA Yee EM requires matching prior fields and zero impulse"),
        )
        return nothing
    end

    old_e, old_b = s.previous.E, s.previous.B
    new_e, new_b, impulse = s.fields.E, s.fields.B, s.last_impulse
    magnetic, electric = s.configuration.magnetic_factor, s.configuration.electric_factor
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

_cye_schema(::_CH.CIC) = 1
_cye_schema(::_CH.TSC) = 2
_cye_schema(::_CH.PCS) = 3

function _cye_host_state(s, st)
    _ch_keys(s, _CYE_PAYLOAD_KEYS)
    s.integrator === :cuda_yee_em_d1 &&
        s.schema === _cye_schema(st.shape) &&
        s.phase === :synchronized_integer ||
        throw(ArgumentError("unsupported CUDA Yee EM checkpoint family, schema or phase"))
    typeof(s.configuration) === typeof(st.configuration) &&
        isequal(s.configuration, st.configuration) ||
        throw(ArgumentError("CUDA Yee EM checkpoint fixed configuration differs"))
    n = only(st.g.n)
    _ch_host_vector(s.gauss_multiplier, ComplexF64, n)
    isequal(s.gauss_multiplier, _cye_gauss_multiplier(n, only(st.g.dx))) ||
        throw(ArgumentError("CUDA Yee EM checkpoint staggered Gauss metadata differs"))
    _ces_phase(s.initialized, s.time, s.step, s.last_dt, st.dt)
    isequal(s.time, _CH._fixed_step_replayed_time(st.dt, s.step)) ||
        throw(ArgumentError("CUDA Yee EM checkpoint time differs from its fixed step history"))
    _ch_keys(s.runtime, _CH_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("CUDA Yee EM checkpoint runtime provenance must be strings"))
    s.species isa Vector &&
        s.previous_velocity isa Vector &&
        length(s.species) == length(s.previous_velocity) == length(st.species) ||
        throw(ArgumentError("CUDA Yee EM checkpoint ordered populations differ"))
    fields = _cye_host_field_arrays(s.fields, n)
    previous = _cye_host_field_arrays(s.previous, n)
    s.last_impulse isa NTuple{3,Vector{Float64}} ||
        throw(ArgumentError("CUDA Yee EM checkpoint requires three CPU impulse vectors"))
    foreach(a -> _ch_host_vector(a, Float64, n), s.last_impulse)
    _ch_host_supported(s.last_impulse)
    _cye_validate_field_receipt(s, n)
    arrays = AbstractArray[fields..., previous..., s.last_impulse..., s.gauss_multiplier]
    for (i, ps) in enumerate(s.species)
        _ch_keys(ps, _CH_PARTICLE_KEYS)
        q, m, _ = st.configuration.factors[i]
        ps.q isa Float64 && ps.m isa Float64 && isequal((ps.q, ps.m), (q, m)) ||
            throw(ArgumentError("CUDA Yee EM checkpoint original particle factors differ"))
        ps.weight isa Vector{Float64} ||
            throw(ArgumentError("CUDA Yee EM checkpoint weights require ordinary CPU vectors"))
        count = length(ps.weight)
        0 <= count <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA Yee EM checkpoint particle count exceeds its index range"))
        old = s.previous_velocity[i]
        ps.x isa Tuple{Vector{Float64}} &&
            ps.v isa NTuple{3,Vector{Float64}} &&
            old isa NTuple{3,Vector{Float64}} || throw(
            ArgumentError(
                "CUDA Yee EM checkpoint particle coordinates require ordinary CPU vectors",
            ),
        )
        physical = (ps.x..., ps.v..., ps.weight, old...)
        foreach(a -> _ch_host_vector(a, Float64, count), physical)
        _ch_host_vector(ps.id, UInt64, count)
        _ch_host_vector(ps.tag, UInt32, count)
        _ch_host_supported(physical)
        all(x -> 0 <= x < only(st.g.L), only(ps.x)) && all(>=(0), ps.weight) ||
            throw(ArgumentError("CUDA Yee EM checkpoint positions or weights are invalid"))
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

function _cye_snapshot_locked(st, species)
    return _ces_scope(st) do
        _cye_boundary(st, species)
        multiplier = _cye_device_multiplier(st)
        saved = (
            integrator = :cuda_yee_em_d1,
            schema = _cye_schema(st.shape),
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
        _cye_host_state(saved, st)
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
    populations = _CH.ParticleSet{1,Float64}[
        _CH.ParticleSet{1,Float64}(r.x, r.v, r.weight, r.id, r.tag, r.q, r.m) for r in s.species
    ]
    previous_populations = _CH.ParticleSet{1,Float64}[
        _CH.ParticleSet{1,Float64}(r.x, old, r.weight, r.id, r.tag, r.q, r.m) for
        (r, old) in zip(s.species, s.previous_velocity)
    ]
    kinetic = _CH._kinetic_energy_rational(populations)
    delta_kinetic = kinetic - _CH._kinetic_energy_rational(previous_populations)
    coefficient = Q(s.configuration.c)^2
    field = _CH._field_energy_rational(f.E, f.B, coefficient, s.configuration.dx)
    delta_field =
        field - _CH._field_energy_rational(previous.E, previous.B, coefficient, s.configuration.dx)
    work = _CH._yee_source_work_rational(previous.E, f.E, impulse, only(s.configuration.dx))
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
    st.shape isa _CH.CIC && return diagnostics
    return merge(diagnostics, (shape = s.configuration.shape,))
end

_cye_upload_fields(f) = _CUDAYeeEMFields(
    map(_ch_device_vector, f.E),
    map(_ch_device_vector, f.B),
    _ch_device_vector(f.rho),
)

function _cye_restore!(st, species, saved)
    prepared = _ces_scope(st) do
        _cye_storage(st, species; bound = false)
        # The two callers decode a private payload. Validate its original
        # aliases once, then upload to independent device allocations.
        _cye_host_state(saved, st)
        _cye_device_multiplier(st)
        restored = _ch_restore_particles(saved.species)
        counts = Int[length(ps.weight) for ps in restored]
        motion = map(_cye_motion, counts)
        previous_velocity = [map(_ch_device_vector, v) for v in saved.previous_velocity]
        fields, previous = _cye_upload_fields(saved.fields), _cye_upload_fields(saved.previous)
        last_impulse = map(_ch_device_vector, saved.last_impulse)
        arrays = Any[
            _cye_owned(st)...,
            _cye_arrays(fields)...,
            _cye_arrays(previous)...,
            last_impulse...,
        ]
        for (ps, v, w) in zip(restored, previous_velocity, motion)
            append!(arrays, _ch_particle_leaves(ps))
            append!(arrays, v)
            append!(arrays, _cye_arrays(w))
        end
        _ch_independent(arrays)
        _ces_particle_values(st, restored)
        if st.shape isa _CH.PCS
            for ps in restored
                x = only(ps.x)
                _ch_launch!(
                    st, "restored Yee EM PCS chart", _cye_pcs_locations!, length(x),
                    x, only(st.g.L), only(st.g.dx), only(st.g.n),
                )
            end
        end
        _cye_field_values(st, fields)
        _cye_field_values(st, previous)
        n = only(st.g.n)
        _ch_launch!(st, "restored Yee EM impulse", _ch_vector_values!, n, last_impulse)
        for v in previous_velocity
            _ch_launch!(st, "restored Yee EM previous velocity", _ch_vector_values!, length(v[1]), v)
        end
        binding = [_ch_binding(ps) for ps in restored]
        CUDA.synchronize(st.stream)
        (;
            fields,
            previous,
            candidate = st.fields,
            previous_velocity,
            motion,
            last_impulse,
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
        return _CH._save_checkpoint(path, st, _cye_snapshot_locked(st, species))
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
        return _CH._archive_run(path, st, _cye_snapshot_locked(st, species); kwargs...)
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
