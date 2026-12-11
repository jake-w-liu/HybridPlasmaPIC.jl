const _CES_PAYLOAD_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :poisson_multiplier,
    :phase,
    :initialized,
    :time,
    :step,
    :last_dt,
    :species,
    :fields,
    :runtime,
)

_ces_schema(::_CH.CIC) = 1
_ces_schema(::_CH.TSC) = 2
_ces_schema(st::_ResidentCUDAElectrostatic) =
    _ces_schema(st.shape) + (_ces_bath(st.configuration) === nothing ? 0 : 2)

function _ces_check_multiplier(st)
    dx, expected = _ces_metadata(st.g.n, st.g.L)
    isequal(dx, st.g.dx) &&
        isequal(Array(st.g.ik), expected) &&
        st.g.gain == maximum(abs ∘ imag, expected) ||
        throw(ArgumentError("CUDA electrostatic configured and resident Poisson modes disagree"))
    return expected
end

function _ces_host_state(s, st)
    keys = _ces_bath(st.configuration) === nothing ?
           _CES_PAYLOAD_KEYS : (_CES_PAYLOAD_KEYS..., :bath_source)
    _ch_keys(s, keys)
    s.integrator === :cuda_electrostatic_d1 &&
        s.schema === _ces_schema(st) &&
        s.phase === :synchronized_integer ||
        throw(ArgumentError("unsupported CUDA electrostatic checkpoint family, schema or phase"))
    typeof(s.configuration) === typeof(st.configuration) &&
        isequal(s.configuration, st.configuration) ||
        throw(ArgumentError("CUDA electrostatic checkpoint fixed configuration differs"))
    n = only(st.g.n)
    dx, expected = _ces_metadata(st.g.n, st.g.L)
    _ch_host_vector(s.poisson_multiplier, ComplexF64, n)
    isequal(dx, st.g.dx) && isequal(s.poisson_multiplier, expected) ||
        throw(ArgumentError("CUDA electrostatic checkpoint Poisson metadata differs"))
    _ces_phase(s.initialized, s.time, s.step, s.last_dt, st.dt)
    _ces_bath_phase(st, get(s, :bath_source, nothing), s.step)
    isequal(s.time, _CH._fixed_step_replayed_time(st.dt, s.step)) || throw(
        ArgumentError("CUDA electrostatic checkpoint time differs from its fixed step history"),
    )
    _ch_keys(s.runtime, _CH_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("CUDA electrostatic checkpoint runtime provenance must be strings"))
    s.species isa Vector && length(s.species) == length(st.species) ||
        throw(ArgumentError("CUDA electrostatic checkpoint population count differs"))
    _ch_keys(s.fields, (:rho, :Ex))
    fields = (s.fields.rho, s.fields.Ex)
    foreach(a -> _ch_host_vector(a, Float64, n), fields)
    _ch_host_supported(fields)
    arrays = AbstractArray[fields..., s.poisson_multiplier]
    for (i, ps) in enumerate(s.species)
        _ch_keys(ps, _CH_PARTICLE_KEYS)
        ps.q isa Float64 &&
            ps.m isa Float64 &&
            isequal((ps.q, ps.m), st.configuration.species[i]) ||
            throw(ArgumentError("CUDA electrostatic checkpoint original particle factors differ"))
        ps.weight isa Vector{Float64} ||
            throw(ArgumentError("CUDA electrostatic checkpoint needs ordinary Float64 weights"))
        count = length(ps.weight)
        0 <= count <= _CH_INDEX_LIMIT || throw(
            ArgumentError("CUDA electrostatic checkpoint particle count exceeds its index domain"),
        )
        ps.x isa Tuple{Vector{Float64}} && ps.v isa NTuple{3,Vector{Float64}} || throw(
            ArgumentError(
                "CUDA electrostatic checkpoint particle coordinates have incorrect storage",
            ),
        )
        physical = (ps.x..., ps.v..., ps.weight)
        foreach(a -> _ch_host_vector(a, Float64, count), physical)
        _ch_host_vector(ps.id, UInt64, count)
        _ch_host_vector(ps.tag, UInt32, count)
        _ch_host_supported(physical)
        all(x -> 0 <= x < only(st.g.L), only(ps.x)) && all(>=(0), ps.weight) ||
            throw(ArgumentError("CUDA electrostatic checkpoint positions or weights are invalid"))
        append!(arrays, (physical..., ps.id, ps.tag))
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("CUDA electrostatic checkpoint arrays must be independent"))
    end
    return nothing
end

_CH._validate_checkpoint_state(s, st::_ResidentCUDAElectrostatic) = _ces_host_state(s, st)

function _ces_snapshot_locked(st, species)
    return _ces_scope(st) do
        _ces_boundary(st, species)
        multiplier = _ces_check_multiplier(st)
        saved = (
            integrator = :cuda_electrostatic_d1,
            schema = _ces_schema(st),
            configuration = st.configuration,
            poisson_multiplier = multiplier,
            phase = :synchronized_integer,
            initialized = st.initialized,
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            species = [_ch_host_particle(ps) for ps in species],
            fields = (rho = Array(st.fields.rho), Ex = Array(st.fields.Ex)),
            runtime = _ch_runtime(st),
        )
        st.bath === nothing || (saved = merge(saved, (bath_source = st.bath,)))
        _ces_host_state(saved, st)
        saved
    end
end

"""
    cuda_electrostatic_host_snapshot(st, species=st.species)

Synchronize and explicitly copy the complete accepted CUDA electrostatic phase
to detached host arrays. No field solve or velocity change occurs.
"""
function _CH.cuda_electrostatic_host_snapshot(
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        return _ces_snapshot_locked(st, species)
    finally
        _ces_release(st)
    end
end

"""
    cuda_electrostatic_host_diagnostics(st, species=st.species)

Use an explicit synchronized host snapshot to report kinetic and electric
energy, the raw DC and even-grid Nyquist charge that the Poisson solve projects,
and the Gauss residual of the represented electric field after that projection.
"""
function _CH.cuda_electrostatic_host_diagnostics(
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector = st.species,
)
    s = _CH.cuda_electrostatic_host_snapshot(st, species)
    populations = _CH.ParticleSet{1,Float64}[
        _CH.ParticleSet{1,Float64}(r.x, r.v, r.weight, r.id, r.tag, r.q, r.m) for r in s.species
    ]
    Q = _CH._exact_rational
    g = _CH.FourierGrid(s.configuration.n, s.configuration.L)
    rho, Ex = s.fields.rho, s.fields.Ex
    n = length(rho)
    dx = Q(only(g.dx))
    mean_charge = _CH._exact_float_sum(rho) / n
    nyquist = iseven(n) ? sum(i -> isodd(i) ? Q(rho[i]) : -Q(rho[i]), eachindex(rho)) / n : nothing
    divergence = similar(Ex)
    _CH.gradient!((divergence,), Ex, g)
    all(isfinite, divergence) || throw(
        ArgumentError("stored electrostatic field has an unrepresentable diagnostic gradient"),
    )
    error = maximum(eachindex(rho)) do i
        projected = Q(rho[i]) - mean_charge
        if nyquist !== nothing
            projected -= isodd(i) ? nyquist : -nyquist
        end
        abs(Q(divergence[i]) - projected)
    end
    kinetic = _CH._kinetic_energy_rational(populations)
    electric = dx * _CH._field_square_sum_exact((Ex,)) / 2
    report = (
        time = s.time,
        step = s.step,
        phase = s.phase,
        kinetic_energy = kinetic,
        electric_energy = electric,
        total_energy = kinetic + electric,
        integrated_grid_charge = mean_charge * n * dx,
        projected_mean_charge = mean_charge,
        projected_nyquist_charge = nyquist,
        electric_mean = _CH._exact_float_sum(Ex) / n,
        projected_gauss_error = error,
    )
    return haskey(s, :bath_source) ? merge(report, (bath_source = s.bath_source,)) : report
end

function _ces_restore!(st, species, s)
    prepared = _ces_scope(st) do
        _ces_storage(st, species; bound = false)
        _ces_host_state(s, st)
        saved = deepcopy(s)
        _ces_host_state(saved, st)
        _ces_check_multiplier(st)
        restored = _ch_restore_particles(saved.species)
        counts = Int[length(ps.weight) for ps in restored]
        motion = _ces_allocate_motion(st.configuration, counts)
        fields = _CUDAESFields(
            _ch_device_vector(saved.fields.rho),
            _ch_device_vector(saved.fields.Ex),
        )
        arrays = Any[_ces_owned(st)..., _ces_arrays(fields)...]
        for (ps, w) in zip(restored, motion)
            append!(arrays, _ch_particle_leaves(ps))
            append!(arrays, _ces_arrays(w))
        end
        _ch_independent(arrays)
        _ces_particle_values(st, restored)
        _ch_launch!(
            st,
            "restored electrostatic fields",
            _ch_vector_values!,
            only(st.g.n),
            _ces_arrays(fields),
        )
        binding = [_ch_binding(ps) for ps in restored]
        CUDA.synchronize(st.stream)
        (;
            fields,
            motion,
            counts,
            binding,
            time = saved.time,
            step = saved.step,
            last_dt = saved.last_dt,
            bath = get(saved, :bath_source, nothing),
        )
    end
    return _ces_commit!(st, prepared)
end

function _CH.save_checkpoint(
    path::AbstractString,
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        return _CH._save_checkpoint(path, st, _ces_snapshot_locked(st, species))
    finally
        _ces_release(st)
    end
end

_CH.load_checkpoint!(st::_ResidentCUDAElectrostatic, path::AbstractString) =
    _CH.load_checkpoint!(st, st.species, path)

function _CH.load_checkpoint!(
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector,
    path::AbstractString,
)
    _ces_acquire(st)
    try
        return _ces_restore!(st, species, Serialization.deserialize(path))
    finally
        _ces_release(st)
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector = st.species;
    kwargs...,
)
    _ces_acquire(st)
    try
        return _CH._archive_run(path, st, _ces_snapshot_locked(st, species); kwargs...)
    finally
        _ces_release(st)
    end
end

_CH.load_archive!(st::_ResidentCUDAElectrostatic, path::AbstractString) =
    _CH.load_archive!(st, st.species, path)

function _CH.load_archive!(
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector,
    path::AbstractString,
)
    _ces_acquire(st)
    try
        return _ces_restore!(st, species, _CH.load_run(path).state)
    finally
        _ces_release(st)
    end
end
