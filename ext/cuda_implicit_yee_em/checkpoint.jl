const _CIY_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :time,
    :step,
    :species,
    :fields,
    :impulse,
    :opening,
    :latest,
    :runtime,
)

function _ciy_host_state(saved, st)
    variable = _ciy_variable(st.configuration)
    required = variable ? (_CIY_KEYS..., :interval) : _CIY_KEYS
    _ch_keys(saved, st.fixed_charge === nothing ? required : (required..., :fixed_charge))
    saved.integrator === :cuda_implicit_yee_em_d1 &&
        saved.schema === _ciy_schema(st.configuration) &&
        saved.phase === :synchronized_integer &&
        typeof(saved.configuration) === typeof(st.configuration) &&
        isequal(saved.configuration, st.configuration) ||
        throw(ArgumentError("CUDA implicit Yee checkpoint model, configuration or phase differs"))
    cfg = st.configuration
    interval = variable ? saved.interval : _CIYOrigin
    _ciy_clock(cfg, saved.time, saved.step, interval) ||
        throw(ArgumentError("CUDA implicit Yee interval clock differs"))
    _ch_keys(saved.runtime, _CH_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(saved.runtime)) ||
        throw(ArgumentError("CUDA implicit Yee runtime provenance is invalid"))
    saved.species isa Vector && length(saved.species) == length(st.species) ||
        throw(ArgumentError("CUDA implicit Yee population inventory differs"))
    fields = _cye_host_field_arrays(saved.fields, cfg.n)
    _cye_host_impulse(saved.impulse, cfg.n)
    arrays = AbstractArray[fields..., saved.impulse...]
    if st.fixed_charge !== nothing
        _ch_host_vector(saved.fixed_charge, Float64, cfg.n)
        _ch_host_supported((saved.fixed_charge,))
        isequal(saved.fixed_charge, Array(st.fixed_charge)) ||
            throw(ArgumentError("CUDA implicit Yee fixed nodal charge differs"))
        push!(arrays, saved.fixed_charge)
    end
    if saved.step == 0
        saved.opening === nothing &&
            saved.latest === nothing &&
            all(a -> all(iszero, a), saved.impulse) ||
            throw(ArgumentError("CUDA implicit Yee seed cannot contain a completed interval"))
    else
        _ch_keys(saved.opening, (:fields, :particles))
        saved.opening.particles isa Vector &&
            length(saved.opening.particles) == length(saved.species) ||
            throw(ArgumentError("CUDA implicit Yee opening population inventory differs"))
        append!(arrays, _cye_host_field_arrays(saved.opening.fields, cfg.n))
        report = saved.latest
        (
                report isa _CIYReport ||
                (report isa _CIYSignedReport && report.work_reduction === _CIY_WORK_POLICY)
            ) &&
            1 <= report.iterations <= cfg.max_iterations &&
            all(
                r -> 0 <= r <= cfg.atol + cfg.rtol,
                (
                    report.velocity_residual,
                    report.ampere_residual,
                    report.faraday_residual,
                    report.gauss,
                    report.continuity,
                ),
            ) || throw(ArgumentError("CUDA implicit Yee interval receipt is invalid"))
    end
    for (s, ps) in enumerate(saved.species)
        _ch_keys(ps, _CH_PARTICLE_KEYS)
        ps.q isa Float64 &&
            ps.m isa Float64 &&
            isequal((ps.q, ps.m), cfg.species[s]) &&
            ps.x isa Tuple{Vector{Float64}} &&
            ps.v isa NTuple{3,Vector{Float64}} &&
            ps.weight isa Vector{Float64} &&
            length(ps.weight) <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA implicit Yee particle layout or factors differ"))
        count = length(ps.weight)
        physical = (ps.x..., ps.v..., ps.weight)
        foreach(a -> _ch_host_vector(a, Float64, count), physical)
        _ch_host_vector(ps.id, UInt64, count)
        _ch_host_vector(ps.tag, UInt32, count)
        _ch_host_supported(physical)
        all(x -> 0 <= x < cfg.L, only(ps.x)) && all(>=(0), ps.weight) ||
            throw(ArgumentError("CUDA implicit Yee checkpoint particle values are invalid"))
        append!(arrays, (physical..., ps.id, ps.tag))
        if saved.step > 0
            opening = saved.opening.particles[s]
            opening isa NTuple{4,Vector{Float64}} ||
                throw(ArgumentError("CUDA implicit Yee opening orbit layout differs"))
            foreach(a -> _ch_host_vector(a, Float64, count), opening)
            _ch_host_supported(opening)
            all(x -> 0 <= x < cfg.L, opening[1]) ||
                throw(ArgumentError("CUDA implicit Yee opening positions are invalid"))
            append!(arrays, opening)
        end
    end
    _CH._mixed_noalias(arrays, "CUDA implicit Yee checkpoint")
    return nothing
end

function _ciy_snapshot(st, species)
    return _ces_scope(st) do
        _ciy_ready(st, species)
        opening = if iszero(st.step)
            nothing
        else
            (
                fields = _cye_snapshot_fields(st.opening_fields),
                particles = [map(Array, (x, v...)) for (x, v) in st.opening_particles],
            )
        end
        variable = _ciy_variable(st.configuration)
        record = (
            integrator = :cuda_implicit_yee_em_d1,
            schema = _ciy_schema(st.configuration),
            configuration = st.configuration,
            phase = :synchronized_integer,
            time = st.time,
            step = st.step,
            species = _ch_host_particle.(st.species),
            fields = _cye_snapshot_fields(st.fields),
            impulse = map(Array, st.impulse),
            opening = opening,
            latest = st.last,
            runtime = _ch_runtime(st),
        )
        variable && (record = (; record..., interval = st.interval))
        return st.fixed_charge === nothing ? record :
               (; record..., fixed_charge = Array(st.fixed_charge))
    end
end

function _CH.cuda_implicit_yee_em_host_snapshot(
    st::_ResidentCUDAImplicitYee,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        saved = _ciy_snapshot(st, species)
        _ciy_host_state(saved, st)
        return saved
    finally
        _ces_release(st)
    end
end

function _CH.cuda_implicit_yee_em_host_diagnostics(st::_ResidentCUDAImplicitYee)
    _ces_acquire(st)
    try
        _ces_scope(st) do
            _ciy_ready(st, st.species)
        end
        timing = (time = st.time, step = st.step, phase = :synchronized_integer)
        _ciy_variable(st.configuration) && (timing = (; timing..., interval = st.interval))
        st.last === nothing && return (; timing..., latest = nothing)
        report = st.last
        kinetic, particle, path, grid, field = report.work
        work = (;
            kinetic,
            particle,
            path,
            grid,
            field,
            particle_defect = kinetic - particle,
            coordinate_defect = particle - path,
            assembly_defect = path - grid,
            field_defect = field + grid,
            energy_defect = kinetic + field,
        )
        return (; timing..., latest = merge(report, (; work)))
    finally
        _ces_release(st)
    end
end

# A replay solves the last interval from its opening state on the destination
# device. Nothing in the saved closing velocities or fields seeds the iteration.
function _ciy_prepare(st, species, saved)
    return _ces_scope(st) do
        _ciy_storage(st, species)
        _ciy_host_state(saved, st)
        particles = _ch_restore_particles(saved.species)
        trial = _ciy_allocate(
            st.configuration,
            particles,
            st.context,
            st.device,
            st.stream,
            st.fixed_charge,
        )
        _ciy_storage(trial, particles)
        _ces_particle_values(trial, particles)
        expected = _cye_upload_fields(saved.fields)
        impulse = map(_ch_device_vector, saved.impulse)
        if iszero(saved.step)
            trial.fields = expected
            _ciy_seed!(trial)
        else
            trial.fields = _cye_upload_fields(saved.opening.fields)
            trial.opening_particles = map(saved.opening.particles) do rows
                x, vx, vy, vz = map(_ch_device_vector, rows)
                (x, (vx, vy, vz))
            end
            _ciy_open!(trial, trial.opening_particles)
            if saved.step == 1
                # The opening charge in candidate.rho was just recomputed.
                # Gauss alone cannot distinguish a different initial mean.
                _ciy_bootstrap!(trial, trial.candidate)
                _ch_launch!(
                    trial,
                    "implicit Yee initial Gauss field",
                    _cye_replay_fields!,
                    st.configuration.n,
                    (trial.fields.E[1],),
                    (trial.candidate.E[1],),
                )
            end
            h = _ciy_variable(st.configuration) ? saved.interval.dt : st.configuration.dt
            report =
                _ciy_solve!(trial, trial.opening_particles, h; legacy = saved.latest isa _CIYReport)
            isequal(report, saved.latest) ||
                throw(ArgumentError("CUDA implicit Yee latest solve receipt differs on replay"))
            for (w, ps) in zip(trial.motion, particles)
                x, v = w.orbit
                _ch_launch!(
                    trial,
                    "implicit Yee closing orbit replay",
                    _cye_replay_fields!,
                    length(x),
                    (x, v...),
                    (ps.x..., ps.v...),
                )
            end
        end
        _ch_launch!(
            trial,
            "implicit Yee field replay",
            _cye_replay_fields!,
            st.configuration.n,
            _cye_arrays(trial.candidate),
            _cye_arrays(expected),
        )
        _ch_launch!(
            trial,
            "implicit Yee current replay",
            _cye_replay_fields!,
            st.configuration.n,
            trial.candidate_impulse,
            impulse,
        )
        CUDA.synchronize(st.stream)
        trial
    end
end

function _CH._validate_checkpoint_state(saved, st::_ResidentCUDAImplicitYee)
    _ciy_prepare(st, st.species, saved)
    return nothing
end

function _ciy_restore!(st, species, saved)
    prepared = _ciy_prepare(st, species, saved)
    for (ps, leaves) in zip(st.species, prepared.binding)
        ps.x = (leaves[1],)
        ps.v = (leaves[2], leaves[3], leaves[4])
        ps.weight, ps.id, ps.tag = leaves[5], leaves[6], leaves[7]
    end
    st.counts, st.binding, st.motion = prepared.counts, prepared.binding, prepared.motion
    st.opening_particles = prepared.opening_particles
    st.fields, st.opening_fields = prepared.candidate, prepared.fields
    st.impulse = prepared.candidate_impulse
    st.interval = _ciy_variable(st.configuration) ? saved.interval : _CIYOrigin
    st.time, st.step, st.last, st.initialized = saved.time, saved.step, saved.latest, true
    return st
end

function _CH.save_checkpoint(
    path::AbstractString,
    st::_ResidentCUDAImplicitYee,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        return _CH._save_checkpoint(path, st, _ciy_snapshot(st, species))
    finally
        _ces_release(st)
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDAImplicitYee,
    species::AbstractVector = st.species;
    kwargs...,
)
    _ces_acquire(st)
    try
        return _CH._archive_run(path, st, _ciy_snapshot(st, species); kwargs...)
    finally
        _ces_release(st)
    end
end

_CH.load_checkpoint!(st::_ResidentCUDAImplicitYee, path::AbstractString) =
    _CH.load_checkpoint!(st, st.species, path)

function _CH.load_checkpoint!(
    st::_ResidentCUDAImplicitYee,
    species::AbstractVector,
    path::AbstractString,
)
    _ces_acquire(st)
    try
        return _ciy_restore!(st, species, Serialization.deserialize(path))
    finally
        _ces_release(st)
    end
end

_CH.load_archive!(st::_ResidentCUDAImplicitYee, path::AbstractString) =
    _CH.load_archive!(st, st.species, path)

function _CH.load_archive!(
    st::_ResidentCUDAImplicitYee,
    species::AbstractVector,
    path::AbstractString,
)
    _ces_acquire(st)
    try
        return _ciy_restore!(st, species, _CH.load_run(path).state)
    finally
        _ces_release(st)
    end
end
