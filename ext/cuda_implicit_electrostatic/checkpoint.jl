const _CIE_SNAPSHOT_KEYS = (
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
)

_cie_host_fields(fields) = (rho = Array(fields.rho), Ex = Array(fields.Ex))
_cie_restore_fields(fields) =
    _CUDAESFields(_ch_device_vector(fields.rho), _ch_device_vector(fields.Ex))

function _cie_snapshot(st, species; for_write = false)
    return _ces_scope(st) do
        _cie_bound(st, species)
        st.initialized ||
            throw(ArgumentError("initialize CUDA implicit electrostatic before taking a snapshot"))
        _cie_validate_particles(st, species)
        if for_write
            _cie_boundary_clock(st)
            _cie_replay!(st, st.opening_fields, st.fields, st.impulse, st.step, st.last)
        end
        CUDA.synchronize(st.stream)
        opening =
            st.step == 0 ? nothing :
            (
                fields = _cie_host_fields(st.opening_fields),
                particles = [map(Array, rows) for rows in st.opening_particles],
            )
        return (
            integrator = :cuda_implicit_electrostatic_d1,
            schema = 1,
            configuration = st.configuration,
            phase = :synchronized_integer,
            time = st.time,
            step = st.step,
            species = _ch_host_particle.(st.species),
            fields = _cie_host_fields(st.fields),
            impulse = Array(st.impulse),
            opening = opening,
            latest = st.last,
        )
    end
end

function _CH.cuda_implicit_electrostatic_host_snapshot(
    st::_ResidentCUDAImplicitElectrostatic,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        result = _cie_snapshot(st, species)
        _cie_host_state(result, st)
        return result
    finally
        _ces_release(st)
    end
end

function _CH.cuda_implicit_electrostatic_host_diagnostics(st::_ResidentCUDAImplicitElectrostatic)
    _ces_acquire(st)
    try
        _ces_scope(st) do
            _cie_bound(st, st.species)
        end
        st.initialized ||
            throw(ArgumentError("initialize CUDA implicit electrostatic before diagnostics"))
        _cie_boundary_clock(st)
        timing = (time = st.time, step = st.step, phase = :synchronized_integer)
        st.last === nothing && return (; timing..., latest = nothing)
        report = st.last
        kinetic, particle, path, grid, field = report.work
        work = (
            kinetic = kinetic,
            particle = particle,
            path = path,
            grid = grid,
            field = field,
            particle_defect = kinetic - particle,
            coordinate_defect = particle - path,
            assembly_defect = path - grid,
            field_defect = field + grid,
            energy_defect = kinetic + field,
        )
        return (; timing..., latest = merge(report, (work = work,)))
    finally
        _ces_release(st)
    end
end

function _cie_verify_field_payload(fields, n, arrays)
    _ch_keys(fields, (:rho, :Ex))
    leaves = (fields.rho, fields.Ex)
    foreach(a -> _ch_host_vector(a, Float64, n), leaves)
    _ch_host_supported(leaves)
    append!(arrays, leaves)
    return nothing
end

function _cie_host_state(saved, st)
    _ch_keys(saved, _CIE_SNAPSHOT_KEYS)
    saved.integrator === :cuda_implicit_electrostatic_d1 &&
        saved.schema === 1 &&
        saved.phase === :synchronized_integer &&
        isequal(saved.configuration, st.configuration) || throw(
        ArgumentError(
            "CUDA implicit electrostatic checkpoint schema, configuration or phase differs",
        ),
    )
    saved.step isa Int &&
        saved.step >= 0 &&
        saved.time isa Float64 &&
        isfinite(saved.time) &&
        isequal(saved.time, _CH._fixed_step_replayed_time(st.configuration.dt, saved.step)) ||
        throw(ArgumentError("CUDA implicit electrostatic checkpoint fixed clock differs"))
    saved.species isa Vector && length(saved.species) == length(st.species) ||
        throw(ArgumentError("CUDA implicit electrostatic ordered population inventory differs"))
    (; n, L) = st.configuration
    arrays = AbstractArray[]
    _cie_verify_field_payload(saved.fields, n, arrays)
    _ch_host_vector(saved.impulse, Float64, n)
    _ch_host_supported((saved.impulse,))
    push!(arrays, saved.impulse)
    if saved.step == 0
        saved.opening === nothing && saved.latest === nothing && all(iszero, saved.impulse) ||
            throw(
                ArgumentError(
                    "CUDA implicit electrostatic seed must have zero current and no step witness",
                ),
            )
    else
        _ch_keys(saved.opening, (:fields, :particles))
        _cie_verify_field_payload(saved.opening.fields, n, arrays)
        saved.opening.particles isa Vector &&
            length(saved.opening.particles) == length(saved.species) ||
            throw(ArgumentError("CUDA implicit electrostatic opening populations differ"))
        report = saved.latest
        report isa _CIEReport &&
            1 <= report.iterations <= st.configuration.max_iterations &&
            all(
                x -> isfinite(x) && x >= 0,
                (report.velocity_residual, report.ampere_residual, report.gauss, report.continuity),
            ) ||
            throw(ArgumentError("CUDA implicit electrostatic checkpoint step receipt is invalid"))
    end
    for (s, ps) in enumerate(saved.species)
        _ch_keys(ps, _CH_PARTICLE_KEYS)
        ps.q isa Float64 &&
            ps.m isa Float64 &&
            isequal((ps.q, ps.m), st.configuration.species[s]) &&
            ps.weight isa Vector{Float64} &&
            length(ps.weight) <= _CH_INDEX_LIMIT &&
            ps.x isa Tuple{Vector{Float64}} &&
            ps.v isa NTuple{3,Vector{Float64}} || throw(
            ArgumentError(
                "CUDA implicit electrostatic checkpoint population layout or factors differ",
            ),
        )
        count = length(ps.weight)
        physical = (ps.x..., ps.v..., ps.weight)
        foreach(a -> _ch_host_vector(a, Float64, count), physical)
        _ch_host_vector(ps.id, UInt64, count)
        _ch_host_vector(ps.tag, UInt32, count)
        _ch_host_supported(physical)
        all(x -> 0 <= x < L, only(ps.x)) && all(>=(0), ps.weight) || throw(
            ArgumentError(
                "CUDA implicit electrostatic checkpoint particle position or weight is invalid",
            ),
        )
        append!(arrays, (physical..., ps.id, ps.tag))
        if saved.step > 0
            rows = saved.opening.particles[s]
            rows isa NTuple{2,Vector{Float64}} || throw(
                ArgumentError(
                    "CUDA implicit electrostatic checkpoint opening orbit layout differs",
                ),
            )
            foreach(a -> _ch_host_vector(a, Float64, count), rows)
            _ch_host_supported(rows)
            all(x -> 0 <= x < L, rows[1]) || throw(
                ArgumentError(
                    "CUDA implicit electrostatic checkpoint opening positions are invalid",
                ),
            )
            append!(arrays, rows)
        end
    end
    _CH._mixed_noalias(arrays, "CUDA implicit electrostatic checkpoint")
    return nothing
end

_CH._validate_checkpoint_state(saved, st::_ResidentCUDAImplicitElectrostatic) =
    _cie_host_state(saved, st)

function _cie_compare(st, a, b, label)
    _ch_launch!(st, label, _ces_pair_field_replay!, length(a), a, b)
    return nothing
end

# The writer can rerun the interval in the existing candidate arrays.
# The reader uses a separate state when the incoming count changes.
function _cie_replay!(trial, opening, expected, expected_impulse, step, latest)
    particles = trial.species
    if step == 0
        _cie_seed!(trial, trial.candidate, particles, _cie_public_orbits(particles))
    else
        if step == 1
            # Gauss residuals cannot distinguish a uniform shift in Ex.
            # Only the first opening still has the prescribed initial mean.
            _cie_seed!(trial, trial.candidate, particles, trial.opening_particles)
            _cie_compare(trial, trial.candidate.Ex, opening.Ex, "implicit initial Gauss field")
        end
        last = _cie_solve!(trial, particles, trial.opening_particles, opening)
        isequal(last, latest) || throw(
            ArgumentError(
                "CUDA implicit electrostatic checkpoint latest step receipt differs on replay",
            ),
        )
        for (w, ps) in zip(trial.motion, particles)
            _cie_compare(trial, w.orbit[1], ps.x[1], "implicit latest position replay")
            _cie_compare(trial, w.orbit[2], ps.v[1], "implicit latest velocity replay")
        end
    end
    _cie_compare(trial, trial.candidate.rho, expected.rho, "implicit closing charge replay")
    _cie_compare(trial, trial.candidate.Ex, expected.Ex, "implicit closing electric replay")
    _cie_compare(
        trial,
        trial.candidate_impulse,
        expected_impulse,
        "implicit accepted impulse replay",
    )
    return nothing
end

function _cie_restore!(st, species, saved)
    prepared = _ces_scope(st) do
        _cie_bound(st, species)
        _cie_host_state(saved, st)
        particles = _ch_restore_particles(saved.species)
        trial = _cie_allocate(st.configuration, particles, st.context, st.device, st.stream)
        _cie_validate_particles(trial, particles)
        if saved.step > 0
            trial.fields = _cie_restore_fields(saved.opening.fields)
            trial.opening_particles = map(saved.opening.particles) do rows
                map(_ch_device_vector, rows)
            end
        end
        _cie_replay!(
            trial,
            trial.fields,
            _cie_restore_fields(saved.fields),
            _ch_device_vector(saved.impulse),
            saved.step,
            saved.latest,
        )
        CUDA.synchronize(st.stream)
        trial
    end
    for (ps, leaves) in zip(st.species, prepared.binding)
        ps.x = (leaves[1],)
        ps.v = (leaves[2], leaves[3], leaves[4])
        ps.weight, ps.id, ps.tag = leaves[5], leaves[6], leaves[7]
    end
    st.counts, st.binding, st.motion = prepared.counts, prepared.binding, prepared.motion
    st.opening_particles, st.pending_opening = prepared.opening_particles, prepared.pending_opening
    st.fields, st.candidate, st.opening_fields =
        prepared.candidate, prepared.opening_fields, prepared.fields
    st.impulse, st.candidate_impulse = prepared.candidate_impulse, prepared.impulse
    st.time, st.step, st.last, st.initialized = saved.time, saved.step, saved.latest, true
    return st
end

function _CH.save_checkpoint(
    path::AbstractString,
    st::_ResidentCUDAImplicitElectrostatic,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        return _CH._save_checkpoint(path, st, _cie_snapshot(st, species; for_write = true))
    finally
        _ces_release(st)
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDAImplicitElectrostatic,
    species::AbstractVector = st.species;
    kwargs...,
)
    _ces_acquire(st)
    try
        return _CH._archive_run(path, st, _cie_snapshot(st, species; for_write = true); kwargs...)
    finally
        _ces_release(st)
    end
end

_CH.load_checkpoint!(st::_ResidentCUDAImplicitElectrostatic, path::AbstractString) =
    _CH.load_checkpoint!(st, st.species, path)

function _CH.load_checkpoint!(
    st::_ResidentCUDAImplicitElectrostatic,
    species::AbstractVector,
    path::AbstractString,
)
    _ces_acquire(st)
    try
        return _cie_restore!(st, species, Serialization.deserialize(path))
    finally
        _ces_release(st)
    end
end

_CH.load_archive!(st::_ResidentCUDAImplicitElectrostatic, path::AbstractString) =
    _CH.load_archive!(st, st.species, path)

function _CH.load_archive!(
    st::_ResidentCUDAImplicitElectrostatic,
    species::AbstractVector,
    path::AbstractString,
)
    _ces_acquire(st)
    try
        return _cie_restore!(st, species, _CH.load_run(path).state)
    finally
        _ces_release(st)
    end
end
