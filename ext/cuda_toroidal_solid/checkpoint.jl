const _CST_SCHEMA = 1
const _CST_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :runtime,
    :time,
    :step,
    :last_dt,
    :opening_time,
    :populations,
    :previous,
    :state,
)

_cst_host_population(p) = (
    ell = Array(p.ell),
    weight = Array(p.weight),
    id = Array(p.id),
    tag = Array(p.tag),
    q = p.q,
    m = p.m,
)

function _cst_host_motion(p, witnesses)
    common = (x = map(Array, p.x), velocity = map(Array, p.velocity), owner = Array(p.owner))
    return witnesses ?
           merge(common, (kicked = map(Array, p.kicked), drifted = map(Array, p.drifted))) : common
end

_cst_host_fields(p) = (
    charge = Array(p.charge),
    potential = Array(p.potential),
    axis_gradient = Array(p.axis_gradient),
    residual = Array(p.residual),
)

function _cst_host_phase(p, witnesses)
    return (;
        motion = [_cst_host_motion(row, witnesses) for row in p.motion],
        _cst_host_fields(p)...,
    )
end

function _cst_snapshot(st)
    _ces_phase(true, st.time, st.step, st.last_dt, st.configuration.dt)
    version = Base.pkgversion(CUDA)
    version isa VersionNumber ||
        throw(ArgumentError("CUDA solid torus runtime version is unavailable"))
    return (
        integrator = :cuda_toroidal_solid_electrostatic,
        schema = _CST_SCHEMA,
        configuration = deepcopy(st.configuration),
        runtime = (
            julia = string(VERSION),
            cuda = string(version),
            device_name = CUDA.name(st.device),
            device_capability = string(CUDA.capability(st.device)),
        ),
        time = st.time,
        step = st.step,
        last_dt = st.last_dt,
        opening_time = st.opening_time,
        populations = map(_cst_host_population, st.populations),
        previous = _cst_host_phase(st.previous, false),
        state = _cst_host_phase(st.state, true),
    )
end

"""Copy the accepted solid-torus rows, fields and latest kick/drift witnesses to ordinary host arrays."""
_CH.cuda_toroidal_solid_electrostatic_host_snapshot(st::_ResidentCUDASTES) =
    _cst_operation(() -> _cst_snapshot(st), st)

function _cst_admit_phase(p, cfg, arrays, witnesses)
    _ch_keys(p, (:motion, :charge, :potential, :axis_gradient, :residual))
    p.motion isa Vector && length(p.motion) == length(cfg.counts) ||
        throw(ArgumentError("CUDA solid torus checkpoint motion population inventory differs"))
    for (row, n) in zip(p.motion, cfg.counts)
        _ch_keys(
            row,
            witnesses ? (:x, :velocity, :owner, :kicked, :drifted) : (:x, :velocity, :owner),
        )
        row.x isa NTuple{3,Vector{Float64}} && row.velocity isa NTuple{2,Vector{Float64}} ||
            throw(ArgumentError("CUDA solid torus checkpoint chart or velocity dimension differs"))
        physical = (row.x..., row.velocity...)
        if witnesses
            row.kicked isa NTuple{2,Vector{Float64}} && row.drifted isa NTuple{2,Vector{Float64}} ||
                throw(ArgumentError("CUDA solid torus checkpoint work-witness dimension differs"))
            physical = (physical..., row.kicked..., row.drifted...)
        end
        foreach(a -> _ch_host_vector(a, Float64, n), physical)
        _ch_host_supported(physical)
        _ch_host_vector(row.owner, Int64, n)
        all(x -> 0 <= x < 1, row.x[3]) && all(i -> 1 <= i <= length(cfg.triangles), row.owner) ||
            throw(
                ArgumentError(
                    "CUDA solid torus checkpoint owner or chart turn is outside its range",
                ),
            )
        append!(arrays, (physical..., row.owner))
    end
    fields = (p.charge, p.potential, p.axis_gradient, p.residual)
    foreach(
        (a, n) -> _ch_host_vector(a, Float64, n),
        fields,
        (length(cfg.points), length(cfg.points), 2, cfg.free),
    )
    _ch_host_supported((p.charge, p.potential, p.axis_gradient))
    all(r -> isfinite(r) && r >= 0, p.residual) ||
        throw(ArgumentError("CUDA solid torus checkpoint residual bound is invalid"))
    append!(arrays, fields)
    return nothing
end

function _cst_admit(s, st)
    _ch_keys(s, _CST_KEYS)
    s.integrator === :cuda_toroidal_solid_electrostatic && s.schema === _CST_SCHEMA ||
        throw(ArgumentError("unsupported CUDA solid torus checkpoint family or schema"))
    cfg = st.configuration
    typeof(s.configuration) === typeof(cfg) && isequal(s.configuration, cfg) ||
        throw(ArgumentError("CUDA solid torus checkpoint fixed mesh, particles or interval differ"))
    _ch_keys(s.runtime, (:julia, :cuda, :device_name, :device_capability))
    all(v -> v isa String && !isempty(v), values(s.runtime)) ||
        throw(ArgumentError("CUDA solid torus runtime provenance is invalid"))
    _ces_phase(true, s.time, s.step, s.last_dt, cfg.dt)
    opening = _CH._fixed_step_replayed_time(cfg.dt, max(s.step - 1, 0))
    closing = s.step == 0 ? 0.0 : first(_CH._validated_step_clock(opening, s.step - 1, cfg.dt))
    isequal(s.opening_time, opening) && isequal(s.time, closing) ||
        throw(ArgumentError("CUDA solid torus checkpoint clocks do not replay"))
    s.populations isa Vector && length(s.populations) == length(cfg.species) ||
        throw(ArgumentError("CUDA solid torus checkpoint fixed population count differs"))
    arrays = AbstractArray[]
    for (p, n, factors) in zip(s.populations, cfg.counts, cfg.species)
        _ch_keys(p, (:ell, :weight, :id, :tag, :q, :m))
        isequal((p.q, p.m), factors) ||
            throw(ArgumentError("CUDA solid torus checkpoint charge or mass differs"))
        foreach(a -> _ch_host_vector(a, Float64, n), (p.ell, p.weight))
        _ch_host_supported((p.ell, p.weight))
        all(>=(0), p.weight) ||
            throw(ArgumentError("CUDA solid torus checkpoint weights are negative"))
        _ch_host_vector(p.id, UInt64, n)
        _ch_host_vector(p.tag, UInt32, n)
        append!(arrays, (p.ell, p.weight, p.id, p.tag))
    end
    _cst_admit_phase(s.previous, cfg, arrays, false)
    _cst_admit_phase(s.state, cfg, arrays, true)
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("CUDA solid torus checkpoint storage roles overlap"))
    end
    return nothing
end

function _cst_replay(st, s)
    _cst_admit(s, st)
    cfg = st.configuration
    previous = _cst_phase(length(cfg.points), cfg.free, st.counts)
    state = _cst_phase(length(cfg.points), cfg.free, st.counts)
    populations = _cst_upload_seeds!(
        previous,
        [
            (; x = row.x, velocity = row.velocity, p...) for
            (row, p) in zip(s.previous.motion, s.populations)
        ],
    )
    _cst_field!(st, previous, populations)
    isequal(_cst_host_phase(previous, false), s.previous) || throw(
        ArgumentError("CUDA solid torus checkpoint opening owner or Poisson state does not replay"),
    )
    if s.step == 0
        _cst_copy_phase!(state, previous)
    else
        _cst_prepare_step!(st, previous, state, populations)
    end
    CUDA.synchronize(st.stream)
    isequal(_cst_host_phase(state, true), s.state) || throw(
        ArgumentError(
            "CUDA solid torus checkpoint closing fields, particle phase or work do not replay",
        ),
    )
    return (; populations, previous, state, s.time, s.step, s.last_dt, s.opening_time)
end

function _cst_restore!(st, s)
    publish = function (p)
        st.state, st.previous, st.candidate = p.state, p.previous, st.state
        st.populations = p.populations
        st.time, st.step, st.last_dt, st.opening_time =
            p.time, p.step, p.last_dt, p.opening_time
        return st
    end
    return _cst_operation(() -> _cst_replay(st, deepcopy(s)), st; publish)
end

function _CH._validate_checkpoint_state(s, st::_ResidentCUDASTES)
    _cst_operation(() -> _cst_replay(st, deepcopy(s)), st)
    return nothing
end

function _CH._checkpoint_state(st::_ResidentCUDASTES)
    return _cst_operation(st) do
        s = _cst_snapshot(st)
        _cst_replay(st, s)
        s
    end
end

_CH._restore_checkpoint_state!(st::_ResidentCUDASTES, s) = _cst_restore!(st, s)

function _CH.save_checkpoint(path::AbstractString, st::_ResidentCUDASTES)
    _CH._atomic_serialize(path, _CH._checkpoint_state(st))
    return path
end

_CH.load_checkpoint!(st::_ResidentCUDASTES, path::AbstractString) =
    _cst_restore!(st, Serialization.deserialize(path))

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDASTES;
    rng_seed::Integer = 0,
    normalization::AbstractString = "coherent electrostatic units; major/minor chart and specific angular momentum",
    boundary_desc::AbstractString = "axisymmetric solid torus with grounded P1 wall and contained particle flights",
    kwargs...,
)
    s = _CH._checkpoint_state(st)
    meta = _CH._capture_metadata(typeof(st); rng_seed, normalization, boundary_desc, kwargs...)
    return _CH.save_run(path, s, meta)
end

_CH.load_archive!(st::_ResidentCUDASTES, path::AbstractString) =
    _cst_restore!(st, _CH.load_run(path).state)
