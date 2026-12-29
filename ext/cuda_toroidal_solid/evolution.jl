include("geometry.jl")
include("kernels.jl")

struct _CSTPopulation
    ell::_CHF
    weight::_CHF
    id::_CHI
    tag::_CHT
    q::Float64
    m::Float64
end

struct _CSTMotion
    x::NTuple{3,_CHF}
    velocity::NTuple{2,_CHF}
    kicked::NTuple{2,_CHF}
    drifted::NTuple{2,_CHF}
    owner::_CHStatus
end

struct _CSTPhase
    motion::Vector{_CSTMotion}
    charge::_CHF
    potential::_CHF
    axis_gradient::_CHF
    residual::_CHF
end

mutable struct _ResidentCUDASTES{C,D} <: _CH.CUDAToroidalSolidElectrostatic
    const configuration::C
    const geometry::D
    const counts::Vector{Int}
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const status::_CHStatus
    const busy::Threads.Atomic{Bool}
    const cell_load::NTuple{3,_CHF}
    const shape::Vector{NTuple{3,_CHF}}
    const keys::Vector{_CHI}
    populations::Vector{_CSTPopulation}
    state::_CSTPhase
    previous::_CSTPhase
    candidate::_CSTPhase
    time::Float64
    step::Int
    last_dt::Float64
    opening_time::Float64
end

_cst_pair(n) = ntuple(_ -> _ch_float(n), 2)
_cst_motion(n) =
    _CSTMotion(_ch_vector3(n), _cst_pair(n), _cst_pair(n), _cst_pair(n), _CHStatus(undef, n))
_cst_phase(n, free, counts) =
    _CSTPhase(map(_cst_motion, counts), _ch_float(n), _ch_float(n), _ch_float(2), _ch_float(free))
_cst_population_arrays(p) = (p.ell, p.weight, p.id, p.tag)
_cst_motion_arrays(p) = (p.x..., p.velocity..., p.kicked..., p.drifted..., p.owner)
_cst_field_arrays(p) = (p.charge, p.potential, p.axis_gradient, p.residual)
_cst_matrix(a) = CUDA.CuArray{Float64,2,CUDA.DeviceMemory}(a)

function _cst_seed(mesh, ps)
    _CH._tah_particle_storage(ps, Float64)
    _CH._tah_independent(_CH._tah_particle_arrays(ps))
    _ch_supported(ps.q) && _ch_supported(ps.m) && ps.m > 0 || throw(
        ArgumentError("CUDA solid torus requires normal positive mass and normal or zero charge"),
    )
    n = length(ps.weight)
    n <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("CUDA solid torus particle count exceeds its index domain"))
    all(a -> all(_ch_supported, a), (ps.x..., ps.v..., ps.weight)) && all(>=(0), ps.weight) ||
        throw(
            ArgumentError(
                "CUDA solid torus requires normal or zero seed data and nonnegative weights",
            ),
        )
    Q = _CH._exact_rational
    radial, ell = Vector{Float64}(undef, n), Vector{Float64}(undef, n)
    for i = 1:n
        point, turn = _CH._tsm_chart_point(mesh, ntuple(d -> ps.x[d][i], 3))
        sine, cosine = _CH._exact_unit_circle(_CH._tah_trig(turn)...)
        vx, vy = Q(ps.v[1][i]), Q(ps.v[2][i])
        radial[i] = _cst_native(vx * cosine + vy * sine, "CUDA solid torus seed radial speed")
        ell[i] = _cst_native(
            (Q(mesh.R0) + point[1]) * (vy * cosine - vx * sine),
            "CUDA solid torus seed specific angular momentum",
        )
    end
    return (
        x = map(copy, ps.x),
        velocity = (radial, copy(ps.v[3])),
        ell = ell,
        weight = copy(ps.weight),
        id = copy(ps.id),
        tag = copy(ps.tag),
        q = ps.q,
        m = ps.m,
    )
end

function _cst_upload_seeds!(state, seeds)
    for (p, seed) in zip(state.motion, seeds)
        foreach(copyto!, p.x, seed.x)
        foreach(copyto!, p.velocity, seed.velocity)
        foreach(copyto!, p.kicked, seed.velocity)
        foreach(copyto!, p.drifted, seed.velocity)
    end
    return [
        _CSTPopulation(
            _ch_device_vector(p.ell),
            _ch_device_vector(p.weight),
            _ch_device_vector(p.id),
            _ch_device_vector(p.tag),
            p.q,
            p.m,
        ) for p in seeds
    ]
end

function _cst_copy_phase!(to, source)
    foreach(copyto!, _cst_field_arrays(to), _cst_field_arrays(source))
    for (dest, origin) in zip(to.motion, source.motion)
        foreach(copyto!, _cst_motion_arrays(dest), _cst_motion_arrays(origin))
    end
    return nothing
end

function _cst_locate_phase!(st, phase, s)
    geometry = st.geometry
    p = phase.motion[s]
    _ch_launch!(
        st,
        "solid torus P1 ownership",
        _cst_locate_particles!,
        st.counts[s],
        p.owner,
        st.shape[s],
        st.keys[s],
        p.x,
        geometry.points,
        geometry.triangles,
        geometry.boxes,
        geometry.order,
        st.configuration.free,
    )
    return nothing
end

function _cst_field!(st, phase, populations)
    g, cfg = st.geometry, st.configuration
    foreach(a -> fill!(a, 0.0), st.cell_load)
    for (s, p) in enumerate(populations)
        _cst_locate_phase!(st, phase, s)
        if st.counts[s] > 0 && !iszero(p.q)
            sort!(st.keys[s])
            _ch_launch!(
                st,
                "ordered solid torus element charge",
                _cst_cell_load!,
                length(g.triangles),
                st.cell_load,
                st.keys[s],
                st.shape[s],
                p.weight,
                p.q,
            )
        end
    end
    n = length(g.points)
    _ch_launch!(
        st,
        "ordered solid torus vertex charge",
        _cst_node_load!,
        n,
        phase.charge,
        st.cell_load,
        g.offsets,
        g.adjacency,
    )
    _ch_launch!(
        st,
        "resident solid torus Poisson solve",
        _cst_poisson!,
        n,
        phase.potential,
        phase.charge,
        g.inverse,
        cfg.free,
    )
    Q = _CH._exact_rational
    _ch_launch!(
        st,
        "solid torus free load magnitude",
        _cst_free_load!,
        cfg.free,
        phase.residual,
        phase.charge,
    )
    charge_norm = maximum(phase.residual)
    exact_tolerance = Q(cfg.atol) + Q(cfg.rtol) * Q(charge_norm)
    tolerance = _CH._tah_round(Float64, exact_tolerance, "CUDA solid torus residual tolerance")
    Q(tolerance) > exact_tolerance && (tolerance = prevfloat(tolerance))
    _ch_launch!(
        st,
        "solid torus original P1 residual",
        _cst_poisson_residual!,
        cfg.free,
        phase.residual,
        phase.potential,
        phase.charge,
        g.low,
        g.high,
        tolerance,
    )
    _ch_launch!(
        st,
        "solid torus axis force",
        _cst_axis_gradient!,
        1,
        phase.axis_gradient,
        phase.potential,
        g.axis,
    )
    return nothing
end

function _cst_prepare_step!(st, before, next, populations)
    cfg, g = st.configuration, st.geometry
    for (s, p) in enumerate(populations)
        a, b = before.motion[s], next.motion[s]
        _ch_launch!(
            st,
            "solid torus opening kick and contained flight",
            _cst_open_drift!,
            st.counts[s],
            b.x,
            b.kicked,
            b.drifted,
            a.x,
            a.velocity,
            p.ell,
            a.owner,
            before.potential,
            before.axis_gradient,
            g.points,
            g.triangles,
            cfg.free,
            cfg.R0,
            cfg.dt,
            cfg.half_kick[s],
        )
    end
    _cst_field!(st, next, populations)
    for s in eachindex(populations)
        b = next.motion[s]
        _ch_launch!(
            st,
            "solid torus closing kick",
            _cst_close!,
            st.counts[s],
            b.velocity,
            b.drifted,
            b.x,
            b.owner,
            next.potential,
            g.triangles,
            next.axis_gradient,
            cfg.half_kick[s],
        )
    end
    return nothing
end

function _cst_storage(st)
    cfg, g = st.configuration, st.geometry
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA solid torus requires nearest rounding and gradual underflow"))
    Tuple(st.counts) == cfg.counts && all(
        length(v) == length(st.counts) for v in (
            st.populations,
            st.keys,
            st.shape,
            st.state.motion,
            st.previous.motion,
            st.candidate.motion,
        )
    ) || throw(ArgumentError("CUDA solid torus workspace population inventory differs"))
    arrays = Any[st.status]
    leaf(a, n) = _ch_vector_binding(a, n, st.context, st.device)
    leaf(st.status, 3)
    for (a, n) in (
        (g.points, length(cfg.points)),
        (g.triangles, length(cfg.triangles)),
        (g.boxes, cfg.box_count),
        (g.order, length(cfg.triangles)),
        (g.offsets, length(cfg.points) + 1),
        (g.adjacency, 3 * length(cfg.triangles)),
        (g.axis, cfg.axis_count),
    )
        leaf(a, n)
        push!(arrays, a)
    end
    for a in (g.inverse, g.low, g.high)
        size(a) == (cfg.free, cfg.free) &&
            CUDA.context(a) == st.context &&
            CUDA.device(a) == st.device ||
            throw(ArgumentError("CUDA solid torus cached P1 matrix binding differs"))
        a.data[]
        push!(arrays, a)
    end
    for a in st.cell_load
        leaf(a, length(cfg.triangles))
        push!(arrays, a)
    end
    for phase in (st.state, st.previous, st.candidate)
        foreach(
            leaf,
            _cst_field_arrays(phase),
            (length(cfg.points), length(cfg.points), 2, cfg.free),
        )
        append!(arrays, _cst_field_arrays(phase))
        for (a, n) in zip(phase.motion, st.counts)
            foreach(v -> leaf(v, n), _cst_motion_arrays(a))
            append!(arrays, _cst_motion_arrays(a))
        end
    end
    for (s, p) in enumerate(st.populations)
        isequal((p.q, p.m), cfg.species[s]) ||
            throw(ArgumentError("CUDA solid torus fixed population factors differ"))
        leaves = (_cst_population_arrays(p)..., st.shape[s]..., st.keys[s])
        foreach(a -> leaf(a, st.counts[s]), leaves)
        append!(arrays, leaves)
    end
    _ch_independent(arrays)
    return nothing
end

function _cst_operation(f, st; publish = identity)
    _ces_acquire(st)
    try
        prepared = _ch_scope(st.context, st.stream) do
            _cst_storage(st)
            try
                f()
            catch
                CUDA.synchronize(st.stream)
                rethrow()
            end
        end
        return publish(prepared)
    finally
        _ces_release(st)
    end
end

"""
    cuda_toroidal_solid_electrostatic_stepper(mesh, species; dt, permittivity=1,
        rtol=1e-8, atol=0, max_free_nodes=1024)

Construct a resident single-GPU Float64 electrostatic PIC owner with a
fixed convex solid torus, grounded P1 potential, and contained full
cylindrical particle trajectories. Supply ordinary host populations
with meridian positions and Cartesian velocities. No particle or field
arrays transfer to the host after construction during ordinary steps.
"""
function _CH.cuda_toroidal_solid_electrostatic_stepper(
    mesh::_CH.ToroidalSolidGrid{Float64},
    species::AbstractVector;
    dt::Real,
    permittivity::Real = 1,
    rtol::Real = 1e-8,
    atol::Real = 0,
    max_free_nodes::Integer = 1024,
)
    Sys.WORD_SIZE == 64 && _CH._boris_accuracy_mode() || throw(
        ArgumentError("CUDA solid torus requires 64-bit nearest rounding and gradual underflow"),
    )
    !isempty(species) || throw(ArgumentError("CUDA solid torus requires ordered populations"))
    Base.require_one_based_indexing(species)
    limit = _CH._require_positive_intlike("CUDA solid torus dense free-node limit", max_free_nodes)
    Q = _CH._exact_rational
    h = _ch_positive("solid torus fixed dt", _ch_duration(dt))
    epsilon = _ch_positive("solid torus permittivity", _ces_signed(permittivity, "permittivity"))
    rel, abs_tol = _ces_signed(rtol, "solid torus rtol"), _ces_signed(atol, "solid torus atol")
    0 <= rel < 1 && abs_tol >= 0 && (rel > 0 || abs_tol > 0) ||
        throw(ArgumentError("CUDA solid torus requires a positive free-row residual tolerance"))
    _ch_positive("solid torus axis major radius", mesh.R0)
    CUDA.functional() || throw(ArgumentError("CUDA solid torus requires a functional CUDA device"))
    host = _cst_native_geometry(mesh, Q(epsilon), limit)
    seeds = [_cst_seed(mesh, p) for p in species]
    counts = Int[length(p.weight) for p in seeds]
    cfg = (
        R0 = mesh.R0,
        Z0 = mesh.Z0,
        points = host.points,
        triangles = host.triangles,
        free = mesh.free,
        dt = h,
        permittivity = epsilon,
        rtol = rel,
        atol = abs_tol,
        counts = Tuple(counts),
        species = Tuple((p.q, p.m) for p in seeds),
        half_kick = Tuple(_ces_kick_factor(p.q, p.m, h) for p in seeds),
        box_count = length(host.boxes),
        axis_count = length(host.axis),
        boundary = :grounded_convex_tangent_enclosure_v1,
        poisson = :ordered_element_p1_dense_directed_residual_v1,
    )
    context, device = CUDA.context(), CUDA.device()
    stream = CUDA.CuStream()
    return _ch_scope(context, stream) do
        g = (
            points = _ch_device_vector(host.points),
            triangles = _ch_device_vector(host.records),
            boxes = _ch_device_vector(host.boxes),
            order = _ch_device_vector(host.order),
            offsets = _ch_device_vector(host.offsets),
            adjacency = _ch_device_vector(host.adjacency),
            axis = _ch_device_vector(host.axis),
            inverse = _cst_matrix(host.inverse),
            low = _cst_matrix(host.low),
            high = _cst_matrix(host.high),
        )
        n = length(cfg.points)
        active = _cst_phase(n, cfg.free, counts)
        populations = _cst_upload_seeds!(active, seeds)
        st = _ResidentCUDASTES(
            cfg,
            g,
            counts,
            context,
            device,
            stream,
            _CHStatus(undef, 3),
            Threads.Atomic{Bool}(false),
            _ch_vector3(length(cfg.triangles)),
            map(_ch_vector3, counts),
            [_CHI(undef, n) for n in counts],
            populations,
            active,
            _cst_phase(n, cfg.free, counts),
            _cst_phase(n, cfg.free, counts),
            0.0,
            0,
            0.0,
            0.0,
        )
        _cst_storage(st)
        _cst_field!(st, active, populations)
        _cst_copy_phase!(st.previous, active)
        CUDA.synchronize(stream)
        st
    end
end

_CH.cuda_toroidal_solid_electrostatic_stepper(
    mesh::_CH.ToroidalSolidGrid{Float64},
    species::_CH.ParticleSet;
    kwargs...,
) = _CH.cuda_toroidal_solid_electrostatic_stepper(mesh, [species]; kwargs...)

function _CH.init!(st::_ResidentCUDASTES)
    publish = function (previous)
        st.state, st.previous, st.candidate = st.candidate, previous, st.state
        st.time, st.step, st.last_dt, st.opening_time = 0.0, 0, 0.0, 0.0
        return st
    end
    return _cst_operation(st; publish) do
        active, next = st.state, st.candidate
        for (p, a) in zip(next.motion, active.motion)
            foreach(copyto!, p.x, a.x)
            foreach(copyto!, p.velocity, a.velocity)
            foreach(copyto!, p.kicked, a.velocity)
            foreach(copyto!, p.drifted, a.velocity)
        end
        _cst_field!(st, next, st.populations)
        previous = _cst_phase(length(st.configuration.points), st.configuration.free, st.counts)
        _cst_copy_phase!(previous, next)
        CUDA.synchronize(st.stream)
        previous
    end
end

function _cst_clock(st)
    dt = st.configuration.dt
    _ces_phase(true, st.time, st.step, st.last_dt, dt)
    expected = _CH._fixed_step_replayed_time(dt, max(0, st.step - 1))
    isequal(st.opening_time, expected) ||
        throw(ArgumentError("CUDA solid torus opening time differs from its fixed step history"))
    return nothing
end

function _CH.step!(st::_ResidentCUDASTES; dt::Real = st.configuration.dt)
    publish = function (clock)
        clock === nothing && return st
        st.state, st.previous, st.candidate = st.candidate, st.state, st.previous
        st.opening_time = st.time
        st.time, st.step, st.last_dt = clock
        return st
    end
    return _cst_operation(st; publish) do
        h = _ch_duration(dt, st.configuration.dt)
        _cst_clock(st)
        iszero(h) && return nothing
        time, step = _CH._validated_step_clock(st.time, st.step, h)
        _cst_prepare_step!(st, st.state, st.candidate, st.populations)
        CUDA.synchronize(st.stream)
        (time, step, h)
    end
end

_CH.step!(st::_ResidentCUDASTES, dt::Real) = _CH.step!(st; dt)
