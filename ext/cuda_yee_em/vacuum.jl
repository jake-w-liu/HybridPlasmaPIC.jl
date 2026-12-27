const _CYV_CONTEXT = "CUDA Yee vacuum"

struct _CUDAYeeVacuumFields
    E::NTuple{2,_CHF}
    B::NTuple{2,_CHF}
end

const _CYVLayerQ = Rational{BigInt}
const _CYVLayerPhase = @NamedTuple{
    initial_energy::_CYVLayerQ,
    opening_energy::_CYVLayerQ,
    current_energy::_CYVLayerQ,
    last_losses::NTuple{2,_CYVLayerQ},
    total_loss::_CYVLayerQ,
    last_vacuum_defect::_CYVLayerQ,
    total_vacuum_defect::_CYVLayerQ,
    last_materialization_bounds::NTuple{2,_CYVLayerQ},
    total_materialization_bounds::NTuple{2,_CYVLayerQ},
}
const _CYVDrivenLayerPhase = NamedTuple{
    (fieldnames(_CYVLayerPhase)..., :last_source_work, :total_source_work),
    Tuple{fieldtypes(_CYVLayerPhase)...,_CYVLayerQ,_CYVLayerQ},
}

mutable struct _CUDAVacuumConductiveLayer
    const factors::NTuple{2,_CHF}
    const coefficient_error::NTuple{2,_CYVLayerQ}
    const multiplication_error::NTuple{2,_CYVLayerQ}
    const predamped::_CUDAYeeVacuumFields
    const middle::_CUDAYeeVacuumFields
    const bins::_CHStatus
    const receipt::Vector{Int64}
    opening::_CUDAYeeVacuumFields
    phase::Union{Nothing,_CYVLayerPhase,_CYVDrivenLayerPhase}
end

mutable struct _CUDAVacuumCurrent
    accepted::NTuple{2,_CHF}
    candidate::NTuple{2,_CHF}
    const bins::_CHStatus
    const receipt::Vector{Int64}
end

mutable struct _ResidentCUDAYeeVacuum{C} <: _CH.CUDAYeeEMStepper
    const configuration::C
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const status::_CHStatus
    const busy::Threads.Atomic{Bool}
    fields::_CUDAYeeVacuumFields
    candidate::_CUDAYeeVacuumFields
    const layer::Union{Nothing,_CUDAVacuumConductiveLayer}
    const current::Union{Nothing,_CUDAVacuumCurrent}
    time::Float64
    step::Int
end

_cyv_pair(n) = ntuple(_ -> _ch_float(n), 2)
_cyv_arrays(f::_CUDAYeeVacuumFields) = (f.E..., f.B...)
_cyv_pec(cfg) = get(cfg, :boundary, :periodic) === :pec
_cyv_nodes(cfg) = only(cfg.n) + Int(_cyv_pec(cfg))
_cyv_fields(n, nodes = n) = _CUDAYeeVacuumFields(_cyv_pair(nodes), _cyv_pair(n))

function _cyv_factors(h, speed, cfl, dx)
    h < cfl || throw(ArgumentError("$_CYV_CONTEXT requires a strictly sub-CFL interval"))
    alpha, beta = _cye_coefficients(h, speed, dx)
    Q = _CH._exact_rational
    2 * Q(alpha) * Q(beta) < 1 ||
        throw(ArgumentError("$_CYV_CONTEXT represented coefficients exceed the stability bound"))
    return alpha, beta
end

function _cyv_configuration(
    n,
    L,
    dt,
    c,
    boundaries = (:periodic,),
    conductive_layer = nothing,
    prescribed_current = false,
)
    Sys.WORD_SIZE == 64 || throw(ArgumentError("$_CYV_CONTEXT requires a 64-bit host"))
    length(n) == length(L) == 1 && n[1] isa Integer && L[1] isa Float64 ||
        throw(ArgumentError("$_CYV_CONTEXT needs one integer cell count and Float64 length"))
    2 <= n[1] <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("$_CYV_CONTEXT grid exceeds its index range"))
    boundaries in ((:periodic,), (:pec,)) ||
        throw(ArgumentError("$_CYV_CONTEXT boundaries must be (:periodic,) or (:pec,)"))
    grid = _CH.YeeGrid((Int(only(n)),), L; boundaries)
    h = _ch_positive("Yee vacuum dt", _ch_duration(dt))
    speed = _ch_positive("Yee vacuum c", _cye_signed(c, "wave speed"))
    cfl = _CH._yee_cfl(grid, speed)
    alpha, beta = _cyv_factors(h, speed, cfl, only(grid.dx))
    cfg = (
        n = grid.n,
        L = grid.L,
        dx = grid.dx,
        dt = h,
        c = speed,
        cfl = cfl,
        magnetic_factor = alpha,
        electric_factor = beta,
        stencil = :periodic_transverse_yee_kdk,
    )
    if !only(grid.periodic)
        cfg = merge(cfg, (stencil = :pec_transverse_yee_kdk, boundary = :pec))
    end
    layer = _cyv_layer_configuration(grid, h, conductive_layer)
    layer === nothing || (cfg = merge(cfg, (; conductive_layer = layer)))
    if prescribed_current
        layer === nothing && throw(
            ArgumentError(
                "$_CYV_CONTEXT prescribed transverse current requires an active PEC layer",
            ),
        )
        _cyv_bin_headroom(_cyv_nodes(cfg), 4)
        cfg = merge(cfg, (prescribed_current = :resident_transverse_nodal_impulse_v1,))
    end
    return cfg
end

function _cyv_scope(f, ctx, stream)
    return _ch_scope(ctx, stream) do
        try
            return f()
        catch
            CUDA.synchronize(stream)
            rethrow()
        end
    end
end

_cyv_scope(f, st::_ResidentCUDAYeeVacuum) = _cyv_scope(f, st.context, st.stream)

function _cyv_seed!(dest, seed, st)
    n = length(first(dest))
    if seed === nothing
        foreach(a -> fill!(a, 0.0), dest)
    elseif seed isa NTuple{2,Vector{Float64}}
        foreach(a -> _ch_host_vector(a, Float64, n), seed)
        _ch_host_supported(seed)
        foreach(copyto!, dest, seed)
    elseif seed isa NTuple{2,_CHF}
        foreach(a -> _ch_leaf(a, n, st.context, st.device), seed)
        foreach(copyto!, dest, seed)
    else
        throw(ArgumentError("$_CYV_CONTEXT seeds require two ordinary Float64 CPU or CUDA vectors"))
    end
    return nothing
end

function _cyv_storage(st)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("$_CYV_CONTEXT requires nearest rounding and gradual underflow"))
    n, nodes = only(st.configuration.n), _cyv_nodes(st.configuration)
    for f in (st.fields, st.candidate)
        foreach(a -> _ch_leaf(a, nodes, st.context, st.device), f.E)
        foreach(a -> _ch_leaf(a, n, st.context, st.device), f.B)
    end
    _ch_leaf(st.status, 3, st.context, st.device)
    _cyv_layer_storage(st.layer, st)
    _cyv_current_storage(st.current, st)
    _ch_independent(_cyv_owned(st))
    return nothing
end

_cyv_owned(st) = (
    _cyv_arrays(st.fields)...,
    _cyv_arrays(st.candidate)...,
    _cyv_layer_arrays(st.layer)...,
    _cyv_current_arrays(st.current)...,
    st.status,
)

function _cyv_operation(f, st)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("$_CYV_CONTEXT state already has an active operation"))
    try
        _cyv_storage(st)
        return f()
    finally
        Threads.atomic_xchg!(st.busy, false)
    end
end

function _cyv_pec_values!(status, E, B, nodes)
    i = _ch_index()
    if i <= nodes
        wall = i == 1 || i == nodes
        @inbounds for c = 1:2
            value = E[c][i]
            _ch_supported(value) && (!wall || _ch_zero(value)) || _ch_flag!(status, 2, i, c)
            if i < nodes
                _ch_supported(B[c][i]) || _ch_flag!(status, 2, i, c + 2)
            end
        end
    end
    return nothing
end

function _cyv_field_values(st, fields)
    if _cyv_pec(st.configuration)
        return _ch_launch!(
            st,
            "PEC Yee vacuum fields",
            _cyv_pec_values!,
            _cyv_nodes(st.configuration),
            fields.E,
            fields.B,
        )
    end
    return _ch_launch!(
        st,
        "Yee vacuum fields",
        _ch_vector_values!,
        only(st.configuration.n),
        _cyv_arrays(fields),
    )
end

function _cyv_pec_electric!(status, out, E, B, factor, impulse, nodes)
    i = _ch_index()
    if i <= nodes
        @inbounds if i == 1 || i == nodes
            # Boundaries are validated first. Carry their exact stored zeros.
            out[1][i], out[2][i] = E[1][i], E[2][i]
        else
            y, oky = _cye_curl_increment(B[2][i], B[2][i-1], factor)
            z, okz = _cye_curl_increment(B[1][i], B[1][i-1], factor)
            ey, ez = CUDA.sub_rn(E[1][i], y), CUDA.add_rn(E[2][i], z)
            oky && okz && _ch_supported(ey) && _ch_supported(ez) || _ch_flag!(status, 2, i, 3)
            ey, ez, resolved = _cyv_current_electric(ey, ez, impulse, i)
            resolved || _ch_flag!(status, 2, i, 3)
            out[1][i], out[2][i] = ey, ez
        end
    end
    return nothing
end

function _cyv_field_step!(st, fields = st.fields, trial = st.candidate, impulse = nothing)
    cfg = st.configuration
    n = only(cfg.n)
    _cyv_pec(cfg) || return _cye_field_step!(st, n, fields, trial, nothing)
    return _cyv_pec_step!(st, fields, trial, impulse, _ch_launch!)
end

function _cyv_pec_step!(st, fields, trial, impulse, launch::F, cfg = st.configuration) where {F}
    n = only(cfg.n)
    nodes = _cyv_nodes(cfg)
    alpha, beta = cfg.magnetic_factor, cfg.electric_factor
    # Launch over n cells with n+1 electric nodes. The shared forward
    # derivative therefore reads i+1 for every valid cell, including the last.
    launch(
        st,
        "PEC magnetic half step",
        _cye_magnetic!,
        n,
        trial.B,
        fields.B,
        fields.E,
        alpha,
        nodes,
    )
    launch(
        st,
        "PEC electric step",
        _cyv_pec_electric!,
        nodes,
        trial.E,
        fields.E,
        trial.B,
        beta,
        impulse,
    )
    launch(
        st,
        "PEC magnetic final half step",
        _cye_magnetic!,
        n,
        trial.B,
        trial.B,
        trial.E,
        alpha,
        nodes,
    )
    return nothing
end

"""
    cuda_yee_em_stepper(n, L; dt, c=1, E=nothing, B=nothing,
                        boundaries=(:periodic,), conductive_layer=nothing, prescribed_current=false)

Construct a ready D1 Float64 vacuum Maxwell state on the active CUDA
device. Supply `E=(Ey,Ez)` at nodes and `B=(By,Bz)` at right faces as ordinary
CPU vectors or DeviceMemory CuVectors on that device. Omitted pairs are zero.
With `boundaries=(:pec,)`, electric components have `n+1` nodes with stored
zero endpoints, and magnetic components have `n` cells.
Set `conductive_layer=(cells=((left,right),), peak_rate=((left,right),))`
to apply symmetric fixed conductivity half steps on the PEC domain.
`prescribed_current=true` admits a transverse `current_impulse=(Iy, Iz)`
on a positive step with an active PEC layer. The supplied nodal impulse is
the time integral of current density in Ampère's law with permittivity one.
Both polarizations advance with `step!(state)` or `step_maxwell!(state, dt)`.
"""
function _CH.cuda_yee_em_stepper(
    n::Tuple,
    L::Tuple;
    dt::Real,
    c::Real = 1,
    E = nothing,
    B = nothing,
    boundaries = (:periodic,),
    conductive_layer = nothing,
    prescribed_current::Bool = false,
)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("$_CYV_CONTEXT requires nearest rounding and gradual underflow"))
    cfg = _cyv_configuration(n, L, dt, c, boundaries, conductive_layer, prescribed_current)
    CUDA.functional() || throw(ArgumentError("$_CYV_CONTEXT requires a functional CUDA device"))
    ctx, dev = CUDA.context(), CUDA.device()
    stream = CUDA.CuStream()
    return _cyv_scope(ctx, stream) do
        n, nodes = only(cfg.n), _cyv_nodes(cfg)
        st = _ResidentCUDAYeeVacuum(
            cfg,
            ctx,
            dev,
            stream,
            CUDA.CuArray{Int64,1,CUDA.DeviceMemory}(undef, 3),
            Threads.Atomic{Bool}(false),
            _cyv_fields(n, nodes),
            _cyv_fields(n, nodes),
            _cyv_allocate_layer(cfg),
            _cyv_allocate_current(cfg),
            0.0,
            0,
        )
        _cyv_storage(st)
        _cyv_seed!(st.fields.E, E, st)
        _cyv_seed!(st.fields.B, B, st)
        _cyv_field_values(st, st.fields)
        _cyv_initialize_layer!(st.layer, st)
        return st
    end
end

_CH.maxwell_cfl(st::_ResidentCUDAYeeVacuum) = st.configuration.cfl

function _CH.step_maxwell!(st::_ResidentCUDAYeeVacuum, dt::Real; current_impulse = nothing)
    return _cyv_operation(st) do
        cfg = st.configuration
        h = _ch_duration(dt, cfg.dt)
        st.step >= 0 && isequal(st.time, _CH._fixed_step_replayed_time(cfg.dt, st.step)) ||
            throw(ArgumentError("$_CYV_CONTEXT clock differs from its fixed step history"))
        if _ch_zero(h)
            current_impulse === nothing ||
                throw(ArgumentError("$_CYV_CONTEXT current impulse requires a positive step"))
            _cyv_scope(st) do
                _cyv_field_values(st, st.fields)
                _cyv_validate_layer_ready!(st.layer, st)
            end
            return st
        end
        time, step = _CH._validated_step_clock(st.time, st.step, h)
        phase = _cyv_scope(st) do
            _cyv_field_values(st, st.fields)
            impulse = _cyv_prepare_current!(st.current, st, current_impulse)
            return _cyv_candidate_step!(st.layer, st, impulse)
        end
        _cyv_publish_fields!(st.layer, st, phase)
        _cyv_publish_current!(st.current)
        st.time, st.step = time, step
        return st
    end
end

_CH.step!(st::_ResidentCUDAYeeVacuum; dt::Real = st.configuration.dt, current_impulse = nothing) =
    _CH.step_maxwell!(st, dt; current_impulse)
_CH.step!(st::_ResidentCUDAYeeVacuum, dt::Real; current_impulse = nothing) =
    _CH.step_maxwell!(st, dt; current_impulse)

include("vacuum_conductive_layer.jl")
include("vacuum_current.jl")
