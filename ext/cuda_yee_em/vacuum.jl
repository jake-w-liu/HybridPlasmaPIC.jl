const _CYV_CONTEXT = "CUDA Yee vacuum"

struct _CUDAYeeVacuumFields
    E::NTuple{2,_CHF}
    B::NTuple{2,_CHF}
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
    time::Float64
    step::Int
end

_cyv_pair(n) = ntuple(_ -> _ch_float(n), 2)
_cyv_arrays(f::_CUDAYeeVacuumFields) = (f.E..., f.B...)
_cyv_fields(n) = _CUDAYeeVacuumFields(_cyv_pair(n), _cyv_pair(n))

function _cyv_configuration(n, L, dt, c)
    Sys.WORD_SIZE == 64 || throw(ArgumentError("$_CYV_CONTEXT requires a 64-bit host"))
    length(n) == length(L) == 1 && n[1] isa Integer && L[1] isa Float64 ||
        throw(ArgumentError("$_CYV_CONTEXT needs one integer cell count and Float64 length"))
    2 <= n[1] <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("$_CYV_CONTEXT grid exceeds its index range"))
    grid = _CH.YeeGrid((Int(only(n)),), L; boundaries = (:periodic,))
    h = _ch_positive("Yee vacuum dt", _ch_duration(dt))
    speed = _ch_positive("Yee vacuum c", _cye_signed(c, "wave speed"))
    cfl = _CH._yee_cfl(grid, speed)
    h < cfl || throw(ArgumentError("$_CYV_CONTEXT requires a strictly sub-CFL interval"))
    alpha, beta = _cye_coefficients(h, speed, only(grid.dx))
    Q = _CH._exact_rational
    2 * Q(alpha) * Q(beta) < 1 ||
        throw(ArgumentError("$_CYV_CONTEXT represented coefficients exceed the stability bound"))
    return (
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
    n = only(st.configuration.n)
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
    n = only(st.configuration.n)
    arrays = (_cyv_arrays(st.fields)..., _cyv_arrays(st.candidate)...)
    foreach(a -> _ch_leaf(a, n, st.context, st.device), arrays)
    _ch_leaf(st.status, 3, st.context, st.device)
    _ch_independent((arrays..., st.status))
    return nothing
end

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

function _cyv_field_values(st, fields)
    return _ch_launch!(
        st,
        "Yee vacuum fields",
        _ch_vector_values!,
        only(st.configuration.n),
        _cyv_arrays(fields),
    )
end

"""
    cuda_yee_em_stepper(n, L; dt, c=1, E=nothing, B=nothing)

Construct a ready periodic D1 Float64 vacuum Maxwell state on the active CUDA
device. Supply `E=(Ey,Ez)` at nodes and `B=(By,Bz)` at right faces as ordinary
CPU vectors or DeviceMemory CuVectors on that device. Omitted pairs are zero.
Both polarizations advance with `step!(state)` or `step_maxwell!(state, dt)`.
"""
function _CH.cuda_yee_em_stepper(
    n::Tuple,
    L::Tuple;
    dt::Real,
    c::Real = 1,
    E = nothing,
    B = nothing,
)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("$_CYV_CONTEXT requires nearest rounding and gradual underflow"))
    cfg = _cyv_configuration(n, L, dt, c)
    CUDA.functional() || throw(ArgumentError("$_CYV_CONTEXT requires a functional CUDA device"))
    ctx, dev = CUDA.context(), CUDA.device()
    stream = CUDA.CuStream()
    return _cyv_scope(ctx, stream) do
        n = only(cfg.n)
        st = _ResidentCUDAYeeVacuum(
            cfg,
            ctx,
            dev,
            stream,
            CUDA.CuArray{Int64,1,CUDA.DeviceMemory}(undef, 3),
            Threads.Atomic{Bool}(false),
            _cyv_fields(n),
            _cyv_fields(n),
            0.0,
            0,
        )
        _cyv_storage(st)
        _cyv_seed!(st.fields.E, E, st)
        _cyv_seed!(st.fields.B, B, st)
        _cyv_field_values(st, st.fields)
        return st
    end
end

_CH.maxwell_cfl(st::_ResidentCUDAYeeVacuum) = st.configuration.cfl

function _CH.step_maxwell!(st::_ResidentCUDAYeeVacuum, dt::Real)
    return _cyv_operation(st) do
        cfg = st.configuration
        h = _ch_duration(dt, cfg.dt)
        if _ch_zero(h)
            _cyv_scope(st) do
                _cyv_field_values(st, st.fields)
            end
            return st
        end
        time, step = _CH._validated_step_clock(st.time, st.step, h)
        time > st.time || throw(ArgumentError("$_CYV_CONTEXT time must advance"))
        _cyv_scope(st) do
            _cyv_field_values(st, st.fields)
            _cye_field_step!(st, only(cfg.n), st.fields, st.candidate, nothing)
        end
        st.fields, st.candidate = st.candidate, st.fields
        st.time, st.step = time, step
        return st
    end
end

_CH.step!(st::_ResidentCUDAYeeVacuum; dt::Real = st.configuration.dt) = _CH.step_maxwell!(st, dt)
_CH.step!(st::_ResidentCUDAYeeVacuum, dt::Real) = _CH.step_maxwell!(st, dt)
