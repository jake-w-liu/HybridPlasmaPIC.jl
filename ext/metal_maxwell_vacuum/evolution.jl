const _MVM_CONTEXT = "Metal Maxwell vacuum"

struct _MetalVacuumFields
    E::NTuple{2,_MESF}
    B::NTuple{2,_MESF}
end

mutable struct _ResidentMetalVacuum{C,D} <: _MES.MetalMaxwellVacuum
    const configuration::C
    const device::D
    fields::_MetalVacuumFields
    candidate::_MetalVacuumFields
    const flag::_MESFlag
    time::Float32
    step::Int
    const busy::Threads.Atomic{Bool}
end

_mvm_pair(n) = ntuple(_ -> _mes_float(n), 2)
_mvm_arrays(fields::_MetalVacuumFields) = (fields.E..., fields.B...)

@inline function _mvm_field_update(old, plus, minus, factor)
    difference, differenced = _mes_add(plus, -minus)
    change, multiplied = _mes_mul(factor, difference)
    value, added = _mes_add(old, change)
    resolved =
        _mes_supported(old) &&
        _mes_supported(plus) &&
        _mes_supported(minus) &&
        differenced &&
        multiplied &&
        added
    return value, resolved
end

function _mvm_magnetic!(flag, count, out, B, E, coefficient)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        successor = _mes_next(i, count)
        @inbounds begin
            by, yok = _mvm_field_update(B[1][i], E[2][successor], E[2][i], coefficient)
            bz, zok = _mvm_field_update(B[2][i], E[1][successor], E[1][i], -coefficient)
            yok && zok || _mes_mark!(flag)
            out[1][i], out[2][i] = by, bz
        end
    end
    return nothing
end

function _mvm_electric!(flag, count, out, E, B, coefficient)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        predecessor = _mes_previous(i, count)
        @inbounds begin
            ey, yok = _mvm_field_update(E[1][i], B[2][i], B[2][predecessor], -coefficient)
            ez, zok = _mvm_field_update(E[2][i], B[1][i], B[1][predecessor], coefficient)
            yok && zok || _mes_mark!(flag)
            out[1][i], out[2][i] = ey, ez
        end
    end
    return nothing
end

function _mvm_parameter(name, value)
    result = _MES._require_finite_positive_real(name, value, Float32)
    _mes_supported(result) || throw(ArgumentError("$_MVM_CONTEXT $name must be normal Float32"))
    return result
end

function _mvm_configuration(g, dt, c)
    all(g.periodic) || throw(ArgumentError("$_MVM_CONTEXT requires a periodic Yee grid"))
    only(g.n) <= _MES_GRID_LIMIT ||
        throw(ArgumentError("$_MVM_CONTEXT grid exceeds the supported Metal index range"))
    h, speed = _mvm_parameter("dt", dt), _mvm_parameter("c", c)
    cfl = _MES._yee_cfl(g, speed)
    h < cfl || throw(ArgumentError("$_MVM_CONTEXT dt must be strictly below the Yee CFL bound"))
    Q = _MES._exact_rational
    ratio = Q(h) / Q(only(g.dx))
    alpha = _mvm_parameter("magnetic half-kick coefficient", _MES._from_exact(Float32, ratio / 2))
    beta = _mvm_parameter("electric coefficient", _MES._from_exact(Float32, ratio * Q(speed)^2))
    2 * Q(alpha) * Q(beta) < 1 || throw(
        ArgumentError(
            "$_MVM_CONTEXT represented coefficients exceed the strict Yee stability bound",
        ),
    )
    return (
        n = g.n,
        L = g.L,
        dx = g.dx,
        dt = h,
        c = speed,
        cfl = cfl,
        alpha = alpha,
        beta = beta,
        stencil = :periodic_transverse_yee_kdk,
    )
end

function _mvm_seed(seed, n, dev, label; owner = _MVM_CONTEXT)
    if seed isa NTuple{2,Vector{Float32}}
        _mes_host_physical(seed, n; owner)
        return map(_mes_upload, seed)
    end
    arrays = _mvm_pair(n)
    if seed === nothing
        foreach(array -> fill!(array, 0.0f0), arrays)
    elseif seed isa NTuple{2,_MESF}
        foreach(array -> _mes_storage_leaf(array, n, dev; owner), seed)
        foreach(copyto!, arrays, seed)
    else
        throw(
            ArgumentError(
                "$owner $label requires two ordinary CPU or private Metal Float32 vectors",
            ),
        )
    end
    return arrays
end

function _mvm_storage(st)
    Metal.device() == st.device ||
        throw(ArgumentError("$_MVM_CONTEXT operation requires its bound task device"))
    _MES._boris_accuracy_mode() ||
        throw(ArgumentError("$_MVM_CONTEXT requires nearest host rounding and gradual underflow"))
    n = only(st.configuration.n)
    arrays = (_mvm_arrays(st.fields)..., _mvm_arrays(st.candidate)...)
    foreach(a -> _mes_storage_leaf(a, n, st.device; owner = _MVM_CONTEXT), arrays)
    _mes_storage_leaf(st.flag, 1, st.device; owner = _MVM_CONTEXT)
    _mes_independent((arrays..., st.flag); owner = _MVM_CONTEXT)
    return nothing
end

function _mvm_operation(f, st)
    _mes_acquire(st; owner = _MVM_CONTEXT)
    try
        _mvm_storage(st)
        return f()
    finally
        _mes_release(st)
    end
end

function _mvm_validate_fields!(st, fields, label)
    fill!(st.flag, UInt32(0))
    _mes_launch!(st, _mes_validate_fields!, only(st.configuration.n), _mvm_arrays(fields))
    _mes_ready!(st, label; owner = _MVM_CONTEXT)
    return nothing
end

function _MES.metal_maxwell_vacuum(g::_MES.YeeGrid; kwargs...)
    throw(ArgumentError("$_MVM_CONTEXT requires a one-dimensional Float32 Yee grid"))
end

"""
    metal_maxwell_vacuum(g::YeeGrid{1,Float32}; dt, c=1, E=nothing, B=nothing)

Construct a ready-to-step periodic vacuum Maxwell state. The electric pair
`(Ey, Ez)` lives at integer nodes and the magnetic pair `(By, Bz)` lives at
half-cell faces. Seeds may be ordinary CPU or private Metal Float32 pairs.
Omitted pairs are zero. See `docs/METAL_MAXWELL_VACUUM.md`.
"""
function _MES.metal_maxwell_vacuum(
    g::_MES.YeeGrid{1,Float32};
    dt::Real,
    c::Real = 1,
    E = nothing,
    B = nothing,
)
    cfg = _mvm_configuration(g, dt, c)
    _metal_functional() || throw(ArgumentError("$_MVM_CONTEXT requires a functional Metal device"))
    dev, n = Metal.device(), only(cfg.n)
    return _mes_batch() do
        fields = _MetalVacuumFields(_mvm_seed(E, n, dev, "E"), _mvm_seed(B, n, dev, "B"))
        candidate = _MetalVacuumFields(_mvm_pair(n), _mvm_pair(n))
        st = _ResidentMetalVacuum(
            cfg,
            dev,
            fields,
            candidate,
            _MESFlag(UInt32[0]),
            0.0f0,
            0,
            Threads.Atomic{Bool}(false),
        )
        _mvm_storage(st)
        _mvm_validate_fields!(st, fields, "initial fields")
        return st
    end
end

_MES.maxwell_cfl(st::_ResidentMetalVacuum) = st.configuration.cfl

"""
    step_maxwell!(st::MetalMaxwellVacuum, dt)

Advance the bound Metal fields by one fixed positive step. The magnetic
half-kick, electric drift and second magnetic half-kick use resident device
buffers. Successful synchronization publishes the candidate and clock together.
"""
function _MES.step_maxwell!(st::_ResidentMetalVacuum, dt::Real)
    return _mvm_operation(st) do
        cfg = st.configuration
        h = _mvm_parameter("dt", dt)
        isequal(h, cfg.dt) || throw(ArgumentError("$_MVM_CONTEXT requires its fixed timestep"))
        next_time, next_step = _MES._validated_step_clock(st.time, st.step, h)
        next_time > st.time || throw(ArgumentError("$_MVM_CONTEXT time must advance"))
        _mes_batch() do
            fill!(st.flag, UInt32(0))
            n = only(cfg.n)
            old, next = st.fields, st.candidate
            _mes_launch!(st, _mvm_magnetic!, n, next.B, old.B, old.E, cfg.alpha)
            _mes_launch!(st, _mvm_electric!, n, next.E, old.E, next.B, cfg.beta)
            # Each thread reads and replaces only its own half-step B entry.
            _mes_launch!(st, _mvm_magnetic!, n, next.B, next.B, next.E, cfg.alpha)
            _mes_ready!(st, "Yee stages"; owner = _MVM_CONTEXT)
        end
        st.fields, st.candidate = st.candidate, st.fields
        st.time, st.step = next_time, next_step
        return st
    end
end

_MES.step!(st::_ResidentMetalVacuum; dt::Real = st.configuration.dt) = _MES.step_maxwell!(st, dt)
