const _MVM_CONTEXT = "Metal Maxwell vacuum"

struct _MetalVacuumFields
    E::NTuple{2,_MESF}
    B::NTuple{2,_MESF}
end

const _MVMLayerQ = Rational{BigInt}
const _MVMLayerPhase = @NamedTuple{
    initial_energy::_MVMLayerQ,
    opening_energy::_MVMLayerQ,
    current_energy::_MVMLayerQ,
    last_losses::NTuple{2,_MVMLayerQ},
    total_loss::_MVMLayerQ,
    last_vacuum_defect::_MVMLayerQ,
    total_vacuum_defect::_MVMLayerQ,
    last_materialization_bounds::NTuple{2,_MVMLayerQ},
    total_materialization_bounds::NTuple{2,_MVMLayerQ},
}

const _MVMDrivenLayerPhase = @NamedTuple{
    initial_energy::_MVMLayerQ,
    opening_energy::_MVMLayerQ,
    current_energy::_MVMLayerQ,
    last_losses::NTuple{2,_MVMLayerQ},
    total_loss::_MVMLayerQ,
    last_vacuum_defect::_MVMLayerQ,
    total_vacuum_defect::_MVMLayerQ,
    last_materialization_bounds::NTuple{2,_MVMLayerQ},
    total_materialization_bounds::NTuple{2,_MVMLayerQ},
    last_source_work::_MVMLayerQ,
    total_source_work::_MVMLayerQ,
}

mutable struct _MetalVacuumConductiveLayer
    const factors::NTuple{2,_MESF}
    const coefficient_error::NTuple{2,_MVMLayerQ}
    const multiplication_error::NTuple{2,_MVMLayerQ}
    const predamped::_MetalVacuumFields
    const middle::_MetalVacuumFields
    const bins::_MESFlag
    const receipt::Vector{UInt32}
    opening::_MetalVacuumFields
    phase::Union{Nothing,_MVMLayerPhase,_MVMDrivenLayerPhase}
end

mutable struct _MetalVacuumCurrent
    accepted::NTuple{2,_MESF}
    candidate::NTuple{2,_MESF}
    const bins::_MESFlag
    const receipt::Vector{UInt32}
end

mutable struct _ResidentMetalVacuum{C,D} <: _MES.MetalMaxwellVacuum
    const configuration::C
    const device::D
    fields::_MetalVacuumFields
    candidate::_MetalVacuumFields
    const layer::Union{Nothing,_MetalVacuumConductiveLayer}
    const current::Union{Nothing,_MetalVacuumCurrent}
    const flag::_MESFlag
    time::Float32
    step::Int
    const busy::Threads.Atomic{Bool}
end

_mvm_pair(n) = ntuple(_ -> _mes_float(n), 2)
_mvm_arrays(fields::_MetalVacuumFields) = (fields.E..., fields.B...)
_mvm_pec(cfg) = get(cfg, :boundary, :periodic) === :pec
_mvm_nodes(cfg) = only(cfg.n) + Int(_mvm_pec(cfg))
_mvm_fields(n, nodes) = _MetalVacuumFields(_mvm_pair(nodes), _mvm_pair(n))

include("conductive_layer.jl")
include("current.jl")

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

function _mvm_magnetic!(flag, count, out, B, E, coefficient, nodes)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        successor = _mes_next(i, nodes)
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

function _mvm_pec_electric!(flag, nodes, out, E, B, coefficient, impulse)
    i = _mes_index()
    if i <= nodes && !_mes_failed(flag)
        @inbounds if i == 1 || i == nodes
            out[1][i], out[2][i] = E[1][i], E[2][i]
        else
            ey, yok = _mvm_field_update(E[1][i], B[2][i], B[2][i-1], -coefficient)
            ez, zok = _mvm_field_update(E[2][i], B[1][i], B[1][i-1], coefficient)
            ey, ez, drove = _mvm_current_electric(ey, ez, impulse, i)
            yok && zok && drove || _mes_mark!(flag)
            out[1][i], out[2][i] = ey, ez
        end
    end
    return nothing
end

function _mvm_pec_trace!(flag, count, E, nodes)
    if _mes_index() <= count
        @inbounds begin
            _mes_zero(E[1][1]) &&
                _mes_zero(E[2][1]) &&
                _mes_zero(E[1][nodes]) &&
                _mes_zero(E[2][nodes]) || _mes_mark!(flag)
        end
    end
    return nothing
end

function _mvm_parameter(name, value)
    result = _MES._require_finite_positive_real(name, value, Float32)
    _mes_supported(result) || throw(ArgumentError("$_MVM_CONTEXT $name must be normal Float32"))
    return result
end

function _mvm_configuration(g, dt, c, conductive_layer = nothing, prescribed_current = false)
    pec = !only(g.periodic)
    only(g.n) <= _MES_GRID_LIMIT - Int(pec) ||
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
    cfg = (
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
    conductive_layer === nothing ||
        pec ||
        throw(ArgumentError("$_MVM_CONTEXT conductive layer requires stationary PEC"))
    pec && (cfg = merge(cfg, (stencil = :pec_transverse_yee_kdk, boundary = :pec)))
    layer = _mvm_layer_configuration(g, h, conductive_layer)
    layer === nothing || (cfg = merge(cfg, (conductive_layer = layer,)))
    if prescribed_current
        layer !== nothing || throw(
            ArgumentError(
                "$_MVM_CONTEXT prescribed transverse current requires an active PEC layer",
            ),
        )
        cfg = merge(cfg, (prescribed_current = :resident_transverse_nodal_impulse_v1,))
    end
    return cfg
end

_mvm_owned(st) = (
    _mvm_arrays(st.fields)...,
    _mvm_arrays(st.candidate)...,
    st.flag,
    _mvm_layer_arrays(st.layer)...,
    _mvm_current_arrays(st.current)...,
)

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
    cfg = st.configuration
    electric = (st.fields.E..., st.candidate.E...)
    magnetic = (st.fields.B..., st.candidate.B...)
    foreach(a -> _mes_storage_leaf(a, _mvm_nodes(cfg), st.device; owner = _MVM_CONTEXT), electric)
    foreach(a -> _mes_storage_leaf(a, only(cfg.n), st.device; owner = _MVM_CONTEXT), magnetic)
    _mes_storage_leaf(st.flag, 1, st.device; owner = _MVM_CONTEXT)
    _mvm_layer_storage(st.layer, st)
    _mvm_current_storage(st.current, st)
    _mes_independent(_mvm_owned(st); owner = _MVM_CONTEXT)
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
    cfg = st.configuration
    if _mvm_pec(cfg)
        nodes = _mvm_nodes(cfg)
        _mes_launch!(st, _mes_validate_fields!, nodes, fields.E)
        _mes_launch!(st, _mes_validate_fields!, only(cfg.n), fields.B)
        _mes_launch!(st, _mvm_pec_trace!, 1, fields.E, nodes)
    else
        _mes_launch!(st, _mes_validate_fields!, only(cfg.n), _mvm_arrays(fields))
    end
    _mes_ready!(st, label; owner = _MVM_CONTEXT)
    return nothing
end

function _MES.metal_maxwell_vacuum(g::_MES.YeeGrid; kwargs...)
    throw(ArgumentError("$_MVM_CONTEXT requires a one-dimensional Float32 Yee grid"))
end

"""
    metal_maxwell_vacuum(g::YeeGrid{1,Float32}; dt, c=1, E=nothing, B=nothing,
                        conductive_layer=nothing, prescribed_current=false)

Construct a ready-to-step periodic or stationary PEC vacuum Maxwell state.
The electric pair `(Ey, Ez)` lives at integer nodes and the magnetic pair
`(By, Bz)` at half-cell faces. For PEC, the electric pair has one additional
node and zero tangential field at both walls. Seeds may be ordinary CPU or
private Metal Float32 pairs. Omitted pairs are zero. A PEC grid also accepts a
`conductive_layer=(cells, peak_rate, profile)` named tuple for symmetric
conductive damping. With an active layer, `prescribed_current=true` admits
a resident transverse `(Iy, Iz)` nodal impulse at each step. See
`docs/METAL_MAXWELL_VACUUM.md`.
"""
function _MES.metal_maxwell_vacuum(
    g::_MES.YeeGrid{1,Float32};
    dt::Real,
    c::Real = 1,
    E = nothing,
    B = nothing,
    conductive_layer = nothing,
    prescribed_current::Bool = false,
)
    cfg = _mvm_configuration(g, dt, c, conductive_layer, prescribed_current)
    _metal_functional() || throw(ArgumentError("$_MVM_CONTEXT requires a functional Metal device"))
    dev, n, nodes = Metal.device(), only(cfg.n), _mvm_nodes(cfg)
    return _mes_batch() do
        fields = _MetalVacuumFields(_mvm_seed(E, nodes, dev, "E"), _mvm_seed(B, n, dev, "B"))
        candidate = _mvm_fields(n, nodes)
        st = _ResidentMetalVacuum(
            cfg,
            dev,
            fields,
            candidate,
            _mvm_allocate_layer(cfg),
            _mvm_allocate_current(cfg),
            _MESFlag(UInt32[0]),
            0.0f0,
            0,
            Threads.Atomic{Bool}(false),
        )
        _mvm_storage(st)
        _mvm_validate_fields!(st, fields, "initial fields")
        _mvm_initialize_layer!(st.layer, st)
        return st
    end
end

_MES.maxwell_cfl(st::_ResidentMetalVacuum) = st.configuration.cfl

function _mvm_field_step!(st, old, next, impulse = nothing)
    cfg = st.configuration
    n, nodes = only(cfg.n), _mvm_nodes(cfg)
    pec = _mvm_pec(cfg)
    pec && _mes_launch!(st, _mvm_pec_trace!, 1, old.E, nodes)
    _mes_launch!(st, _mvm_magnetic!, n, next.B, old.B, old.E, cfg.alpha, nodes)
    if pec
        _mes_launch!(st, _mvm_pec_electric!, nodes, next.E, old.E, next.B, cfg.beta, impulse)
    else
        _mes_launch!(st, _mvm_electric!, nodes, next.E, old.E, next.B, cfg.beta)
    end
    # Each thread reads and replaces only its own half-step B entry.
    _mes_launch!(st, _mvm_magnetic!, n, next.B, next.B, next.E, cfg.alpha, nodes)
    return nothing
end

"""
    step_maxwell!(st::MetalMaxwellVacuum, dt; current_impulse=nothing)

Advance the bound Metal fields by one fixed positive step. The magnetic
half-kick, electric drift and second magnetic half-kick use resident device
buffers. Successful synchronization publishes the candidate and clock together.
On a driven conductive PEC state the optional current is time-integrated,
stored in two private Float32 nodal vectors, and zero at both PEC endpoints.
"""
function _MES.step_maxwell!(st::_ResidentMetalVacuum, dt::Real; current_impulse = nothing)
    return _mvm_operation(st) do
        cfg = st.configuration
        h = _mvm_parameter("dt", dt)
        isequal(h, cfg.dt) || throw(ArgumentError("$_MVM_CONTEXT requires its fixed timestep"))
        st.step >= 0 && isequal(st.time, _MES._fixed_step_replayed_time(cfg.dt, st.step)) ||
            throw(ArgumentError("$_MVM_CONTEXT clock differs from its fixed step history"))
        next_time, next_step = _MES._validated_step_clock(st.time, st.step, h)
        layer_phase = _mes_batch() do
            fill!(st.flag, UInt32(0))
            impulse = _mvm_prepare_current!(st.current, st, current_impulse)
            return _mvm_candidate_step!(st.layer, st, next_step, impulse)
        end
        _mvm_publish_fields!(st.layer, st, layer_phase)
        _mvm_publish_current!(st.current)
        st.time, st.step = next_time, next_step
        return st
    end
end

_MES.step!(st::_ResidentMetalVacuum; dt::Real = st.configuration.dt, current_impulse = nothing) =
    _MES.step_maxwell!(st, dt; current_impulse)
_MES.step!(st::_ResidentMetalVacuum, dt::Real; current_impulse = nothing) =
    _MES.step_maxwell!(st, dt; current_impulse)
