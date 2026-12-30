# Included inside HybridPlasmaPICCUDAExt, after the ordinary CUDA hooks.
const _CH = HybridPlasmaPIC
const _CHF = CUDA.CuArray{Float64,1,CUDA.DeviceMemory}
const _CHI = CUDA.CuArray{UInt64,1,CUDA.DeviceMemory}
const _CHT = CUDA.CuArray{UInt32,1,CUDA.DeviceMemory}
const _CHC = CUDA.CuArray{ComplexF64,1,CUDA.DeviceMemory}
const _CHStatus = CUDA.CuArray{Int64,1,CUDA.DeviceMemory}
const _CHParticle = _CH.ParticleSet{1,Float64,_CHF,_CHF,_CHF,_CHI,_CHT}
const _CHModel = Union{
    _CH.HybridModel{_CH.IsothermalElectrons{Float64}},
    _CH.HybridModel{_CH.PolytropicElectrons{Float64}},
    _CH.HybridModel{_CH.FieldAlignedConductingElectrons{Float64}},
    _CH.HybridModel{_CH.CGLElectrons{Float64}},
}
const _CH_POLICY = 1
# Current payloads record the serial variable-dt leapfrog map: the kick after a
# primed step spans last_dt/2 + dt/2.
const _CH_INTERVAL_POLICY = :variable_leapfrog_average_kick
const _CH_QUADRATIC_PRESSURE_POLICY = :quadratic_scaled_ratio_residual_rne
const _CH_DISSIPATION_POLICY = :full_even_current_laplacian_mixed_rk4_ion_recoil
# Several resistive species share the friction by the squares of their charges.
const _CH_FRICTION_POLICY = :full_even_current_laplacian_mixed_rk4_species_friction
const _CHDissipationRates =
    @NamedTuple{axial_speed::Float64, axial_field::Float64, inverse_density::Float64}
const _CH_INDEX_LIMIT = Int(typemax(Int32)) - 2

# With the notation of src/electrons/species_friction.jl, the friction of species s is
# η (parts[s] J + slips[s]) for each unit of charge, and Ohm's law has the field η (J + field).
struct _CUDAHybridFriction
    field::NTuple{3,_CHF}
    total::_CHF # P, the sum of the charge densities times the charges
    parts::Vector{_CHF}
    slips::Vector{NTuple{3,_CHF}}
end

_ch_friction_arrays(::Nothing) = ()
_ch_friction_arrays(w::_CUDAHybridFriction) =
    (w.field..., w.parts..., Iterators.flatten(w.slips)...)
_ch_friction_storage(::Nothing) = ()
_ch_friction_storage(w::_CUDAHybridFriction) = (w.total, _ch_friction_arrays(w)...)

struct _CUDAHybridFields
    n::_CHF
    ui::NTuple{3,_CHF}
    B::NTuple{3,_CHF}
    E::NTuple{3,_CHF}
    J::NTuple{3,_CHF}
    pe::_CHF
    gradp::Tuple{_CHF}
    ninv::_CHF
    friction::Union{Nothing,_CUDAHybridFriction} # only for several resistive species
    Eforce::Union{Nothing,NTuple{3,_CHF}} # ideal field, before the species reaction
end

_ch_field_arrays(f) = (f.n, f.ui..., f.B..., f.E..., f.J..., f.pe, f.gradp..., f.ninv)

struct _CUDAHybridMotion
    x::Tuple{_CHF}
    v::NTuple{3,_CHF}
    xmid::Tuple{_CHF}
    vpred::NTuple{3,_CHF}
    Ep::NTuple{3,_CHF}
    Bp::NTuple{3,_CHF}
    scales::NTuple{4,_CHF}
end

_ch_motion_arrays(w) = (w.x..., w.v..., w.xmid..., w.vpred..., w.Ep..., w.Bp..., w.scales...)

struct _CUDAHybridGrid{M}
    n::Tuple{Int}
    L::Tuple{Float64}
    dx::Tuple{Float64}
    metadata::M
    ik::_CHC
    gain::Float64
    full::Union{Nothing,_CHF}
    laplace_gain::Float64
    decay::Rational{BigInt}
end

_ch_grid_arrays(g::_CUDAHybridGrid) = g.full === nothing ? (g.ik,) : (g.ik, g.full)

struct _CUDAHybridFourier{P,Q}
    input::_CHC
    accumulator::_CHC
    forward::P
    inverse::Q
end

struct _CUDAHybridWork
    raw::NTuple{4,_CHF}
    frozen_n::_CHF
    frozen_ui::NTuple{3,_CHF}
    pe::_CHF
    gradp::Tuple{_CHF}
    ninv::_CHF
    trial::NTuple{3,_CHF}
    E::NTuple{3,_CHF}
    J::NTuple{3,_CHF}
    rates::NTuple{4,NTuple{3,_CHF}}
    lapJ::Union{Nothing,NTuple{2,_CHF}}
    friction::Union{Nothing,_CUDAHybridFriction}
end

_ch_work_arrays(w::_CUDAHybridWork) = (
    w.raw...,
    w.frozen_n,
    w.frozen_ui...,
    w.pe,
    w.gradp...,
    w.ninv,
    w.trial...,
    w.E...,
    w.J...,
    w.rates[1]...,
    w.rates[2]...,
    w.rates[3]...,
    w.rates[4]...,
    something(w.lapJ, ())...,
    _ch_friction_storage(w.friction)...,
)

# Kept out of isothermal and barotropic allocation paths.
struct _CHThermalPhase
    opening_B::NTuple{3,_CHF}
    opening_pressure::_CHF
    frozen_density::_CHF
    frozen_velocity::NTuple{3,_CHF}
    adiabatic::_CHF
    conduction::_CHF
end

_cht_phase_arrays(f) = (
    f.opening_B...,
    f.opening_pressure,
    f.frozen_density,
    f.frozen_velocity...,
    f.adiabatic,
    f.conduction,
)

struct _CHThermalWork
    trial::_CHF
    temperature::_CHF
    conductivity::_CHF
    face_exchange::_CHF
    divu::_CHF
    total::NTuple{4,_CHF}
    adiabatic::NTuple{4,_CHF}
    conduction::NTuple{4,_CHF}
end

_cht_work_arrays(w) = (
    w.trial,
    w.temperature,
    w.conductivity,
    w.face_exchange,
    w.divu,
    w.total...,
    w.adiabatic...,
    w.conduction...,
)

mutable struct _CHThermal
    const spectral::Bool
    accepted::_CHThermalPhase
    candidate::_CHThermalPhase
    const work::_CHThermalWork
    opening_time::Float64
end

_cht_arrays(::Nothing) = ()
_cht_arrays(t::_CHThermal) = (
    _cht_phase_arrays(t.accepted)...,
    _cht_phase_arrays(t.candidate)...,
    _cht_work_arrays(t.work)...,
)

_cht_live(closure) = closure isa _CH.FieldAlignedConductingElectrons{Float64}
const _CH_THERMAL_POLICY = :ideal_d1_rk4_centered_face_tensor_v1

struct _CHCGLFields
    magnitude::_CHF
    parallel::_CHF
    stress::NTuple{3,_CHF}
    divergence::NTuple{3,_CHF}
end

struct _CHCGLOpening
    B::NTuple{3,_CHF}
    density::_CHF
    velocity::NTuple{3,_CHF}
end

mutable struct _CHCGL
    accepted::_CHCGLFields
    candidate::_CHCGLFields
    const stage::_CHCGLFields
    previous::_CHCGLOpening
    pending::_CHCGLOpening
    opening_time::Float64
    last_policy::Int
end

_chg_field_arrays(f) = (f.magnitude, f.parallel, f.stress..., f.divergence...)
_chg_opening_arrays(f) = (f.B..., f.density, f.velocity...)
_chg_arrays(::Nothing) = ()
_chg_arrays(g::_CHCGL) = (
    _chg_field_arrays(g.accepted)...,
    _chg_field_arrays(g.candidate)...,
    _chg_field_arrays(g.stage)...,
    _chg_opening_arrays(g.previous)...,
    _chg_opening_arrays(g.pending)...,
)

_chg_active(closure) = closure isa _CH.CGLElectrons{Float64}
const _CH_CGL_POLICY = :ideal_d1_cgl_odd_spectral_tensor_v1
const _CH_CGL_FORCE_POLICY = 2
const _CH_CGL_MINIMUM_B = 1e-12

mutable struct _ResidentCUDAHybrid{G,F,C} <: _CH.CUDAHybridStepper
    g::G
    model::_CHModel
    const shape::Union{_CH.CIC,_CH.TSC}
    dt::Float64
    NB::Int
    const cyclic::Bool
    configuration::C
    const species::Vector{_CHParticle}
    const owners::Tuple{Vararg{_CHParticle}}
    scalars::Vector{Tuple{Float64,Float64}}
    factors::Vector{_CH._BorisSpeciesFactors{Float64}}
    counts::Vector{Int}
    binding::Vector{Tuple{_CHF,_CHF,_CHF,_CHF,_CHF,_CHI,_CHT}}
    fields::_CUDAHybridFields
    candidate::_CUDAHybridFields
    motion::Vector{_CUDAHybridMotion}
    work::_CUDAHybridWork
    const thermal::Union{Nothing,_CHThermal}
    const cgl::Union{Nothing,_CHCGL}
    fourier::F
    status::_CHStatus
    context::CUDA.CuContext
    device::CUDA.CuDevice
    stream::CUDA.CuStream
    legacy_recoil::Bool
    initialized::Bool
    primed::Bool
    time::Float64
    step::Int
    last_dt::Float64
    last_dissipation::Union{Nothing,_CHDissipationRates}
    busy::Threads.Atomic{Bool}
end

_ch_shape_tag(::_CH.CIC) = :CIC
_ch_shape_tag(::_CH.TSC) = :TSC
_ch_schema(::_CH.CIC) = 3
_ch_schema(::_CH.TSC) = 4
_ch_schema(shape, ::_CH.IsothermalElectrons{Float64}) = _ch_schema(shape)
_ch_schema(shape, ::_CH.PolytropicElectrons{Float64}) = _ch_schema(shape) + 2
_ch_schema(shape, ::_CH.FieldAlignedConductingElectrons{Float64}) = _ch_schema(shape) + 8
_ch_schema(shape, ::_CH.CGLElectrons{Float64}) = _ch_schema(shape) + 10
_ch_schema(shape, model::_CHModel) =
    _ch_schema(shape, model.closure) + (_ch_dissipative(model) ? 4 : 0)
_ch_legacy_schema(::_CH.CIC) = 1
_ch_legacy_schema(::_CH.TSC) = 2

_ch_closure_configuration(closure::_CH.IsothermalElectrons{Float64}) = (Te = closure.Te,)
_ch_closure_configuration(closure::_CH.PolytropicElectrons{Float64}) = (
    pressure = (
        policy = _CH_QUADRATIC_PRESSURE_POLICY,
        pe0 = closure.pe0,
        n0 = closure.n0,
        gamma = closure.γ,
    ),
)

_ch_closure_configuration(closure::_CH.FieldAlignedConductingElectrons{Float64}) = (
    thermal = (
        policy = _CH_THERMAL_POLICY,
        gamma = closure.γ,
        parallel = closure.κ_parallel,
        perpendicular = closure.κ_perpendicular,
    ),
)

_ch_closure_configuration(closure::_CH.CGLElectrons{Float64}) = (
    cgl = (
        policy = _CH_CGL_POLICY,
        perpendicular = closure.Cperp,
        parallel = closure.Cpar,
        minimum_B = _CH_CGL_MINIMUM_B,
    ),
)

_cht_spectral(thermal) = thermal !== nothing && thermal.spectral
# A detached destination has the complete policy but no device workspace.
const _CH_SPECTRAL_POLICY = :ideal_d1_rk4_spectral_tensor_v1
function _ch_schema(st::Union{NamedTuple,_ResidentCUDAHybrid})
    thermal = get(st.configuration, :thermal, nothing)
    spectral = thermal !== nothing && thermal.policy === _CH_SPECTRAL_POLICY
    return _ch_schema(st.shape, st.model) + (spectral ? 4 : 0)
end

function _ch_configuration(g, model, h, NB, scalars, shape = _CH.CIC(), spectral = false)
    closure = _ch_closure_configuration(model.closure)
    if spectral
        closure = (thermal = merge(closure.thermal, (policy = _CH_SPECTRAL_POLICY,)),)
    end
    baseline = (;
        n = g.n,
        L = g.L,
        dx = g.dx,
        gain = g.gain,
        closure...,
        nfloor = model.nfloor,
        eta = model.η,
        etaH = model.ηH,
        de2 = model.de2,
        dt = h,
        NB = NB,
        shape = _ch_shape_tag(shape),
        policy = _CH_POLICY,
        scalars = Tuple(scalars),
        spectral = :release018_all_three_centered,
        deposit = :atomic_float64,
        arithmetic = :separate_rne_native_reject,
        boundary = :periodic_constant_Bx,
    )
    _ch_dissipative(model) || return baseline
    several = !iszero(_ch_friction_count(model, length(scalars)))
    dissipation = several ? _CH_FRICTION_POLICY : _CH_DISSIPATION_POLICY
    return merge(baseline, (; dissipation))
end

# The number of species that need arrays for their friction.
_ch_friction_count(model, count) = count > 1 && !_ch_zero(model.η) ? count : 0

function _ch_charge_ratios(scalars)
    largest = maximum(first, scalars)
    return map(((q, _),) -> _ch_positive("ratio of ion charges", q / largest), scalars)
end

_ch_particle_leaves(ps::_CHParticle) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
_ch_binding(ps::_CHParticle) = (ps.x[1], ps.v..., ps.weight, ps.id, ps.tag)

_ch_float(n) = CUDA.CuArray{Float64,1,CUDA.DeviceMemory}(undef, n)
_ch_vector3(n) = ntuple(_ -> _ch_float(n), 3)

function _ch_friction(n, count)
    iszero(count) && return nothing
    return _CUDAHybridFriction(
        _ch_vector3(n),
        _ch_float(n),
        _CHF[_ch_float(n) for _ = 1:count],
        NTuple{3,_CHF}[_ch_vector3(n) for _ = 1:count],
    )
end

# `rubbing` is the number of species with friction between them.
function _ch_fields(n, rubbing = 0, dissipative = false)
    return _CUDAHybridFields(
        _ch_float(n),
        _ch_vector3(n),
        _ch_vector3(n),
        _ch_vector3(n),
        _ch_vector3(n),
        _ch_float(n),
        (_ch_float(n),),
        _ch_float(n),
        _ch_friction(n, rubbing),
        dissipative ? _ch_vector3(n) : nothing,
    )
end

function _ch_motion(n)
    return _CUDAHybridMotion(
        (_ch_float(n),),
        _ch_vector3(n),
        (_ch_float(n),),
        _ch_vector3(n),
        _ch_vector3(n),
        _ch_vector3(n),
        ntuple(_ -> _ch_float(n), 4),
    )
end

function _ch_work(n, laplace::Bool, rubbing)
    return _CUDAHybridWork(
        ntuple(_ -> _ch_float(n), 4),
        _ch_float(n),
        _ch_vector3(n),
        _ch_float(n),
        (_ch_float(n),),
        _ch_float(n),
        _ch_vector3(n),
        _ch_vector3(n),
        _ch_vector3(n),
        ntuple(_ -> _ch_vector3(n), 4),
        laplace ? (_ch_float(n), _ch_float(n)) : nothing,
        _ch_friction(n, rubbing),
    )
end
