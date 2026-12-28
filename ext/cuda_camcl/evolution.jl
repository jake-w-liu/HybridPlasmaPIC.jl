struct _CCMagneticPair
    lead::NTuple{3,_CHF}
    lag::NTuple{3,_CHF}
    output::NTuple{3,_CHF}
end

struct _CCOpening
    lead::NTuple{3,_CHF}
    lag::NTuple{3,_CHF}
    density::_CHF
    velocity::NTuple{3,_CHF}
end

struct _CCBank
    pair::_CCMagneticPair
    opening::_CCOpening
end

const _CCReceipt = @NamedTuple{
    opening_time::Float64,
    bootstrap::Symbol,
    sub_dt::Float64,
    subcycles::Int,
    drift::Float64,
    amplitude::Float64,
    live::Bool,
}

mutable struct _ResidentCUDACAMCL{S<:_ResidentCUDAHybrid} <: _CH.CUDACAMCLStepper
    const core::S
    const busy::Threads.Atomic{Bool}
    const drift_work::_CHF
    const amplitude_work::_CHF
    accepted::_CCBank
    candidate::_CCBank
    receipt::Union{Nothing,_CCReceipt}
end

# Keep the ordinary borrowed device field and particle interface available.
function Base.getproperty(st::_ResidentCUDACAMCL, name::Symbol)
    if name === :fields || name === :species
        return getproperty(getfield(st, :core), name)
    end
    return getfield(st, name)
end
Base.propertynames(st::_ResidentCUDACAMCL, private::Bool = false) =
    private ? (fieldnames(typeof(st))..., :fields, :species) : (:fields, :species)

_cc_pair(n) = _CCMagneticPair(_ch_vector3(n), _ch_vector3(n), _ch_vector3(n))
_cc_opening(n) = _CCOpening(_ch_vector3(n), _ch_vector3(n), _ch_float(n), _ch_vector3(n))
_cc_bank(n) = _CCBank(_cc_pair(n), _cc_opening(n))
_cc_arrays(f::_CCMagneticPair) = (f.lead..., f.lag..., f.output...)
_cc_arrays(o::_CCOpening) = (o.lead..., o.lag..., o.density, o.velocity...)
_cc_arrays(b::_CCBank) = (_cc_arrays(b.pair)..., _cc_arrays(b.opening)...)

function _cc_storage(st)
    c = st.core
    owned =
        (_cc_arrays(st.accepted)..., _cc_arrays(st.candidate)..., st.drift_work, st.amplitude_work)
    foreach(a -> _ch_leaf(a, c.g.n[1], c.context, c.device), owned)
    _ch_independent(Any[_ch_owned(c)..., owned...])
    return nothing
end

function _cc_guard(f, st)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("resident CUDA CAM-CL already has an active operation"))
    try
        return f()
    finally
        Threads.atomic_xchg!(st.busy, false)
    end
end

function _cc_count(NB::Integer)
    2 <= NB <= typemax(Int) ||
        throw(ArgumentError("resident CUDA CAM-CL requires at least two subcycles"))
    return Int(NB)
end

function _cc_interval(h, nb)
    _ch_positive("CAM-CL drift half interval", h / 2)
    sub = _ch_positive("CAM-CL subcycle duration", h / nb)
    _ch_positive("CAM-CL subcycle half interval", sub / 2)
    return sub
end

# The cyclic mover needs a half kick. It never uses the RK4 sixth.
function _cc_default_step(dt, NB)
    nb, h = _cc_count(NB), _ch_duration(dt)
    _cc_interval(h, nb)
    return h, nb
end

"""
    cuda_camcl_stepper(n, L, model, species; dt, NB=2, shape=CIC(), B=nothing)

Create the single-device periodic CUDA CAM-CL hybrid in D1–3 with
Float32 or Float64 ideal isothermal or polytropic electrons. D1 Float64
uses the original CIC and TSC implementation by default. Select
`cartesian=true` for NGP and PCS on that grid. A Cartesian arithmetic
policy also selects this implementation. Call `init_camcl!` before
advancing. Each ensuing `step_camcl!` may choose a positive interval and
subcycle count, and the cyclic pair persists while its substep size permits.
"""
function _CH.cuda_camcl_stepper(
    n::Tuple,
    L::Tuple,
    model::_CH.HybridModel,
    species;
    dt::Real,
    NB::Integer = 2,
    shape = _CH.CIC(),
    B = nothing,
    cartesian::Bool = false,
    particle_coordinates = nothing,
    polytropic_power = nothing,
)
    if cartesian ||
       particle_coordinates !== nothing ||
       polytropic_power !== nothing ||
       length(n) != 1 ||
       !(L isa Tuple{Float64}) ||
       !(model.closure isa Union{_CH.IsothermalElectrons{Float64},_CH.PolytropicElectrons{Float64}})
        return _ccx_stepper(
            n,
            L,
            model,
            species;
            dt,
            NB,
            shape,
            B,
            particle_coordinates,
            polytropic_power,
        )
    end
    model.closure isa Union{_CH.IsothermalElectrons{Float64},_CH.PolytropicElectrons{Float64}} &&
        iszero(model.η) &&
        iszero(model.ηH) &&
        iszero(model.de2) || throw(
        ArgumentError(
            "resident CUDA CAM-CL requires ideal Float64 isothermal or quadratic polytropic electrons",
        ),
    )
    length(n) == length(L) == 1 && only(L) isa Float64 && shape isa Union{_CH.CIC,_CH.TSC} ||
        throw(ArgumentError("resident CUDA CAM-CL requires Float64 D1 and CIC or TSC"))
    rows = species isa _CH.ParticleSet ? [species] : species
    core = _ch_stepper(n, L, model, rows, true; dt, NB, shape, B)
    return _ch_scope(core) do
        count = core.g.n[1]
        st = _ResidentCUDACAMCL(
            core,
            Threads.Atomic{Bool}(false),
            _ch_float(count),
            _ch_float(count),
            _cc_bank(count),
            _cc_bank(count),
            nothing,
        )
        _cc_storage(st)
        st
    end
end

function _cc_seed_pair!(pair, B)
    foreach(copyto!, pair.lead, B)
    foreach(copyto!, pair.lag, B)
    foreach(copyto!, pair.output, B)
    return nothing
end

function _CH.init_camcl!(st::_ResidentCUDACAMCL, species::AbstractVector = st.species)
    return _cc_guard(st) do
        c = st.core
        _ch_scope(c) do
            _ch_storage(c, species; counts = false, binding = false)
            _cc_storage(st)
            _cc_seed_pair!(st.candidate.pair, c.fields.B)
            CUDA.synchronize(c.stream)
        end
        _CH.init!(c, species)
        st.accepted, st.candidate = st.candidate, st.accepted
        st.receipt = nothing
        st
    end
end
_CH.init_camcl!(st::_ResidentCUDACAMCL, ps::_CHParticle) = _CH.init_camcl!(st, _CHParticle[ps])
_CH.init!(st::_ResidentCUDACAMCL, species::AbstractVector = st.species) =
    _CH.init_camcl!(st, species)
_CH.init!(st::_ResidentCUDACAMCL, ps::_CHParticle) = _CH.init_camcl!(st, ps)

function _cc_match_magnetic!(status, changed, public_B, reference, count)
    i = _ch_index()
    if i <= count
        @inbounds changed[i] =
            (
                public_B[1][i] != reference[1][i] ||
                public_B[2][i] != reference[2][i] ||
                public_B[3][i] != reference[3][i]
            ) ? 1.0 : 0.0
    end
    return nothing
end

function _cc_bootstrap_reason(st, sub)
    previous = st.receipt
    previous === nothing && return :initial
    previous.live || return :copy_drift
    previous.sub_dt == sub || return :substep_change
    c = st.core
    _ch_launch!(
        c,
        "CAM-CL public magnetic comparison",
        _cc_match_magnetic!,
        length(st.drift_work),
        st.drift_work,
        c.fields.B,
        st.accepted.pair.output,
    )
    return iszero(maximum(st.drift_work)) ? :persistent : :magnetic_edit
end

@inline function _cc_average(a, b)
    sum = CUDA.add_rn(a, b)
    half = oftype(a, 0.5)
    return isfinite(sum) ? CUDA.mul_rn(half, sum) :
           CUDA.add_rn(CUDA.mul_rn(half, a), CUDA.mul_rn(half, b))
end

function _cc_output!(status, output, drift, amplitude, lead, lag, count)
    i = _ch_index()
    if i <= count
        d = m = zero(eltype(drift))
        axial = ndims(drift) == 1
        @inbounds begin
            !axial || isequal(lead[1][i], lag[1][i]) || _ch_flag!(status, 12, i, 1)
            for j = 1:3
                a, b = lead[j][i], lag[j][i]
                diff = CUDA.sub_rn(a, b)
                average = axial && j == 1 ? a : _cc_average(a, b)
                # Opposite signs can leave one subnormal unit in the sum.
                # Halving it rounds to zero despite incomplete cancellation.
                _cht_add_ok(a, -b, diff) && _cht_add_ok(a, b, average) ||
                    _ch_flag!(status, 12, i, j)
                output[j][i] = average
                d = max(d, abs(diff))
                m = max(m, abs(a))
            end
            drift[i], amplitude[i] = d, m
        end
    end
    return nothing
end

function _cc_stability(c, opening, sub)
    speed = maximum(abs, opening.velocity[1])
    axial = maximum(abs, opening.lead[1])
    inv = maximum(c.work.ninv)
    _ch_supported(speed) && _ch_supported(axial) && _ch_supported(inv) && inv > 0 ||
        throw(ArgumentError("resident CUDA CAM-CL frozen rate scales are invalid"))
    Q = _CH._exact_rational
    k = Q(c.g.gain)
    Q(sub) * (k * Q(speed) + k^2 * Q(axial) * Q(inv)) < 2 ||
        throw(ArgumentError("resident CUDA CAM-CL subcycle exceeds the strict frozen-mode bound"))
    return nothing
end

function _cc_evolve!(st, pair, opening, sub, nb)
    c, w = st.core, st.core.work
    foreach(copyto!, pair.lead, opening.lead)
    foreach(copyto!, pair.lag, opening.lag)
    copyto!(w.frozen_n, opening.density)
    foreach(copyto!, w.frozen_ui, opening.velocity)
    _ch_pressure_prepare!(c, w.pe, w.gradp, w.ninv, w.frozen_n)
    _cc_stability(c, opening, sub)
    return _cc_kicks!(st, pair, sub, nb)
end

function _cc_kicks!(st, pair, sub, nb, rhs! = _ch_rhs!)
    c, w = st.core, st.core.work
    half, whole = _CH._RK4Affine(sub, 2), _CH._RK4Affine(sub, 1)
    rhs = w.rates[1]
    nx = length(st.drift_work)
    rhs!(c, rhs, pair.lead)
    _ch_launch!(c, "CAM-CL opening half-kick", _ch_affine!, nx, pair.lag, pair.lag, (rhs,), half)
    for j = 1:nb
        rhs!(c, rhs, pair.lag)
        _ch_launch!(c, "CAM-CL lead kick", _ch_affine!, nx, pair.lead, pair.lead, (rhs,), whole)
        rhs!(c, rhs, pair.lead)
        op = j == nb ? half : whole
        _ch_launch!(c, "CAM-CL lag kick", _ch_affine!, nx, pair.lag, pair.lag, (rhs,), op)
    end
    _ch_launch!(
        c,
        "CAM-CL pair average and drift",
        _cc_output!,
        nx,
        pair.output,
        st.drift_work,
        st.amplitude_work,
        pair.lead,
        pair.lag,
    )
    return maximum(st.drift_work), maximum(st.amplitude_work)
end

function _cc_push_particles!(c, species, h)
    kick = _ch_kick_interval(c.primed, c.last_dt, h)
    for (s, ps) in enumerate(species)
        w, factors = c.motion[s], c.factors[s]
        foreach(copyto!, w.v, ps.v)
        _ch_gather_fields!(c, w, ps.x[1], c.fields.E, c.fields.B)
        c.primed || _ch_euler_stage!(c, w, w.v, w.v, factors, Val(:prime), h)
        hk = factors.qm * kick / 2
        scales = _ch_scales(c, w, w.v, hk, Val(:boris))
        admitted, vbound = _ch_boris_admission(c, w, w.v, hk, factors, kick, scales)
        xmax = isempty(ps.x[1]) ? 0.0 : maximum(abs, ps.x[1])
        admitted && _CH._coordinate_batch_certified(xmax, h, vbound) ||
            throw(ArgumentError("resident CUDA CAM-CL Boris/drift requires unsupported arithmetic"))
        _ch_launch!(
            c,
            "CAM-CL Boris drift",
            _ch_boris_drift!,
            length(ps.weight),
            w.x[1],
            w.v,
            w.xmid[1],
            ps.x[1],
            w.v,
            w.Ep,
            w.Bp,
            factors.qm,
            kick,
            h,
            c.g.L[1],
        )
    end
    return nothing
end

function _cc_endpoint!(c, species, h)
    f = c.candidate
    positions = [w.x for w in c.motion]
    _ch_moments!(c, f.n, f.ui, f.friction, positions, [w.v for w in c.motion], species)
    _ch_prepare_fields!(c, f)
    for (s, w) in enumerate(c.motion)
        _ch_gather_fields!(c, w, w.x[1], f.E, f.B)
        _ch_euler_stage!(c, w, w.vpred, w.v, c.factors[s], Val(:predict), h)
    end
    _ch_moments!(c, f.n, f.ui, f.friction, positions, [w.vpred for w in c.motion], species)
    _ch_prepare_fields!(c, f)
    _ch_fields_values(c, f)
    for (ps, w) in zip(species, c.motion)
        _ch_launch!(
            c,
            "CAM-CL candidate particles",
            _ch_particle_values!,
            length(ps.weight),
            w.x[1],
            w.v,
            ps.weight,
            c.g.L[1],
        )
    end
    return nothing
end

function _cc_prepare_step!(st, species, h, sub, nb)
    c, p = st.core, st.candidate
    time, count = _CH._validated_step_clock(c.time, c.step, h)
    reason = _cc_bootstrap_reason(st, sub)
    previous = st.accepted.pair
    foreach(copyto!, p.opening.lead, reason === :persistent ? previous.lead : c.fields.B)
    foreach(copyto!, p.opening.lag, reason === :persistent ? previous.lag : c.fields.B)
    _cc_push_particles!(c, species, h)
    _ch_moments!(
        c,
        p.opening.density,
        p.opening.velocity,
        nothing,
        [w.xmid for w in c.motion],
        [w.v for w in c.motion],
        species,
    )
    drift, amplitude = _cc_evolve!(st, p.pair, p.opening, sub, nb)
    foreach(copyto!, c.candidate.B, p.pair.output)
    _cc_endpoint!(c, species, h)
    _ch_phase(true, true, time, count, h)
    binding = [(w.x[1], w.v..., ps.weight, ps.id, ps.tag) for (ps, w) in zip(species, c.motion)]
    replacement = _ch_replacements(species, c.motion)
    recycled = _ch_recycled_motion(species, c.motion)
    receipt = (
        opening_time = c.time,
        bootstrap = reason,
        sub_dt = sub,
        subcycles = nb,
        drift = drift,
        amplitude = amplitude,
        live = drift <= 0.1 * amplitude,
    )
    CUDA.synchronize(c.stream)
    return (;
        receipt,
        core = (
            replacement,
            c.candidate,
            copy(c.counts),
            binding,
            recycled,
            time,
            count,
            h,
            true,
            nothing,
        ),
    )
end

function _CH.step_camcl!(
    st::_ResidentCUDACAMCL,
    species::AbstractVector,
    dt::Real;
    NB::Integer = st.core.NB,
)
    return _cc_guard(st) do
        c = st.core
        h, nb = _ch_duration(dt), _cc_count(NB)
        sub = iszero(h) ? 0.0 : _cc_interval(h, nb)
        _ch_acquire(c)
        try
            prepared = _ch_scope(c) do
                _cc_storage(st)
                _ch_boundary(c, species; cyclic = true)
                iszero(h) ? nothing : _cc_prepare_step!(st, species, h, sub, nb)
            end
            prepared === nothing && return st
            _ch_commit!(c, prepared.core...)
            st.accepted, st.candidate = st.candidate, st.accepted
            st.receipt = prepared.receipt
            st
        finally
            _ch_release(c)
        end
    end
end

_CH.step_camcl!(st::_ResidentCUDACAMCL, ps::_CHParticle, dt::Real; kwargs...) =
    _CH.step_camcl!(st, _CHParticle[ps], dt; kwargs...)
_CH.step_camcl!(st::_ResidentCUDACAMCL, dt::Real = st.core.dt; kwargs...) =
    _CH.step_camcl!(st, st.species, dt; kwargs...)
_CH.step!(
    st::_ResidentCUDACAMCL,
    species::AbstractVector = st.species;
    dt::Real = st.core.dt,
    kwargs...,
) = _CH.step_camcl!(st, species, dt; kwargs...)
_CH.step!(st::_ResidentCUDACAMCL, dt::Real; kwargs...) = _CH.step_camcl!(st, dt; kwargs...)
