# Keep the cyclic copies outside the ordinary Cartesian RK4 state.
# The same two banks alternate on successful advances and restores.
const _CCXReceipt{T} = @NamedTuple{
    opening_time::T,
    bootstrap::Symbol,
    sub_dt::T,
    subcycles::Int,
    drift::T,
    amplitude::T,
    live::Bool,
}

mutable struct _CartesianCAMCL{T,S,A,K,P} <: _CH.CUDACAMCLStepper
    const core::S
    const busy::Threads.Atomic{Bool}
    const drift_work::A
    const amplitude_work::A
    const wave_limits::K
    accepted::P
    candidate::P
    receipt::Union{Nothing,_CCXReceipt{T}}
end

function Base.getproperty(st::_CartesianCAMCL, name::Symbol)
    if name === :fields || name === :species
        return getproperty(getfield(st, :core), name)
    end
    return getfield(st, name)
end
Base.propertynames(st::_CartesianCAMCL, private::Bool = false) =
    private ? (fieldnames(typeof(st))..., :fields, :species) : (:fields, :species)

function _ccx_bank(T, n)
    vector() = _cx_vectors(T, n)
    pair = (lead = vector(), lag = vector(), output = vector())
    opening = (lead = vector(), lag = vector(), density = _cx_array(T, n), velocity = vector())
    return (; pair, opening)
end
_ccx_pair(p) = (p.lead..., p.lag..., p.output...)
_ccx_opening(o) = (o.lead..., o.lag..., o.density, o.velocity...)
_ccx_bank_arrays(p) = (_ccx_pair(p.pair)..., _ccx_opening(p.opening)...)
_ccx_extra(st) = (
    _ccx_bank_arrays(st.accepted)...,
    _ccx_bank_arrays(st.candidate)...,
    st.drift_work,
    st.amplitude_work,
)

function _ccx_stepper(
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
    model.closure isa
    Union{_CH.IsothermalElectrons{<:_CXReal},_CH.PolytropicElectrons{<:_CXReal}} &&
        iszero(model.η) &&
        iszero(model.ηH) &&
        iszero(model.de2) ||
        throw(ArgumentError("Cartesian CAM-CL requires ideal isothermal or polytropic electrons"))
    rows = species isa _CH.ParticleSet ? [species] : species
    rows isa AbstractVector || throw(ArgumentError("CAM-CL requires a vector of ion populations"))
    nb = _cc_count(NB)
    c = _cx_stepper(
        n,
        L,
        model,
        rows,
        true;
        dt,
        NB = nb,
        shape,
        B,
        particle_coordinates,
        polytropic_power,
    )
    T = typeof(c.dt)
    limits = map(k -> maximum(abs, k), _CH.SpectralOperators._fourier_metadata(c.g.n, c.g.L).kvec)
    return _ch_scope(c) do
        bank = _ccx_bank(T, c.g.n)
        drift = _cx_array(T, c.g.n)
        st = _CartesianCAMCL{T,typeof(c),typeof(drift),typeof(limits),typeof(bank)}(
            c,
            Threads.Atomic{Bool}(false),
            drift,
            similar(drift),
            limits,
            bank,
            _ccx_bank(T, c.g.n),
            nothing,
        )
        _cx_storage(c, c.species; extra = _ccx_extra(st))
        st
    end
end

function _CH.init_camcl!(st::_CartesianCAMCL, species::AbstractVector = st.species)
    return _cc_guard(st) do
        c = st.core
        _ch_scope(c) do
            _cx_storage(c, species; rebind = true, extra = _ccx_extra(st))
            _cc_seed_pair!(st.candidate.pair, c.fields.B)
            CUDA.synchronize(c.stream)
        end
        _CH.init!(c, species)
        st.accepted, st.candidate = st.candidate, st.accepted
        st.receipt = nothing
        st
    end
end
_CH.init_camcl!(st::_CartesianCAMCL, ps::_CH.ParticleSet) = _CH.init_camcl!(st, [ps])
_CH.init!(st::_CartesianCAMCL, species::AbstractVector = st.species) = _CH.init_camcl!(st, species)
_CH.init!(st::_CartesianCAMCL, ps::_CH.ParticleSet) = _CH.init_camcl!(st, ps)

# In the frozen symbol the frequencies are k⋅u ± |k| (k⋅B)/n.
# Bound each dot product over the rectangular resolved band, including
# both copies. Square only after the remaining advective margin is positive.
function _ccx_stability(st, opening, sub)
    Q = _CH._exact_rational
    k = map(Q, st.wave_limits)
    speed = sum(i -> k[i] * Q(maximum(abs, opening.velocity[i])), eachindex(k))
    axial = sum(eachindex(k)) do i
        peak = mapreduce(_cx_absmax, max, opening.lead[i], opening.lag[i]; init = zero(sub))
        k[i] * Q(peak)
    end
    inv = maximum(st.core.work.ninv)
    left = 2 - Q(sub) * speed
    left > 0 && (Q(sub) * axial * Q(inv))^2 * sum(abs2, k) < left^2 ||
        throw(ArgumentError("Cartesian CAM-CL subcycle exceeds the strict frozen-mode bound"))
    return nothing
end

function _ccx_evolve!(st, bank, sub, nb)
    c, pair, opening = st.core, bank.pair, bank.opening
    foreach(copyto!, pair.lead, opening.lead)
    foreach(copyto!, pair.lag, opening.lag)
    # The opening bank already owns the frozen moments. Keep them
    # read-only throughout all kicks, including checkpoint replay.
    _cx_pressure!(c, c.work, opening.density)
    _ccx_stability(st, opening, sub)
    rhs!(core, out, B) = _cx_frozen_rhs!(core, out, B, opening.velocity)
    return _cc_kicks!(st, pair, sub, nb, rhs!)
end

function _ccx_prepare!(st, h, nb)
    c, bank = st.core, st.candidate
    time, count = _CH._validated_step_clock(c.time, c.step, h)
    sub = h / nb
    reason = _cc_bootstrap_reason(st, sub)
    opening = bank.opening
    previous = st.accepted.pair
    foreach(copyto!, opening.lead, reason === :persistent ? previous.lead : c.fields.B)
    foreach(copyto!, opening.lag, reason === :persistent ? previous.lag : c.fields.B)
    kick = c.primed ? _cx_normal(c.last_dt / 2 + h / 2, "kick") : h
    rows = c.species
    for (ps, m) in zip(rows, c.motion)
        _cx_push!(c, ps, m, h, kick, c.fields.E)
    end
    positions = map(m -> _cx_chart(c, m.x, m, :proposed), c.motion)
    velocities = map(m -> m.v, c.motion)
    midpoints = map(m -> _cx_chart(c, m.xmid, m, :middle), c.motion)
    _cx_moments!(c, opening.density, opening.velocity, nothing, rows, midpoints, velocities)
    drift, amplitude = _ccx_evolve!(st, bank, sub, nb)
    foreach(copyto!, c.candidate.B, bank.pair.output)
    receipt = (
        opening_time = c.time,
        bootstrap = reason,
        sub_dt = sub,
        subcycles = nb,
        drift = drift,
        amplitude = amplitude,
        live = drift <= 0.1 * amplitude,
    )
    core = _cx_finish!(c, rows, positions, velocities, time, count, h, nothing)
    return (; core, receipt)
end

function _CH.step_camcl!(
    st::_CartesianCAMCL{T},
    species::AbstractVector,
    dt::Real;
    NB::Integer = st.core.NB,
) where {T}
    return _cc_guard(st) do
        c = st.core
        nb = _cc_count(NB)
        h = _cx_interval(T, dt, nb; allow_zero = true, cyclic = true)
        _ch_acquire(c)
        try
            prepared = _ch_scope(c) do
                _cx_boundary(c, species; cyclic = true, extra = _ccx_extra(st))
                iszero(h) ? nothing : _ccx_prepare!(st, h, nb)
            end
            prepared === nothing && return st
            _cx_commit!(c, prepared.core...)
            st.accepted, st.candidate = st.candidate, st.accepted
            st.receipt = prepared.receipt
            st
        finally
            _ch_release(c)
        end
    end
end
_CH.step_camcl!(st::_CartesianCAMCL, ps::_CH.ParticleSet, dt::Real; kwargs...) =
    _CH.step_camcl!(st, [ps], dt; kwargs...)
_CH.step_camcl!(st::_CartesianCAMCL, dt::Real = st.core.dt; kwargs...) =
    _CH.step_camcl!(st, st.species, dt; kwargs...)
_CH.step!(
    st::_CartesianCAMCL,
    species::AbstractVector = st.species;
    dt::Real = st.core.dt,
    kwargs...,
) = _CH.step_camcl!(st, species, dt; kwargs...)
_CH.step!(st::_CartesianCAMCL, dt::Real; kwargs...) = _CH.step_camcl!(st, dt; kwargs...)
