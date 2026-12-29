const _CC_CHECKPOINT_KEYS = (:integrator, :schema, :policy, :core, :pair, :opening, :receipt)
const _CC_POLICY = :d1_persistent_kick_drift_kick_v1
_cc_schema(::_CH.CIC) = 1
_cc_schema(::_CH.TSC) = 2

_cc_host_pair(p) =
    (lead = map(Array, p.lead), lag = map(Array, p.lag), output = map(Array, p.output))
_cc_host_opening(o) = (
    lead = map(Array, o.lead),
    lag = map(Array, o.lag),
    density = Array(o.density),
    velocity = map(Array, o.velocity),
)

function _cc_snapshot(st, species; checkpoint = false)
    return _cc_guard(st) do
        c = st.core
        _ch_acquire(c)
        try
            return _ch_scope(c) do
                _cc_storage(st)
                core = _ch_snapshot_locked(c, species; cyclic = true)
                if checkpoint || !c.primed
                    _ch_replay_charges!(c, species, c.fields)
                    c.primed || _ch_replay_initial_velocity!(c, species, c.fields, only(c.g.dx))
                end
                saved = (
                    integrator = :cuda_camcl_d1,
                    schema = _cc_schema(c.shape),
                    policy = _CC_POLICY,
                    core = core,
                    pair = _cc_host_pair(st.accepted.pair),
                    opening = st.receipt === nothing ? nothing :
                              _cc_host_opening(st.accepted.opening),
                    receipt = st.receipt,
                )
                _cc_admit(saved, st)
                if checkpoint
                    # The public B can hold a pending magnetic edit. The
                    # carried force belongs to the published pair average.
                    c.primed && _cc_replay(st, saved, st.candidate)
                    _ch_replay_force!(c, c.fields, st.accepted.pair.output)
                end
                saved
            end
        finally
            _ch_release(c)
        end
    end
end

"""Copy the carried state, persistent CL pair, and latest frozen CAM midpoint to detached host arrays."""
_CH.cuda_camcl_host_snapshot(st::_ResidentCUDACAMCL, species::AbstractVector = st.species) =
    _cc_snapshot(st, species)

function _cc_host_vector3(v, nx)
    v isa NTuple{3,Vector{Float64}} ||
        throw(ArgumentError("resident CUDA CAM-CL checkpoint requires three host components"))
    foreach(a -> _ch_host_vector(a, Float64, nx), v)
    _ch_host_supported(v)
    return nothing
end

function _cc_same_axial(a, b, c)
    all(==(a[1]), a) && isequal(a, b) && isequal(a, c) ||
        throw(ArgumentError("resident CUDA CAM-CL checkpoint axial copy fields differ"))
    return nothing
end

# NB ≥ 2 on every accepted step. With NB = 2 the half subdivision
# of prevfloat(4floatmin(T)) is a tie rounding up to floatmin(T).
# Replay that smallest admissible duration with the actual clock rounding.
function _cc_opening_clock(t::T, step, receipt) where {T}
    step == 1 && return isequal(t, zero(T))
    minimum_dt = prevfloat(4 * floatmin(T))
    earliest(k) = _CH._fixed_step_replayed_time(minimum_dt, k, zero(T); lower_bound = true)
    t >= earliest(step - 1) || return false
    receipt.bootstrap === :persistent || return true

    # A carried pair needs the same substep in the preceding interval.
    # For later openings its duration is unknown but cannot be below 2sub.
    sub = receipt.sub_dt
    step > 2 && return t >= earliest(step - 2) + 2sub
    # At step two the previous duration is known. Search the monotone
    # rounded quotient, allowing a different previous subcycle count.
    lo, hi = 2, typemax(Int)
    while lo < hi
        mid = lo + (hi - lo) ÷ 2
        if t / mid > sub
            lo = mid + 1
        else
            hi = mid
        end
    end
    return t / lo == sub
end

function _cc_admit_phase(s, st, arrays)
    c, core, pair = st.core, s.core, s.pair
    receipt = s.receipt
    if core.step == 0
        isequal(core.time, zero(core.time)) &&
            receipt === nothing &&
            s.opening === nothing &&
            isequal(pair.lead, pair.lag) &&
            isequal(pair.lead, pair.output) || throw(
            ArgumentError(
                "resident CUDA CAM-CL initial copies do not have the synchronized seed phase",
            ),
        )
        return nothing
    end
    receipt isa _CCReceipt ||
        throw(ArgumentError("resident CUDA CAM-CL checkpoint receipt is malformed"))
    nb = _cc_count(receipt.subcycles)
    opening_time = receipt.opening_time
    isfinite(opening_time) &&
        0 <= opening_time < core.time &&
        _cc_opening_clock(opening_time, core.step, receipt) ||
        throw(ArgumentError("resident CUDA CAM-CL opening clock is invalid"))
    time, count = _CH._validated_step_clock(opening_time, core.step - 1, core.last_dt)
    isequal(time, core.time) &&
        count == core.step &&
        isequal(receipt.sub_dt, _cc_interval(core.last_dt, nb)) ||
        throw(ArgumentError("resident CUDA CAM-CL subcycle clock does not replay"))
    receipt.bootstrap in (:initial, :persistent, :copy_drift, :substep_change, :magnetic_edit) &&
        (receipt.bootstrap === :initial) == (core.step == 1) ||
        throw(ArgumentError("resident CUDA CAM-CL checkpoint bootstrap phase is invalid"))
    _ch_supported(receipt.drift) &&
        receipt.drift >= 0 &&
        _ch_supported(receipt.amplitude) &&
        receipt.amplitude >= 0 &&
        receipt.live == (receipt.drift <= 0.1 * receipt.amplitude) ||
        throw(ArgumentError("resident CUDA CAM-CL checkpoint drift/re-sync receipt is invalid"))
    nx, opening = c.g.n[1], s.opening
    _ch_keys(opening, (:lead, :lag, :density, :velocity))
    foreach(v -> _cc_host_vector3(v, nx), (opening.lead, opening.lag, opening.velocity))
    _ch_host_vector(opening.density, Float64, nx)
    _ch_host_supported((opening.density,))
    all(>=(c.model.nfloor), opening.density) ||
        throw(ArgumentError("resident CUDA CAM-CL checkpoint frozen density is below its floor"))
    _cc_same_axial(opening.lead[1], opening.lag[1], pair.output[1])
    receipt.bootstrap === :persistent ||
        isequal(opening.lead, opening.lag) ||
        throw(ArgumentError("resident CUDA CAM-CL re-bootstrap requires identical opening copies"))
    append!(arrays, (opening.lead..., opening.lag..., opening.density, opening.velocity...))
    return nothing
end

function _cc_admit(s, st)
    c = st.core
    _ch_keys(s, _CC_CHECKPOINT_KEYS)
    s.integrator === :cuda_camcl_d1 &&
        s.schema === _cc_schema(c.shape) &&
        s.policy === _CC_POLICY ||
        throw(ArgumentError("unsupported resident CUDA CAM-CL checkpoint family or policy"))
    _ch_host_state(s.core, c; cyclic = true)
    _ch_keys(s.pair, (:lead, :lag, :output))
    pair = s.pair
    foreach(v -> _cc_host_vector3(v, c.g.n[1]), (pair.lead, pair.lag, pair.output))
    _cc_same_axial(pair.lead[1], pair.lag[1], pair.output[1])
    arrays = AbstractArray[pair.lead..., pair.lag..., pair.output...]
    _cc_admit_phase(s, st, arrays)
    common = s.core
    existing = AbstractArray[
        common.fields.n,
        common.fields.ui...,
        common.fields.B...,
        common.fields.E...,
        common.fields.J...,
        common.fields.pe,
        common.fields.gradp...,
        common.fields.ninv,
        common.metadata.midx...,
        common.metadata.kfull...,
        common.metadata.ik...,
        common.metadata.kvec...,
        c.g.metadata.midx...,
        c.g.metadata.kfull...,
        c.g.metadata.ik...,
        c.g.metadata.kvec...,
        (a for p in common.species for a in (p.x..., p.v..., p.weight, p.id, p.tag))...,
    ]
    for i in eachindex(arrays)
        a = arrays[i]
        any(b -> _CH._particle_arrays_mightalias(a, b), existing) &&
            throw(ArgumentError("resident CUDA CAM-CL checkpoint roles must be independent"))
        push!(existing, a)
    end
    return nothing
end

function _cc_replay(st, s, bank = _cc_bank(st.core.g.n[1]))
    c = st.core
    nx = c.g.n[1]
    if s.receipt === nothing
        _cc_seed_pair!(bank.pair, s.pair.output)
    else
        opening = s.opening
        foreach(copyto!, bank.opening.lead, opening.lead)
        foreach(copyto!, bank.opening.lag, opening.lag)
        copyto!(bank.opening.density, opening.density)
        foreach(copyto!, bank.opening.velocity, opening.velocity)
        if s.receipt.bootstrap === :persistent
            # A continuation is only legal from a pair still under the drift gate.
            _ch_launch!(
                c,
                "CAM-CL opening persistent pair",
                _cc_output!,
                nx,
                bank.pair.output,
                st.drift_work,
                st.amplitude_work,
                bank.opening.lead,
                bank.opening.lag,
            )
            maximum(st.drift_work) <= 0.1 * maximum(st.amplitude_work) ||
                throw(ArgumentError("resident CUDA CAM-CL opening persistent pair needs re-sync"))
        end
        drift, amplitude =
            _cc_evolve!(st, bank.pair, bank.opening, s.receipt.sub_dt, s.receipt.subcycles)
        isequal(drift, s.receipt.drift) && isequal(amplitude, s.receipt.amplitude) ||
            throw(ArgumentError("resident CUDA CAM-CL drift receipt does not replay"))
    end
    CUDA.synchronize(c.stream)
    isequal(_cc_host_pair(bank.pair), s.pair) ||
        throw(ArgumentError("resident CUDA CAM-CL latest magnetic pair does not replay"))
    return bank
end

function _cc_restore!(st, species, incoming)
    return _cc_guard(st) do
        c = st.core
        _ch_acquire(c)
        try
            _cc_admit(incoming, st)
            s = deepcopy(incoming)
            _cc_admit(s, st)
            bank = _ch_fourier_scope(c, _ch_saved_fourier(s.core)) do
                _ch_storage(c, species; counts = false, binding = false)
                _cc_storage(st)
                _ch_device_metadata(c)
                _cc_replay(st, s)
            end
            _ch_restore_core!(c, species, s.core, bank.pair.output)
            st.accepted, st.candidate = bank, st.accepted
            st.receipt = s.receipt
            st
        finally
            _ch_release(c)
        end
    end
end

_CH._validate_checkpoint_state(s, st::_ResidentCUDACAMCL) = _cc_admit(s, st)
_CH._checkpoint_state(st::_ResidentCUDACAMCL, species::AbstractVector = st.species) =
    _cc_snapshot(st, species; checkpoint = true)
_CH._restore_checkpoint_state!(st::_ResidentCUDACAMCL, species::AbstractVector, s) =
    _cc_restore!(st, species, s)
_CH._restore_checkpoint_state!(st::_ResidentCUDACAMCL, s) = _cc_restore!(st, st.species, s)

function _CH.save_checkpoint(
    path::AbstractString,
    st::Union{_ResidentCUDACAMCL,_CartesianCAMCL},
    species::AbstractVector = st.species,
)
    _CH._atomic_serialize(path, _cc_snapshot(st, species; checkpoint = true))
    return path
end

function _CH.load_checkpoint!(
    st::Union{_ResidentCUDACAMCL,_CartesianCAMCL},
    species::AbstractVector,
    path::AbstractString,
)
    return _cc_restore!(st, species, Serialization.deserialize(path))
end
_CH.load_checkpoint!(st::Union{_ResidentCUDACAMCL,_CartesianCAMCL}, path::AbstractString) =
    _CH.load_checkpoint!(st, st.species, path)

function _CH.archive_run(
    path::AbstractString,
    st::Union{_ResidentCUDACAMCL,_CartesianCAMCL},
    species::AbstractVector = st.species;
    rng_seed::Integer = 0,
    normalization::AbstractString = "Omega_ci",
    boundary_desc::AbstractString = "Periodic D$(length(st.core.g.n)) resident CUDA ideal CAM-CL",
    kwargs...,
)
    s = _cc_snapshot(st, species; checkpoint = true)
    meta = _CH._capture_metadata(typeof(st); rng_seed, normalization, boundary_desc, kwargs...)
    return _CH.save_run(path, s, meta)
end

function _CH.load_archive!(
    st::Union{_ResidentCUDACAMCL,_CartesianCAMCL},
    species::AbstractVector,
    path::AbstractString,
)
    return _cc_restore!(st, species, _CH.load_run(path).state)
end
_CH.load_archive!(st::Union{_ResidentCUDACAMCL,_CartesianCAMCL}, path::AbstractString) =
    _CH.load_archive!(st, st.species, path)

function _cc_midpoint_diagnostics(opening, dx)
    opening === nothing && return nothing
    Q = _CH._exact_rational
    density = map(Q, opening.density)
    volume = Q(dx)
    current = map(opening.velocity) do u
        volume * sum(i -> density[i] * Q(u[i]), eachindex(density))
    end
    return (; charge_exact = volume * sum(density), ion_current_exact = current)
end

"""Report CAM midpoint charge/current and the persistent cyclic pair alongside the standard hybrid budgets."""
function _CH.cuda_camcl_host_diagnostics(
    st::_ResidentCUDACAMCL,
    species::AbstractVector = st.species,
)
    s = _cc_snapshot(st, species)
    c = s.core
    cfg = c.configuration
    populations = _CH.ParticleSet{1,Float64}[
        _CH.ParticleSet{1,Float64}(r.x, r.v, r.weight, r.id, r.tag, r.q, r.m) for r in c.species
    ]
    g = _CH.FourierGrid(cfg.n, cfg.L)
    model = get(cfg, :pressure, nothing)
    closure =
        model === nothing ? _CH.IsothermalElectrons(cfg.Te) :
        _CH.PolytropicElectrons(model.pe0, model.n0, model.gamma)
    divergence = zeros(Float64, g.n)
    axial = _ch_divergence_input(c.fields.B[1], 1)
    _CH.divergence!(divergence, (axial,), g)
    return (
        energy = _CH.energy_budget(populations, c.fields.B, c.fields.n, closure, g),
        momentum = _CH.momentum_budget(populations, c.fields.B, g),
        divergence_l2 = LinearAlgebra.norm(divergence),
        divergence_max = maximum(abs, divergence),
        time = c.time,
        step = c.step,
        velocity_phase = c.velocity_phase,
        velocity_offset = c.velocity_offset,
        cyclic = s.receipt,
        midpoint = _cc_midpoint_diagnostics(s.opening, cfg.dx[1]),
        magnetic_edit_pending = c.fields.B != s.pair.output,
    )
end
