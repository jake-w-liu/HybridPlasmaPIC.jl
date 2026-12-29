const _CCX_POLICY = :cartesian_persistent_kick_drift_kick_v1

function _ccx_admit(s, st::_CartesianCAMCL{T}) where {T}
    c = st.core
    n = c.g.n
    D = length(n)
    _ch_keys(s, _CC_CHECKPOINT_KEYS)
    s.integrator === :cuda_camcl_cartesian && s.schema === 1 && s.policy === _CCX_POLICY ||
        throw(ArgumentError("unsupported Cartesian CAM-CL checkpoint family or policy"))
    core, p, r = s.core, s.pair, s.receipt
    _cx_host_state(core, c; cyclic = true)
    _ch_keys(p, (:lead, :lag, :output))
    grid(a) = a isa Array{T,D} && size(a) == n
    vector(v) = v isa NTuple{3,Array{T,D}} && all(grid, v)
    all(vector, (p.lead, p.lag, p.output)) ||
        throw(ArgumentError("invalid Cartesian CAM-CL copy fields"))
    _ch_host_supported(_ccx_pair(p))
    D == 1 && _cc_same_axial(p.lead[1], p.lag[1], p.output[1])
    arrays = AbstractArray[_ccx_pair(p)...]
    if core.step == 0
        isequal(core.time, zero(T)) &&
            r === nothing &&
            s.opening === nothing &&
            isequal(p.lead, p.lag) &&
            isequal(p.lead, p.output) ||
            throw(ArgumentError("invalid initial Cartesian CAM-CL copies"))
    else
        r isa _CCXReceipt{T} || throw(ArgumentError("invalid Cartesian CAM-CL receipt"))
        nb = _cc_count(r.subcycles)
        h = _cx_interval(T, core.last_dt, nb; cyclic = true)
        isfinite(r.opening_time) &&
            0 <= r.opening_time < core.time &&
            _cc_opening_clock(r.opening_time, core.step, r) &&
            isequal(r.sub_dt, h / nb) &&
            isequal(
                _CH._validated_step_clock(r.opening_time, core.step - 1, h),
                (core.time, core.step),
            ) || throw(ArgumentError("Cartesian CAM-CL subcycle clock does not replay"))
        r.bootstrap in (:initial, :persistent, :copy_drift, :substep_change, :magnetic_edit) &&
            (r.bootstrap === :initial) == (core.step == 1) &&
            _ch_supported(r.drift) &&
            _ch_supported(r.amplitude) &&
            min(r.drift, r.amplitude) >= 0 &&
            r.live == (r.drift <= 0.1 * r.amplitude) ||
            throw(ArgumentError("invalid Cartesian CAM-CL drift or bootstrap receipt"))
        o = s.opening
        _ch_keys(o, (:lead, :lag, :density, :velocity))
        all(vector, (o.lead, o.lag, o.velocity)) &&
            grid(o.density) &&
            minimum(o.density) >= c.configuration.nfloor ||
            throw(ArgumentError("invalid Cartesian CAM-CL frozen grid"))
        _ch_host_supported(_ccx_opening(o))
        D == 1 && _cc_same_axial(o.lead[1], o.lag[1], p.output[1])
        r.bootstrap === :persistent ||
            isequal(o.lead, o.lag) ||
            throw(ArgumentError("Cartesian CAM-CL bootstrap needs matching copies"))
        append!(arrays, _ccx_opening(o))
    end
    append!(arrays, _ch_field_arrays(core.fields))
    for ps in core.species
        append!(arrays, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    if haskey(core, :offsets)
        foreach(a -> append!(arrays, a), core.offsets)
    end
    for v in values(core.metadata)
        v isa Tuple && all(a -> a isa AbstractArray, v) && append!(arrays, v)
    end
    _CH._particle_arrays_overlap(arrays) && throw(ArgumentError("Cartesian CAM-CL arrays overlap"))
    return nothing
end

function _ccx_replay!(st, s)
    bank, c = st.candidate, st.core
    if s.receipt === nothing
        _cc_seed_pair!(bank.pair, s.pair.output)
    else
        r = s.receipt
        o = bank.opening
        foreach(copyto!, _ccx_opening(o), _ccx_opening(s.opening))
        if r.bootstrap === :persistent
            _ch_launch!(
                c,
                "CAM-CL carried pair",
                _cc_output!,
                length(o.density),
                bank.pair.output,
                st.drift_work,
                st.amplitude_work,
                o.lead,
                o.lag,
            )
            maximum(st.drift_work) <= 0.1 * maximum(st.amplitude_work) ||
                throw(ArgumentError("Cartesian CAM-CL opening copies require a reset"))
        end
        measured = _ccx_evolve!(st, bank, r.sub_dt, r.subcycles)
        isequal(measured, (r.drift, r.amplitude)) ||
            throw(ArgumentError("Cartesian CAM-CL copy drift does not replay"))
    end
    CUDA.synchronize(c.stream)
    isequal(_cc_host_pair(bank.pair), s.pair) ||
        throw(ArgumentError("Cartesian CAM-CL latest magnetic pair does not replay"))
    return bank
end

function _cc_snapshot(st::_CartesianCAMCL, species; checkpoint = false)
    return _cc_guard(st) do
        c = st.core
        _ch_acquire(c)
        try
            _ch_scope(c) do
                _cx_storage(c, species; extra = _ccx_extra(st))
                pair = st.accepted.pair
                core = _ch_snapshot_locked(c, species; cyclic_B = pair.output)
                if checkpoint || !c.primed
                    rows = _cx_checkpoint_rows(c, species, c.motion)
                    _cx_replay_charges!(c, rows, c.fields)
                    c.primed || _ch_replay_initial_velocity!(c, rows, c.fields, c.g.volume)
                end
                s = (
                    integrator = :cuda_camcl_cartesian,
                    schema = 1,
                    policy = _CCX_POLICY,
                    core = core,
                    pair = _cc_host_pair(pair),
                    opening = st.receipt === nothing ? nothing :
                              _cc_host_opening(st.accepted.opening),
                    receipt = st.receipt,
                )
                _ccx_admit(s, st)
                checkpoint && _ccx_replay!(st, s)
                s
            end
        finally
            _ch_release(c)
        end
    end
end

function _cc_restore!(st::_CartesianCAMCL, species, incoming)
    return _cc_guard(st) do
        c = st.core
        _ch_acquire(c)
        try
            _ccx_admit(incoming, st)
            s = deepcopy(incoming)
            _ccx_admit(s, st)
            bank = _ch_fourier_scope(c, _ch_saved_fourier(s.core)) do
                _cx_storage(c, species; extra = _ccx_extra(st))
                _cx_metadata(c)
                _ccx_replay!(st, s)
            end
            _cx_restore!(c, species, s.core; cyclic_B = bank.pair.output)
            st.accepted, st.candidate = bank, st.accepted
            st.receipt = s.receipt
            st
        finally
            _ch_release(c)
        end
    end
end
_CH._validate_checkpoint_state(s, st::_CartesianCAMCL) = _ccx_admit(s, st)
_CH._checkpoint_state(st::_CartesianCAMCL, species::AbstractVector = st.species) =
    _cc_snapshot(st, species; checkpoint = true)
_CH._restore_checkpoint_state!(st::_CartesianCAMCL, species::AbstractVector, s) =
    _cc_restore!(st, species, s)
_CH._restore_checkpoint_state!(st::_CartesianCAMCL, s) = _cc_restore!(st, st.species, s)
_CH.cuda_camcl_host_snapshot(st::_CartesianCAMCL, species::AbstractVector = st.species) =
    _cc_snapshot(st, species)
function _CH.cuda_camcl_host_diagnostics(st::_CartesianCAMCL, species::AbstractVector = st.species)
    s = _cc_snapshot(st, species)
    return (;
        _ch_snapshot_diagnostics(s.core)...,
        cyclic = s.receipt,
        midpoint = _cc_midpoint_diagnostics(s.opening, st.core.g.volume),
        magnetic_edit_pending = s.core.fields.B != s.pair.output,
    )
end
