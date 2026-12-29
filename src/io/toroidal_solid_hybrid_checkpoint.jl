const _TSL_CHECKPOINT_KEYS = (
    :integrator,
    :schema,
    :phase,
    :configuration,
    :state,
    :canonical,
    :time,
    :step,
    :last_dt,
    :opening_time,
    :opening,
    :initial_energy,
    :initial_toroidal_flux,
    :prior_work,
    :last_work,
    :total_work,
    :last_continuity,
)

const _TSL_STATE_KEYS = (
    :motion,
    :magnetic,
    :charge,
    :relative_current,
    :electric,
    :magnetic_energy,
    :kinetic_energy,
    :relative_current_residual,
    :ohm_residual,
    :charge_rate_residual,
)

function _tsl_state_record(state)
    motion =
        [(x = map(copy, p.x), radial = copy(p.radial), axial = copy(p.axial)) for p in state.motion]
    return (
        motion = motion,
        magnetic = copy(state.magnetic),
        charge = copy(state.charge),
        relative_current = copy(state.relative_current),
        electric = copy(state.electric),
        magnetic_energy = state.magnetic_energy,
        kinetic_energy = state.kinetic_energy,
        relative_current_residual = state.relative_current_residual,
        ohm_residual = state.ohm_residual,
        charge_rate_residual = state.charge_rate_residual,
    )
end

function _tsl_checkpoint_snapshot(st)
    _tsl_boundary(st)
    return (
        integrator = :toroidal_solid_hybrid_pic,
        schema = 1,
        phase = :synchronous_ion_canonical_flux_v1,
        configuration = deepcopy(st.configuration),
        state = _tsl_state_record(st.state),
        canonical = deepcopy(st.canonical),
        time = st.time,
        step = st.step,
        last_dt = st.last_dt,
        opening_time = st.opening_time,
        opening = deepcopy(st.opening),
        initial_energy = st.initial_energy,
        initial_toroidal_flux = st.initial_toroidal_flux,
        prior_work = st.prior_work,
        last_work = st.last_work,
        total_work = st.total_work,
        last_continuity = st.last_continuity,
    )
end

function _tsl_validate_motion(st::ToroidalSolidHybridPIC{T}, motion, arrays) where {T}
    length(motion) == length(st.ions) ||
        throw(ArgumentError("solid hybrid checkpoint particle population differs"))
    push!(arrays, motion)
    for (p, values) in zip(st.ions, motion)
        n = length(p.weight)
        all(
            a -> a isa Vector{T} && length(a) == n && all(isfinite, a),
            (values.x..., values.radial, values.axial),
        ) && all(x -> 0 <= x < 1, values.x[3]) ||
            throw(ArgumentError("solid hybrid checkpoint ion coordinates or velocities differ"))
        append!(arrays, (values.x..., values.radial, values.axial))
    end
    return nothing
end

function _tsl_read_motion(st::ToroidalSolidHybridPIC{T}, raw, arrays) where {T}
    raw isa Vector || throw(ArgumentError("solid hybrid checkpoint requires ordered ion motion"))
    push!(arrays, raw)
    result = _TSEMotion{T}[]
    for p in raw
        _validate_checkpoint_container(p, (:x, :radial, :axial))
        keys(p) == (:x, :radial, :axial) &&
            p.x isa NTuple{3,Vector{T}} &&
            p.radial isa Vector{T} &&
            p.axial isa Vector{T} ||
            throw(ArgumentError("solid hybrid checkpoint ion layout differs"))
        push!(result, _TSEMotion(p.x, p.radial, p.axial))
    end
    _tsl_validate_motion(st, result, arrays)
    return result
end

# Replay rounds v_phi, so it cannot detect extra digits in the carried momentum.
# _round_significant uses the bit lengths of the numerator and denominator separately.
# The quotient can retain one extra bit. Trailing powers of two only change the scale.
function _tsl_checkpoint_momentum(x)
    isfinite(x) && ispow2(denominator(x)) || return false
    iszero(x) && return true
    n = abs(numerator(x))
    return ndigits(n; base = 2) - trailing_zeros(n) <= _TSH_BITS + 1
end

function _tsl_checkpoint_replay(saved, st::ToroidalSolidHybridPIC{T}) where {T}
    _validate_checkpoint_container(saved, _TSL_CHECKPOINT_KEYS)
    keys(saved) == _TSL_CHECKPOINT_KEYS &&
        saved.integrator === :toroidal_solid_hybrid_pic &&
        saved.schema === 1 &&
        saved.phase === :synchronous_ion_canonical_flux_v1 ||
        throw(ArgumentError("solid hybrid checkpoint family or phase differs"))
    typeof(saved.configuration) === typeof(st.configuration) &&
        isequal(saved.configuration, st.configuration) ||
        throw(ArgumentError("solid hybrid checkpoint mesh, closure or ion inventory differs"))
    _tsh_checkpoint_clock(saved, T)

    s = saved.state
    _validate_checkpoint_container(s, _TSL_STATE_KEYS)
    keys(s) == _TSL_STATE_KEYS ||
        throw(ArgumentError("solid hybrid checkpoint field layout differs"))
    _tsh_checkpoint_magnetic(st, s.magnetic)
    s.charge isa Vector{_CompositeQ} &&
        length(s.charge) == length(st.mesh._volume) &&
        all(q -> isfinite(q) && q >= 0, s.charge) ||
        throw(ArgumentError("solid hybrid checkpoint nodal charge differs from the mesh"))
    n = length(st.op.electric_mass)
    all(
        a -> a isa Vector{T} && length(a) == n && all(isfinite, a),
        (s.relative_current, s.electric),
    ) || throw(ArgumentError("solid hybrid checkpoint electric or current cochains differ"))
    saved.canonical isa Vector{Vector{_CompositeQ}} && length(saved.canonical) == length(st.ions) ||
        throw(ArgumentError("solid hybrid checkpoint canonical inventory differs"))
    for (p, momentum) in zip(st.ions, saved.canonical)
        length(momentum) == length(p.weight) && all(_tsl_checkpoint_momentum, momentum) ||
            throw(ArgumentError("solid hybrid checkpoint canonical momentum differs"))
    end
    arrays = Any[
        s.magnetic,
        s.charge,
        s.relative_current,
        s.electric,
        saved.canonical,
        saved.canonical...,
    ]
    motion = _tsl_read_motion(st, s.motion, arrays)
    all(
            x -> x isa _CompositeQ && isfinite(x) && x >= 0,
            (
                s.magnetic_energy,
                s.kinetic_energy,
                s.relative_current_residual,
                s.ohm_residual,
                s.charge_rate_residual,
                saved.initial_energy,
                saved.last_continuity,
            ),
        ) &&
        saved.initial_toroidal_flux isa _CompositeQ &&
        isfinite(saved.initial_toroidal_flux) ||
        throw(ArgumentError("solid hybrid checkpoint energy, charge or residual receipt differs"))
    for work in (saved.prior_work, saved.last_work, saved.total_work)
        work isa _TSLWork && all(isfinite, work) ||
            throw(ArgumentError("solid hybrid checkpoint has an invalid signed work ledger"))
    end
    _tsl_add_work(saved.prior_work, saved.last_work) == saved.total_work &&
        _tsh_flux(st, s.magnetic) == saved.initial_toroidal_flux &&
        s.magnetic_energy + s.kinetic_energy - saved.initial_energy ==
        _tsl_work_defect(saved.total_work) ||
        throw(ArgumentError("solid hybrid checkpoint flux or cumulative work does not close"))
    _tsl_kinetic_history(s, saved.initial_energy, saved.total_work)

    expected = if iszero(saved.step)
        saved.opening === nothing &&
            saved.prior_work == saved.last_work == _tsl_zero_work() &&
            iszero(saved.last_continuity) ||
            throw(ArgumentError("solid hybrid initial checkpoint contains completed work"))
        _yee_check_independent_arrays(arrays)
        _tsl_stage(st, copy(s.magnetic), deepcopy(motion), saved.canonical)
    else
        opening = saved.opening
        opening isa _TSLOpening{T} || throw(
            ArgumentError("solid hybrid checkpoint lacks its opening particle and field phase"),
        )
        _tsh_checkpoint_magnetic(st, opening.magnetic)
        push!(arrays, opening.magnetic)
        _tsl_validate_motion(st, opening.motion, arrays)
        _yee_check_independent_arrays(arrays)
        saved.step != 1 ||
            saved.prior_work == _tsl_zero_work() ||
            throw(ArgumentError("solid hybrid first checkpoint step contains earlier work"))
        before =
            _tsl_stage(st, copy(opening.magnetic), deepcopy(opening.motion), saved.canonical)
        _tsl_energy(before) - saved.initial_energy == _tsl_work_defect(saved.prior_work) &&
            _tsh_flux(st, before.magnetic) == saved.initial_toroidal_flux ||
            throw(ArgumentError("solid hybrid checkpoint opening flux or energy differs"))
        state, work, continuity =
            _tsl_rk4(st, before, saved.canonical, _exact_rational(saved.last_dt))
        work == saved.last_work && continuity == saved.last_continuity ||
            throw(ArgumentError("solid hybrid latest work or continuity differs from replay"))
        state
    end
    isequal(_tsl_state_record(expected), s) || throw(
        ArgumentError("solid hybrid closing particles, cochains or moments differ from replay"),
    )
    return expected
end

function _validate_checkpoint_state(saved, st::ToroidalSolidHybridPIC)
    return _tsl_operation(st) do
        _tsl_checkpoint_replay(saved, st)
        nothing
    end
end

function _tsl_restore!(st, saved)
    return _tsl_operation(st) do
        state = _tsl_checkpoint_replay(saved, st)
        canonical, opening = deepcopy(saved.canonical), deepcopy(saved.opening)
        accepted = deepcopy(canonical)
        st.state, st.canonical, st.opening = state, canonical, opening
        st._accepted_canonical = accepted
        st.time, st.step, st.last_dt, st.opening_time =
            saved.time, saved.step, saved.last_dt, saved.opening_time
        st._accepted_clock = (st.time, st.step, st.last_dt, st.opening_time)
        st.initial_energy, st.initial_toroidal_flux =
            saved.initial_energy, saved.initial_toroidal_flux
        st.prior_work, st.last_work, st.total_work =
            saved.prior_work, saved.last_work, saved.total_work
        st.last_continuity = saved.last_continuity
        st
    end
end

function save_checkpoint(path::AbstractString, st::ToroidalSolidHybridPIC)
    return _tsl_operation(st) do
        record = _tsl_checkpoint_snapshot(st)
        _tsl_checkpoint_replay(record, st)
        _atomic_serialize(path, record)
    end
end

load_checkpoint!(st::ToroidalSolidHybridPIC, path::AbstractString) =
    _tsl_restore!(st, deserialize(path))

function archive_run(
    path::AbstractString,
    st::ToroidalSolidHybridPIC;
    rng_seed::Integer = 0,
    normalization::AbstractString = "axisymmetric Hall hybrid; coherent electromagnetic units",
    filter_desc::AbstractString = "",
    boundary_desc::AbstractString = "stationary PEC; contained solid-torus ion paths",
    diagnostic_desc::AbstractString = "",
    rank_layout::AbstractString = "",
)
    return _tsl_operation(st) do
        record = _tsl_checkpoint_snapshot(st)
        _tsl_checkpoint_replay(record, st)
        meta = capture_metadata(;
            rng_seed,
            normalization,
            filter_desc,
            boundary_desc,
            diagnostic_desc,
            rank_layout,
        )
        save_run(path, record, meta)
    end
end

load_archive!(st::ToroidalSolidHybridPIC, path::AbstractString) =
    _tsl_restore!(st, load_run(path).state)
