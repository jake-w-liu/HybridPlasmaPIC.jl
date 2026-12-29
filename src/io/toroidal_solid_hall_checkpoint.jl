const _TSH_CHECKPOINT_KEYS = (
    :integrator,
    :schema,
    :phase,
    :configuration,
    :state,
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
)

const _TSH_CHECKPOINT_STATE_KEYS =
    (:magnetic, :current, :electric, :energy, :ampere_residual, :ohm_residual, :current_divergence)

function _tsh_state_record(state::_TSHState)
    return (
        magnetic = copy(state.magnetic),
        current = copy(state.current),
        electric = copy(state.electric),
        energy = state.energy,
        ampere_residual = state.ampere_residual,
        ohm_residual = state.ohm_residual,
        current_divergence = state.current_divergence,
    )
end

function _tsh_checkpoint_snapshot(st)
    _tsh_boundary(st)
    return (
        integrator = :toroidal_solid_hall,
        schema = st.drive === nothing ? 1 : 2,
        phase = :synchronized_meridian_flux_v1,
        configuration = deepcopy(st.configuration),
        state = _tsh_state_record(st.state),
        time = st.time,
        step = st.step,
        last_dt = st.last_dt,
        opening_time = st.opening_time,
        opening = st.opening === nothing ? nothing : copy(st.opening),
        initial_energy = st.initial_energy,
        initial_toroidal_flux = st.initial_toroidal_flux,
        prior_work = st.prior_work,
        last_work = st.last_work,
        total_work = st.total_work,
    )
end

function _tsh_checkpoint_clock(s, ::Type{T}) where {T}
    _validate_checkpoint_clock_state(s, T)
    s.last_dt isa T && s.opening_time isa T && isfinite(s.last_dt) && isfinite(s.opening_time) ||
        throw(ArgumentError("solid Hall checkpoint interval has an invalid precision or range"))
    if iszero(s.step)
        all(t -> isequal(t, zero(T)), (s.time, s.last_dt, s.opening_time)) ||
            throw(ArgumentError("solid Hall unadvanced checkpoint has a nonzero clock"))
    else
        s.last_dt > 0 &&
            0 <= s.opening_time < s.time &&
            isequal(s.opening_time + s.last_dt, s.time) &&
            s.step - 1 <= _fixed_clock_bits(s.opening_time) &&
            (s.step == 1 ? isequal(s.opening_time, zero(T)) : s.opening_time > 0) ||
            throw(ArgumentError("solid Hall checkpoint interval does not tile its accepted clock"))
    end
    return nothing
end

function _tsh_checkpoint_magnetic(st, a)
    a isa Vector{_CompositeQ} && length(a) == length(st.state.magnetic) && all(isfinite, a) ||
        throw(ArgumentError("solid Hall checkpoint magnetic cochains differ from the mesh"))
    return nothing
end

function _tsh_checkpoint_replay(s, st::ToroidalSolidHall{T}) where {T}
    _validate_checkpoint_container(s, _TSH_CHECKPOINT_KEYS)
    keys(s) == _TSH_CHECKPOINT_KEYS &&
        s.integrator === :toroidal_solid_hall &&
        s.schema === (st.drive === nothing ? 1 : 2) &&
        s.phase === :synchronized_meridian_flux_v1 ||
        throw(ArgumentError("solid Hall checkpoint family or phase differs"))
    typeof(s.configuration) === typeof(st.configuration) &&
        isequal(s.configuration, st.configuration) || throw(
        ArgumentError("solid Hall checkpoint geometry, material or mass-solve policy differs"),
    )
    _tsh_checkpoint_clock(s, T)
    _validate_checkpoint_container(s.state, _TSH_CHECKPOINT_STATE_KEYS)
    keys(s.state) == _TSH_CHECKPOINT_STATE_KEYS ||
        throw(ArgumentError("solid Hall checkpoint field record layout differs"))
    _tsh_checkpoint_magnetic(st, s.state.magnetic)
    n = length(st.op.electric_mass)
    for leaf in (s.state.current, s.state.electric)
        leaf isa Vector{T} && length(leaf) == n && all(isfinite, leaf) || throw(
            ArgumentError(
                "solid Hall checkpoint electric or current cochains differ from the mesh",
            ),
        )
    end
    _yee_check_independent_arrays((s.state.current, s.state.electric))
    all(
        x -> x isa _CompositeQ && isfinite(x),
        (
            s.state.energy,
            s.state.ampere_residual,
            s.state.ohm_residual,
            s.state.current_divergence,
            s.initial_energy,
            s.initial_toroidal_flux,
        ),
    ) &&
        min(
            s.state.energy,
            s.initial_energy,
            s.state.ampere_residual,
            s.state.ohm_residual,
            s.state.current_divergence,
        ) >= 0 ||
        throw(ArgumentError("solid Hall checkpoint invalid energy, flux or residual receipt"))
    for transfer in (s.prior_work, s.last_work, s.total_work)
        transfer isa typeof(st.total_work) && _tsh_valid_work(st, transfer) ||
            throw(ArgumentError("solid Hall checkpoint invalid work receipt"))
    end
    _tsh_add_work(s.prior_work, s.last_work) == s.total_work &&
        _tsh_flux(st, s.state.magnetic) == s.initial_toroidal_flux &&
        _tsh_balanced(s.state.energy - s.initial_energy, s.total_work) ||
        throw(ArgumentError("solid Hall checkpoint cumulative flux or energy does not close"))

    expected = if iszero(s.step)
        s.opening === nothing &&
            s.prior_work == s.last_work == _tsh_zero_work(st.drive) &&
            s.state.energy == s.initial_energy ||
            throw(ArgumentError("solid Hall initial checkpoint contains completed work"))
        _tsh_stage(st, copy(s.state.magnetic))
    else
        _tsh_checkpoint_magnetic(st, s.opening)
        _yee_check_independent_arrays((s.opening, s.state.magnetic))
        s.step != 1 ||
            s.prior_work == _tsh_zero_work(st.drive) ||
            throw(ArgumentError("solid Hall first checkpoint step contains earlier work"))
        opening = _tsh_stage(st, copy(s.opening))
        _tsh_flux(st, s.opening) == s.initial_toroidal_flux &&
            _tsh_balanced(opening.energy - s.initial_energy, s.prior_work) ||
            throw(ArgumentError("solid Hall checkpoint opening flux or energy differs"))
        state, work = _tsh_rk4(st, opening, _exact_rational(s.last_dt))
        work == s.last_work ||
            throw(ArgumentError("solid Hall checkpoint latest work differs from RK4 replay"))
        state
    end
    isequal(_tsh_state_record(expected), s.state) ||
        throw(ArgumentError("solid Hall checkpoint closing cochains differ from replay"))
    return expected
end

function _validate_checkpoint_state(s, st::ToroidalSolidHall)
    return _tsh_operation(st) do
        _tsh_checkpoint_replay(s, st)
        nothing
    end
end

function _tsh_restore!(st, s)
    return _tsh_operation(st) do
        state = _tsh_checkpoint_replay(s, st)
        opening = s.opening === nothing ? nothing : copy(s.opening)
        st.state, st.opening = state, opening
        st.time, st.step, st.last_dt, st.opening_time = s.time, s.step, s.last_dt, s.opening_time
        st._accepted_clock = (st.time, st.step, st.last_dt, st.opening_time)
        st.initial_energy, st.initial_toroidal_flux = s.initial_energy, s.initial_toroidal_flux
        st.prior_work, st.last_work, st.total_work = s.prior_work, s.last_work, s.total_work
        st
    end
end

"""Save detached solid-torus Hall flux cochains and latest work to a raw checkpoint."""
function save_checkpoint(path::AbstractString, st::ToroidalSolidHall)
    return _tsh_operation(st) do
        record = _tsh_checkpoint_snapshot(st)
        _tsh_checkpoint_replay(record, st)
        _atomic_serialize(path, record)
    end
end

"""Replay and publish a compatible solid-torus Hall checkpoint."""
load_checkpoint!(st::ToroidalSolidHall, path::AbstractString) = _tsh_restore!(st, deserialize(path))

function archive_run(
    path::AbstractString,
    st::ToroidalSolidHall;
    rng_seed::Integer = 0,
    normalization::AbstractString = "axisymmetric Hall induction in coherent electromagnetic units",
    filter_desc::AbstractString = "",
    boundary_desc::AbstractString = "stationary PEC solid meridian",
    diagnostic_desc::AbstractString = "",
    rank_layout::AbstractString = "",
)
    return _tsh_operation(st) do
        record = _tsh_checkpoint_snapshot(st)
        _tsh_checkpoint_replay(record, st)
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

load_archive!(st::ToroidalSolidHall, path::AbstractString) = _tsh_restore!(st, load_run(path).state)
