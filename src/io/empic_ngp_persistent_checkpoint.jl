const _PLANAR_NGP_CHECKPOINT_KEYS = (
    :integrator,
    :schema_version,
    :phase_policy,
    :geometry,
    :spectral_signature,
    :configuration,
    :state,
)
const _PLANAR_NGP_BOUNDARY_KEYS =
    (:species, :fields, :owners, :clock, :initial_energy, :work, :costs, :localization)
const _PLANAR_NGP_CLOCK_KEYS =
    (:time, :step, :last_dt, :last_sub_dt, :source_time, :elapsed, :next_h)
const _PlanarNGPLocalizationCosts = @NamedTuple{evaluations::Int, root_candidates::Int}

function _checkpoint_state(st::PlanarNGPEMPICStepper, species::AbstractVector)
    _planar_ngp_ready(st, species)
    g = st.inner.g
    state = st.state::NamedTuple
    version, policy = _planar_ngp_schema(st.configuration, state)
    return (
        integrator = :planar_ngp_empic,
        schema_version = version,
        phase_policy = policy,
        geometry = (n = g.n, L = g.L, dx = g.dx),
        spectral_signature = st.spectral_signature,
        configuration = st.configuration,
        state = deepcopy(state),
    )
end

function _planar_ngp_validate_boundary(
    st::PlanarNGPEMPICStepper{T},
    boundary,
    schedule;
    opening = false,
) where {T}
    settings = st.configuration
    nominal = schedule.proposal
    boundary_keys =
        nominal === nothing ? _PLANAR_NGP_BOUNDARY_KEYS : (_PLANAR_NGP_BOUNDARY_KEYS..., :calendar)
    boundary isa NamedTuple && keys(boundary) == boundary_keys && boundary.fields isa NamedTuple ||
        throw(ArgumentError("persistent NGP checkpoint boundary layout differs"))
    clock = boundary.clock
    clock isa NamedTuple &&
        keys(clock) == _PLANAR_NGP_CLOCK_KEYS &&
        clock.time isa T &&
        clock.step isa Int &&
        clock.last_dt isa T &&
        clock.last_sub_dt isa T &&
        clock.next_h isa T &&
        settings.control.h_min <= clock.next_h <= settings.control.h_max &&
        _ec_q(clock.source_time) &&
        _ec_q(clock.elapsed) &&
        clock.source_time >= 0 &&
        clock.elapsed >= 0 || throw(ArgumentError("persistent NGP checkpoint clock layout differs"))
    if nominal !== nothing
        _empic1d_ngp_nominal_validate(
            T,
            boundary.calendar,
            nominal,
            settings.mobile,
            clock.source_time,
            _planar_ngp_nominal_minimum(settings);
            pending = schedule.pending,
        )
        quantum = get(settings, :adaptive_nominal_quantum, nothing)
        quantum === nothing || _empic1d_ngp_nominal_check_lattice(clock, boundary.calendar, quantum)
    end
    _validate_empic_clock_phase(clock.time, clock.step, clock.last_dt, clock.last_sub_dt)
    boundary.work isa NamedTuple &&
        keys(boundary.work) == _PLANAR_NGP_WORK_KEYS &&
        all(_ec_q, values(boundary.work)) &&
        _ec_q(boundary.initial_energy) &&
        boundary.initial_energy >= 0 ||
        throw(ArgumentError("persistent NGP checkpoint work layout differs"))
    _ec_costs_check(boundary.costs)
    boundary.localization isa _PlanarNGPLocalizationCosts &&
        all(>=(0), values(boundary.localization)) ||
        throw(ArgumentError("persistent NGP checkpoint localization costs differ"))

    inner, g = st.inner, st.inner.g
    particles = _ec_snapshot_check(inner, (species = boundary.species, fields = boundary.fields))
    length(particles) == length(st.bindings) ||
        throw(DimensionMismatch("persistent NGP checkpoint requires matching populations"))
    for (ps, binding) in zip(particles, st.bindings)
        isequal((nparticles(ps), ps.q, ps.m), (binding.count, binding.q, binding.m)) ||
            throw(ArgumentError("persistent NGP checkpoint counts or charge/mass differ"))
    end
    boundary.owners isa Vector{Vector{Int}} ||
        throw(ArgumentError("persistent NGP checkpoint requires canonical node owners"))
    fields = boundary.fields
    isequal(fields.rho_n, fields.rho_np1) && all(j -> isequal(j, first(fields.Jx)), fields.Jx) ||
        throw(ArgumentError("persistent NGP checkpoint range charge or mean current differs"))
    stage = _ec_new_stage(inner)
    _ec_restore_fields!(stage, fields)
    kinetic, field = _ec_energy(stage, particles)
    w = boundary.work
    balanced =
        w.total_defect == w.field_defect + w.particle_defect + w.coupling_defect &&
        w.coupling_defect == w.particle_work - w.work_used &&
        w.total_defect == kinetic + field - boundary.initial_energy
    # A seed saved on its own has no macro to replay. For an advanced
    # checkpoint, replay verifies the incoming owner charge and Gauss
    # constraint in the first attempt. Publication checks the outgoing
    # constraint and exact equality binds both charge arrays and owners.
    # Avoid two extra inventories and projections outside that budget.
    seed = !opening && iszero(clock.step)
    if seed || !balanced
        # Diagnose bad fields before reporting an energy mismatch. This
        # failure path always stops before any macro replay.
        meter = _ec_meter(settings.control)
        _empic1d_ngp_charge_visits!(meter, particles)
        inventory = _empic1d_ngp_inventory(particles, boundary.owners, g, inner.n0)
        charges = _pic_collection_charges(g, inner.n0, particles)
        target = _empic_collection_charge_target(inner, _empic_collection(inner), charges)
        rho = _empic1d_ngp_materialize(T, inventory.charge, target)
        isequal(fields.rho_np1, rho) ||
            throw(ArgumentError("persistent NGP checkpoint range charge or mean current differs"))
        _planar_ngp_constraint!(stage, fields, settings.control, meter)
        balanced ||
            throw(ArgumentError("persistent NGP checkpoint measured energy or defect differs"))
    end
    if !iszero(clock.step)
        clock.source_time > 0 && clock.elapsed > 0 ||
            throw(ArgumentError("persistent NGP advanced phase requires advancing exact clocks"))
    end
    _planar_ngp_history(st, boundary)
    return particles
end

function _validate_checkpoint_state(s, st::PlanarNGPEMPICStepper{T}) where {T}
    _validate_checkpoint_container(s, _PLANAR_NGP_CHECKPOINT_KEYS)
    g = st.inner.g
    state, settings = s.state, st.configuration
    state isa NamedTuple || throw(ArgumentError("persistent NGP checkpoint phase layout differs"))
    version, policy = _planar_ngp_schema(settings, state)
    keys(s) == _PLANAR_NGP_CHECKPOINT_KEYS &&
        s.integrator === :planar_ngp_empic &&
        s.schema_version === version &&
        s.phase_policy === policy &&
        isequal(s.geometry, (n = g.n, L = g.L, dx = g.dx)) &&
        isequal(s.spectral_signature, st.spectral_signature) &&
        s.spectral_signature == _ec_spectral_signature(g) &&
        _ec_identical(s.configuration, settings) ||
        throw(ArgumentError("persistent NGP checkpoint schema, grid or configuration differs"))
    has_retiming =
        policy in (:full_time_one_sided_ngp_retimed, :full_time_one_sided_ngp_sampled_nominal)
    state_keys =
        has_retiming ? (:current, :previous, :report, :retiming) : (:current, :previous, :report)
    keys(state) == state_keys ||
        throw(ArgumentError("persistent NGP checkpoint phase layout differs"))
    _ec_closed(s)
    _ec_independent(_ec_role_arrays(s))
    _empic_event_checkpoint_graph(s)
    retiming = get(state, :retiming, nothing)
    if has_retiming
        retiming isa NamedTuple{(:future, :pending, :admission)} && retiming.pending isa Tuple ||
            throw(ArgumentError("persistent NGP retimed checkpoint witnesses differ"))
        _empic1d_ngp_nominal_check_proposal(
            T,
            retiming.future,
            settings.mobile,
            _planar_ngp_nominal_minimum(settings),
        )
    end
    future = _planar_ngp_future(settings, state)
    _planar_ngp_validate_boundary(st, state.current, future)
    if iszero(state.current.clock.step)
        state.previous === nothing &&
            state.report === nothing &&
            (retiming === nothing || retiming.admission === nothing) ||
            throw(ArgumentError("persistent NGP seed checkpoint has unexpected macro history"))
        return nothing
    end
    previous, report = state.previous, state.report
    previous isa NamedTuple && report isa NamedTuple ||
        throw(ArgumentError("persistent NGP checkpoint requires its previous macro boundary"))
    admission = _planar_ngp_historical_schedule(st, state)
    particles = _planar_ngp_validate_boundary(st, previous, admission; opening = true)
    try
        _planar_ngp_replay_completed(st, state, particles, admission)
    catch failure
        failure isa _EMPICCoupledReject &&
            failure.reason === :field_constraint &&
            failure.stage === :origin || rethrow()
        throw(ArgumentError("persistent NGP full-time field constraint differs"))
    end
    return nothing
end

function _restore_planar_ngp_checkpoint!(st, species, saved)
    _planar_ngp_binding(st, species; values = false)
    _empic_event_checkpoint_live_links(saved, st, species)
    _validate_checkpoint_state(saved, st)
    # Complete validation of both boundaries and the replay before publishing
    # any field, particle leaf, one-sided owner or source clock.
    state = deepcopy(saved.state)
    return _planar_ngp_publish!(st, state)
end

function save_checkpoint(
    path::AbstractString,
    st::PlanarNGPEMPICStepper,
    species::AbstractVector = st.species,
)
    _planar_ngp_acquire!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, species))
    finally
        st.busy[] = false
    end
end

function load_checkpoint!(st::PlanarNGPEMPICStepper, species::AbstractVector, path::AbstractString)
    _planar_ngp_acquire!(st)
    try
        return _restore_planar_ngp_checkpoint!(st, species, deserialize(path))
    finally
        st.busy[] = false
    end
end

load_checkpoint!(st::PlanarNGPEMPICStepper, path::AbstractString) =
    load_checkpoint!(st, st.species, path)

function archive_run(
    path::AbstractString,
    st::PlanarNGPEMPICStepper,
    species::AbstractVector = st.species;
    kwargs...,
)
    _planar_ngp_acquire!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); kwargs...)
    finally
        st.busy[] = false
    end
end

function load_archive!(st::PlanarNGPEMPICStepper, species::AbstractVector, path::AbstractString)
    _planar_ngp_acquire!(st)
    try
        return _restore_planar_ngp_checkpoint!(st, species, load_run(path).state)
    finally
        st.busy[] = false
    end
end

load_archive!(st::PlanarNGPEMPICStepper, path::AbstractString) = load_archive!(st, st.species, path)
