# This family has no projection/phase migration from spectral or closed models.
const _COMPATIBLE_YEE_CHECKPOINT_FIELDS = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :initialized,
    :species,
    :fields,
    :current,
    :charge_n,
    :charge_np1,
    :time,
    :step,
    :last_dt,
    :last_report,
)
function _pyee_checkpoint_keys(s, required)
    _validate_checkpoint_container(s, required)
    length(keys(s)) == length(required) ||
        throw(ArgumentError("compatible Yee checkpoint contains unsupported fields"))
    return nothing
end
function _pyee_checkpoint_schema(st::ImplicitYeeEMPICStepper)
    if _pyee_pec(st.g)
        base = _pyee_is_relativistic(st) ? 2 : 1
        st.work.specular === nothing || (base += 4)
        st._background === nothing || (base += 2)
        return st.orbit_schedule === nothing ? base : base + 128
    end
    geometry = if st.g isa YeeGrid{3}
        5
    elseif st.g isa YeeGrid{2}
        4
    else
        _pyee_is_relativistic(st) ? 3 : 2
    end
    schema = st._background === nothing ? geometry : geometry + 4
    _pyee_extended(st.g, st.shape) && (schema += 8)
    # A tuple of per-axis half-widths uses a distinct tensor configuration.
    st.shape isa Tuple && (schema += 16)
    st.work.maxwell === nothing || (schema += 32)
    return st.orbit_schedule === nothing ? schema : schema + 128
end
_pyee_checkpoint_family(g) =
    _pyee_pec(g) ? :implicit_pec_yee_cloud_midpoint : :implicit_periodic_yee_cloud_midpoint
_pyee_checkpoint_family(::NonuniformYeeGrid) = :implicit_nonuniform_pec_yee_cloud_midpoint
_pyee_checkpoint_has_interval(st) = _pyee_pec(st.g) || st.orbit_schedule !== nothing

function _pyee_checkpoint_data(s, st::ImplicitYeeEMPICStepper{T,S,K,M,D}) where {T,S,K,M,D}
    _pyee_binding(st, st.owners; values = false, counts = false, sources = false)
    fields_required =
        _pyee_checkpoint_has_interval(st) ? (_COMPATIBLE_YEE_CHECKPOINT_FIELDS..., :orbit_phase) :
        _COMPATIBLE_YEE_CHECKPOINT_FIELDS
    _pyee_checkpoint_keys(s, fields_required)
    relativistic = _pyee_is_relativistic(st)
    schema = _pyee_checkpoint_schema(st)
    legacy = !_pyee_pec(st.g) && schema === 2 && s.schema === 1
    s.integrator === _pyee_checkpoint_family(st.g) &&
        (s.schema === schema || legacy) &&
        s.phase === :synchronous_integer &&
        s.initialized === true ||
        throw(ArgumentError("unsupported compatible Yee family/schema/phase"))
    configuration = _pyee_configuration(st)
    if legacy
        configuration = merge(configuration, (path = :straight_less_than_one_period_v1,))
    end
    typeof(s.configuration) === typeof(configuration) && isequal(s.configuration, configuration) ||
        throw(ArgumentError("compatible Yee fixed grid/width/physics/solver policies must match"))
    _pyee_phase(st, s.initialized, s.time, s.step, s.last_dt, s.last_report)
    s.species isa Vector && length(s.species) == length(st.owners) ||
        throw(ArgumentError("compatible Yee checkpoint requires its ordered species count"))
    populations = _ElectrostaticHostParticle{D,T}[]
    for (index, record) in enumerate(s.species)
        _pyee_checkpoint_keys(record, _CHECKPOINT_PARTICLE_FIELDS)
        ps = _checkpoint_species(record, Val(D), T)
        ps isa _ElectrostaticHostParticle{D,T} &&
            isequal((ps.q, ps.m), st._species_scalars[index]) || throw(
            ArgumentError(
                "compatible Yee checkpoint requires ordinary matching populations/original factors",
            ),
        )
        push!(populations, ps)
    end
    _pyee_particles(st, populations)
    orbit = get(s, :orbit_phase, nothing)
    _pyee_validate_orbit_phase(st, orbit, populations, s.time, s.step, s.last_dt)
    _pyee_checkpoint_keys(s.fields, (:E, :B))
    _validate_checkpoint_fields(s.fields, (E = st.fields.E, B = st.fields.B))
    all(a -> a isa Array{T,D} && all(isfinite, a), (s.fields.E..., s.fields.B...)) || throw(
        ArgumentError("compatible Yee checkpoint fields must be finite ordinary matching arrays"),
    )
    s.current isa NTuple{3,Array{T,D}} || throw(
        ArgumentError("compatible Yee checkpoint current must be finite ordinary matching arrays"),
    )
    _pyee_current_values(s.current, st.g)
    for charge in (s.charge_n, s.charge_np1)
        charge isa Array{Rational{BigInt},D} && size(charge) == _pyee_charge_shape(st.g) ||
            throw(ArgumentError("compatible Yee checkpoint charge must be matching exact-Q arrays"))
        _pyee_finite(charge)
    end
    incoming = (
        s.species,
        s.fields.E...,
        s.fields.B...,
        s.current...,
        s.charge_n,
        s.charge_np1,
        _implicit_hybrid_particle_arrays(populations)...,
        _pyee_orbit_arrays(orbit)...,
    )
    owned = _pyee_owned_arrays(st)
    for i in eachindex(incoming)
        for j = 1:(i-1)
            _particle_arrays_mightalias(incoming[i], incoming[j]) &&
                throw(ArgumentError("compatible Yee incoming physical roles must be independent"))
        end
        for a in owned
            _particle_arrays_mightalias(incoming[i], a) && throw(
                ArgumentError(
                    "compatible Yee incoming state must be detached from the destination",
                ),
            )
        end
    end
    # Configuration contains detached value metadata. Q source/report records
    # have their explicit numeric owner; shared BigInt values are not metadata.
    _validate_checkpoint_configuration(s, st, s.configuration)
    fields = YeeFields{D,T}(s.fields.E, s.fields.B)
    _pyee_field_values(fields, st.g)
    if orbit === nothing || orbit isa _PyeePECPhase
        _pyee_charge!(st.work.charge1, populations, st)
    else
        _pyee_orbit_charge!(st.work.charge1, populations, _pyee_orbit_state(orbit).positions, st)
    end
    isequal(st.work.charge1, s.charge_np1) ||
        throw(ArgumentError("compatible Yee incoming endpoint charge differs from its sources"))
    if s.step == 0
        all(a -> all(_particle_stored_zero, a), s.current) && isequal(s.charge_n, s.charge_np1) ||
            throw(
                ArgumentError(
                    "unstepped compatible Yee checkpoint requires zero current/equal sources",
                ),
            )
    end
    scale = _pyee_charge_scale(st, fields, populations, s.charge_np1)
    _pyee_constraints(
        st,
        fields,
        s.current,
        s.charge_np1,
        s.charge_np1,
        zero(T);
        continuity = false,
        scale = scale,
    )
    if s.step > 0
        report = _pyee_common_report(s.last_report)
        wall = _pyee_wall_ledger(orbit)
        if wall !== nothing
            _pyee_specular_momentum_matches(
                report.momentum_change,
                wall.wall_impulse,
                wall.lorentz_impulse,
                wall.residual_impulse,
            ) || throw(
                ArgumentError("compatible PEC saved wall momentum differs from its solve report"),
            )
        end
        if relativistic
            kinetic = _pyee_relativistic_kinetic_bounds(st, populations)
            kinetic == s.last_report.kinetic_after || throw(
                ArgumentError("saved proper momenta differ from the compatible Yee kinetic report"),
            )
        end
        actual = _pyee_constraints(
            st,
            fields,
            s.current,
            s.charge_n,
            s.charge_np1,
            s.last_dt;
            scale = report.charge_scale,
        )
        actual == (report.continuity, report.gauss) || throw(
            ArgumentError(
                "compatible Yee report differs from saved current/source/field constraints",
            ),
        )
    end
    if orbit isa _PyeePECPhase
        _pyee_replay_pec!(st, orbit, populations, s)
    elseif orbit !== nothing
        _pyee_replay_orbits!(st, orbit, populations, s)
    end
    return populations, fields
end
function _validate_checkpoint_state(s, st::ImplicitYeeEMPICStepper)
    _pyee_checkpoint_data(s, st)
    return nothing
end
function _checkpoint_state(st::ImplicitYeeEMPICStepper, species::AbstractVector)
    _pyee_binding(st, species)
    _pyee_boundary(st)
    _pyee_stage!(st, species, zero(st.c))
    _pyee_ready!(st)
    state = (
        integrator = _pyee_checkpoint_family(st.g),
        schema = _pyee_checkpoint_schema(st),
        configuration = _pyee_configuration(st),
        phase = :synchronous_integer,
        initialized = true,
        species = [_checkpoint_particle_state(ps) for ps in species],
        fields = (E = st.fields.E, B = st.fields.B),
        current = st.J,
        charge_n = st.charge_n,
        charge_np1 = st.charge_np1,
        time = st.time[],
        step = st.step[],
        last_dt = st.last_dt[],
        last_report = st.last_report,
    )
    _pyee_checkpoint_has_interval(st) && (state = merge(state, (orbit_phase = st.orbit_phase,)))
    _validate_checkpoint_configuration(state, st, state.configuration)
    saved = deepcopy(state)
    _validate_checkpoint_state(saved, st)
    return saved
end
function _restore_checkpoint_state!(st::ImplicitYeeEMPICStepper, species::AbstractVector, s)
    _pyee_binding(st, species; values = false, counts = false, sources = false)
    _pyee_checkpoint_data(s, st)
    saved = deepcopy(s)
    incoming, fields = _pyee_checkpoint_data(saved, st)
    prepared, counts = _implicit_em_replacements(incoming)
    bindings = _implicit_em_bindings(incoming)
    _pyee_reserve!(st, incoming)
    return _pyee_commit!(
        st,
        prepared,
        counts,
        bindings,
        fields,
        saved.current,
        saved.charge_n,
        saved.charge_np1,
        saved.time,
        saved.step,
        saved.last_dt,
        saved.last_report,
        get(saved, :orbit_phase, nothing),
    )
end

"""
    save_checkpoint(path, st::ImplicitYeeEMPICStepper, species)

Atomically save the compatible periodic or PEC Yee family and all physical fields,
interval current, exact source snapshots, original-width/fixed policy and complete
synchronous clock/report. Raw checkpoints have no separate checksum.
"""
function save_checkpoint(path::AbstractString, st::ImplicitYeeEMPICStepper, species::AbstractVector)
    _acquire_pyee!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, species))
    finally
        _release_pyee!(st)
    end
end
"Validate original links, detach/revalidate and prepare complete physical/source/phase replacement before publication."
function load_checkpoint!(
    st::ImplicitYeeEMPICStepper,
    species::AbstractVector,
    path::AbstractString,
)
    _acquire_pyee!(st)
    try
        return _restore_checkpoint_state!(st, species, deserialize(path))
    finally
        _release_pyee!(st)
    end
end
function archive_run(
    path::AbstractString,
    st::ImplicitYeeEMPICStepper,
    species::AbstractVector;
    kwargs...,
)
    _acquire_pyee!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); kwargs...)
    finally
        _release_pyee!(st)
    end
end
"Verify the run-container checksum and apply the prepared physical and interval replay."
function load_archive!(st::ImplicitYeeEMPICStepper, species::AbstractVector, path::AbstractString)
    _acquire_pyee!(st)
    try
        loaded = load_run(path)
        return _restore_checkpoint_state!(st, species, loaded.state)
    finally
        _release_pyee!(st)
    end
end
