# This family persists its synchronous physical state, never an explicit-stepper
# surrogate or a nonlinear solver history/initial guess.
const _IMPLICIT_HYBRID_CHECKPOINT_FIELDS = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :initialized,
    :species,
    :fields,
    :floor_count,
    :time,
    :step,
    :last_dt,
    :last_report,
)

function _implicit_hybrid_checkpoint_keys(s, expected)
    _validate_checkpoint_container(s, expected)
    length(keys(s)) == length(expected) ||
        throw(ArgumentError("implicit hybrid checkpoint contains unsupported fields"))
    return nothing
end

function _implicit_hybrid_checkpoint_report(
    r,
    st::ImplicitHybridStepper{D,T},
    time,
    step,
    h,
) where {D,T}
    _implicit_hybrid_phase_values(true, time, step, h, r)
    _implicit_hybrid_report_policy(st, r)
    # These are history metadata checks, not a re-solve of an unavailable old
    # interval or evidence of the original calculation's numerical accuracy.
    return nothing
end

# Schemas 1-18 retain the original closure/preconditioner/subcycle combinations.
# Conducting electrons use 19-21 at a single midpoint and 22-24 for subcycles.
# Schemas 25 and 26 bind the particle chain. Field-aligned conduction uses
# 27–29 at a single midpoint, 30–32 for subcycles and 33/34 for the two chains.
# Spectral flux-limited conduction follows the same layout at offset +8.
function _implicit_hybrid_checkpoint_schema(st::ImplicitHybridStepper)
    # Reserve the full CIC family (including CGL 211) for each spline degree.
    offset = st.shape isa CIC ? 0 : st.shape isa TSC ? 256 : 512
    schema = offset + _implicit_hybrid_base_checkpoint_schema(st)
    source = st.external_heat
    source === nothing && return schema
    return schema +
           42 +
           42 * _implicit_hybrid_profiled_heat(source) +
           84 * (source.energy_limit !== nothing)
end

function _implicit_hybrid_base_checkpoint_schema(st::ImplicitHybridStepper)
    closure = st.model.closure
    closure isa EvolvingCGLElectrons && return 211
    if closure isa Union{FieldAlignedConductingElectrons,_FluxLimitedTransportClosure}
        offset = closure isa _FluxLimitedTransportClosure ? 8 : 0
        if st.work.chain !== nothing
            return offset + (st.work.advection === nothing ? 33 : 34)
        end
        first = offset + (st.subcycles == 1 ? 27 : 30)
        st.work.advection !== nothing && return first + 2
        return st.work.hall === nothing ? first : first + 1
    end
    if st.work.chain !== nothing
        return st.work.advection === nothing ? 25 : 26
    end
    schema = _implicit_hybrid_midpoint_checkpoint_schema(st)
    st.subcycles == 1 && return schema
    return schema + (st.model.closure isa ConductingElectrons ? 3 : 9)
end

function _implicit_hybrid_midpoint_checkpoint_schema(st::ImplicitHybridStepper)
    if st.model.closure isa ConductingElectrons
        st.work.advection !== nothing && return 21
        return st.work.hall === nothing ? 19 : 20
    end
    if st.model.closure isa TransportElectrons
        st.work.advection !== nothing && return 9
        return st.work.hall === nothing ? 7 : 8
    end
    closure_schema = st.model.closure isa _ImplicitHybridPressureClosure ? 2 : 1
    st.work.advection !== nothing && return closure_schema + 4
    return st.work.hall === nothing ? closure_schema : closure_schema + 2
end

function _checkpoint_state(st::ImplicitHybridStepper, species::AbstractVector)
    _implicit_hybrid_binding(st, species)
    _implicit_hybrid_boundary(st)
    configuration = _implicit_hybrid_configuration(st)
    state = (
        integrator = :implicit_hybrid_midpoint,
        schema = _implicit_hybrid_checkpoint_schema(st),
        configuration = configuration,
        phase = :synchronous_integer,
        initialized = true,
        species = [_checkpoint_particle_state(ps) for ps in species],
        fields = _hybrid_field_state(st.fields),
        floor_count = st.fields.floor_count[],
        time = st.time[],
        step = st.step[],
        last_dt = st.last_dt[],
        last_report = st.last_report,
    )
    source = st.external_heat
    if source !== nothing
        state = merge(state, (heat_phase = st.heat_phase,))
        profile = source.profile_reference
        profile === nothing || (state = merge(state, (heat_power_profile = copy(profile),)))
    end
    # The evolving receipt is a known exact numeric record, validated by its
    # report owner. It is not opaque configuration or retained storage metadata.
    metadata =
        st.model.closure isa _ImplicitHybridIndependentPressure ? configuration :
        (configuration, st.last_report)
    _validate_checkpoint_configuration(state, st, metadata)
    # Capture itself is detached so the shared writer's validation observes the
    # same independent ordinary arrays that a deserialized payload must own.
    return deepcopy(state)
end

function _validate_checkpoint_state(s, st::ImplicitHybridStepper{D,T}) where {D,T}
    _implicit_hybrid_binding(st, st.owners; values = false, counts = false)
    source = st.external_heat
    expected =
        source === nothing ? _IMPLICIT_HYBRID_CHECKPOINT_FIELDS :
        (_IMPLICIT_HYBRID_CHECKPOINT_FIELDS..., :heat_phase)
    _implicit_hybrid_profiled_heat(source) && (expected = (expected..., :heat_power_profile))
    _implicit_hybrid_checkpoint_keys(s, expected)
    s.integrator === :implicit_hybrid_midpoint &&
        s.schema === _implicit_hybrid_checkpoint_schema(st) &&
        s.phase === :synchronous_integer &&
        s.initialized === true ||
        throw(ArgumentError("unsupported implicit hybrid checkpoint family, schema or phase"))
    configuration = _implicit_hybrid_configuration(st)
    typeof(s.configuration) === typeof(configuration) && isequal(s.configuration, configuration) ||
        throw(
            ArgumentError(
                "implicit hybrid checkpoint fixed configuration must match the destination",
            ),
        )
    s.time isa T && s.step isa Int && s.last_dt isa T ||
        throw(ArgumentError("implicit hybrid checkpoint clock/history types differ"))
    _implicit_hybrid_checkpoint_report(s.last_report, st, s.time, s.step, s.last_dt)
    _implicit_hybrid_validate_heat_phase(
        st,
        get(s, :heat_phase, nothing),
        s.time,
        s.step,
        s.last_dt,
        s.last_report,
    )
    s.floor_count isa Int && s.floor_count == 0 ||
        throw(ArgumentError("implicit hybrid checkpoint requires an inactive density floor"))
    references = _hybrid_field_state(st.fields)
    _implicit_hybrid_checkpoint_keys(s.fields, keys(references))
    _validate_checkpoint_fields(s.fields, references)
    field_arrays =
        Tuple(a for value in values(s.fields) for a in (value isa Tuple ? value : (value,)))
    all(a -> a isa Array{T,D} && all(isfinite, a), field_arrays) || throw(
        ArgumentError("implicit hybrid checkpoint fields must be finite ordinary matching Arrays"),
    )
    all(n -> n >= T(st.model.nfloor), s.fields.n) || throw(
        ArgumentError("implicit hybrid checkpoint density must satisfy the strict floor bound"),
    )
    st.model.closure isa _ImplicitHybridPressureClosure && _validate_evolving_pressure(
        s.fields.pe,
        st.g;
        context = "implicit hybrid checkpoint electron pressure",
    )
    _validate_flux_pressure(s.fields.pe, st.model.closure)
    _validate_field_aligned_direction(st.model.closure, s.fields.B, T)
    _implicit_hybrid_validate_gyrotropic(st, s.fields)
    if st.external_heat !== nothing && s.step > 0
        thermal = electron_internal_energy(s.fields.n, st.model.closure, st.g; pe = s.fields.pe)
        isequal(s.last_report.solver.electron_free_energy_after, thermal) || throw(
            ArgumentError("implicit hybrid heated checkpoint endpoint thermal energy differs"),
        )
    end
    s.species isa Vector && length(s.species) == length(st.owners) ||
        throw(ArgumentError("implicit hybrid checkpoint requires its ordered population count"))
    populations = _ElectrostaticHostParticle{D,T}[]
    for (index, p) in enumerate(s.species)
        _implicit_hybrid_checkpoint_keys(p, _CHECKPOINT_PARTICLE_FIELDS)
        ps = _checkpoint_species(p, Val(D), T)
        ps isa _ElectrostaticHostParticle{D,T} &&
            isequal((ps.q, ps.m), st._species_scalars[index]) || throw(
            ArgumentError(
                "implicit hybrid checkpoint requires Vector leaves and fixed cached charges/masses",
            ),
        )
        push!(populations, ps)
    end
    _validate_hybrid_species(populations)
    profile = get(s, :heat_power_profile, nothing)
    if source !== nothing && source.profile_reference !== nothing
        profile isa Array{T,D} && isequal(profile, source.profile_reference) || throw(
            ArgumentError(
                "implicit hybrid checkpoint electron heat profile differs from the fixed source",
            ),
        )
    end
    profile_arrays = profile === nothing ? () : (profile,)
    arrays = (
        s.species,
        field_arrays...,
        _implicit_hybrid_particle_arrays(populations)...,
        profile_arrays...,
    )
    live = (
        _implicit_hybrid_field_arrays(st.fields)...,
        st.owners,
        st._species_scalars,
        st._population_counts,
        _implicit_hybrid_particle_arrays(st.owners)...,
        _implicit_hybrid_work_arrays(st.work)...,
        _implicit_hybrid_heat_arrays(st.external_heat)...,
        st.g.cbuf,
        st.g.tbuf,
        st.g.abuf,
        st.g.sbuf,
        st.g.midx...,
        st.g.kfull...,
        st.g.ik...,
        st.g.kvec...,
    )
    for i in eachindex(arrays)
        for j = 1:(i-1)
            _particle_arrays_mightalias(arrays[i], arrays[j]) && throw(
                ArgumentError(
                    "implicit hybrid checkpoint physical storage roles must be independent",
                ),
            )
        end
        for a in live
            _particle_arrays_mightalias(arrays[i], a) && throw(
                ArgumentError(
                    "implicit hybrid checkpoint must be detached from live public/private storage",
                ),
            )
        end
    end
    metadata =
        st.model.closure isa _ImplicitHybridIndependentPressure ? s.configuration :
        (s.configuration, s.last_report)
    _validate_checkpoint_configuration(s, st, metadata)
    if st.model.closure isa EvolvingCGLElectrons
        _implicit_hybrid_validate_gyrotropic_checkpoint(s, st, populations)
    end
    return nothing
end

function _implicit_hybrid_validate_gyrotropic_checkpoint(
    s,
    st::ImplicitHybridStepper{D,T},
    populations,
) where {D,T}
    f, saved = st.work.endpoint, s.fields
    if s.step > 0
        reported = s.last_report::_ImplicitHybridGyrotropicReport{T}
        _gyrotropic_energy(saved.pe, saved.cgl_dp, st.g) ==
        reported.gyrotropic_pressure.electron_after || throw(
            ArgumentError("implicit hybrid gyrotropic checkpoint endpoint thermal energy differs"),
        )
    end
    foreach(copyto!, f.B, saved.B)
    copyto!(f.pe, saved.pe)
    copyto!(f.cgl_dp, saved.cgl_dp)
    try
        _implicit_hybrid_moments!(st, f, populations)
        _implicit_hybrid_ohm!(st, f)
    catch err
        err isa _ImplicitHybridTrialError || rethrow()
        throw(
            ArgumentError(
                "implicit hybrid gyrotropic checkpoint endpoint cannot reproduce its fields",
            ),
        )
    end
    isequal(_hybrid_field_state(f), saved) ||
        throw(ArgumentError("implicit hybrid gyrotropic checkpoint derived endpoint fields differ"))
    return nothing
end

function _restore_checkpoint_state!(
    st::ImplicitHybridStepper{D,T},
    species::AbstractVector,
    s,
) where {D,T}
    # Old physical/qm/count/clock/phase values are replaceable. Fixed owner
    # identity, ordinary storage, cached binding, grid and solver policy are not.
    _implicit_hybrid_binding(st, species; values = false, counts = false)
    _validate_checkpoint_state(s, st)
    saved = deepcopy(s)
    _validate_checkpoint_state(saved, st)
    incoming =
        _ElectrostaticHostParticle{D,T}[_checkpoint_species(p, Val(D), T) for p in saved.species]
    prepared, counts = _implicit_hybrid_replacements(incoming)
    fields = HybridFields{D,T}(st.g.n; anisotropic = st.model.closure isa EvolvingCGLElectrons)
    _restore_checkpoint_fields!(_hybrid_field_state(fields), saved.fields)
    fields.floor_count[] = saved.floor_count
    # Reserve all stage leaves, gather/nonlinear vectors and concrete GMRES
    # storage before the first public store. This does not reconstruct physics.
    _implicit_hybrid_reserve!(st, incoming)
    return _implicit_hybrid_commit!(
        st,
        prepared,
        counts,
        fields,
        true,
        saved.time,
        saved.step,
        saved.last_dt,
        saved.last_report,
        get(saved, :heat_phase, nothing),
    )
end

"""
    save_checkpoint(path, st::ImplicitHybridStepper, species)

Atomically save `:implicit_hybrid_midpoint` with complete public fields, ordered
particles, synchronous clock/history, fixed physics and solver policy, and the
last accepted report. Schemas 1–18 cover identity, Hall and Hall advection
with isothermal, evolving or Ohmic transport electrons. Schemas 19–24 bind
conducting electrons. The Boris-chain modes use schema 25, or schema 26
with the Fourier blocks. All subcycled policies bind the subcycle count.
Prescribed electron heat adds a separate source phase at schema offset +42.
Spatial profiles add a further 42 and a finite energy limit adds 84.
Schema 211 binds evolving CGL and its two stored pressures on the complete field state.
TSC adds 256 and PCS adds 512 to the corresponding CIC schema.
Only initialized completed boundaries can be saved.
"""
function save_checkpoint(path::AbstractString, st::ImplicitHybridStepper, species::AbstractVector)
    _acquire_implicit_hybrid!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, species))
    finally
        st.busy = false
    end
end

"""
    load_checkpoint!(st::ImplicitHybridStepper, species, path)

Validate matching fixed configuration and complete incoming state, detach and
prepare every replacement and solver buffer, then publish fields/particles and
history verbatim. Stale destination physical values and phase are allowed.
Evolving CGL reproduces derived fields in detached scratch before publication.
Restore performs no implicit solve.
"""
function load_checkpoint!(st::ImplicitHybridStepper, species::AbstractVector, path::AbstractString)
    _acquire_implicit_hybrid!(st)
    try
        return _restore_checkpoint_state!(st, species, deserialize(path))
    finally
        st.busy = false
    end
end

function archive_run(
    path::AbstractString,
    st::ImplicitHybridStepper,
    species::AbstractVector{<:ParticleSet};
    kwargs...,
)
    _acquire_implicit_hybrid!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); kwargs...)
    finally
        st.busy = false
    end
end

"Verify the run-container checksum and perform the same prepared synchronous restore."
function load_archive!(st::ImplicitHybridStepper, species::AbstractVector, path::AbstractString)
    _acquire_implicit_hybrid!(st)
    try
        loaded = load_run(path)
        return _restore_checkpoint_state!(st, species, loaded.state)
    finally
        st.busy = false
    end
end
