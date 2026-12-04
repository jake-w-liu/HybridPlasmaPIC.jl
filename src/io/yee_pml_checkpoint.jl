const _YEE_PML_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :pml_policy,
    :profile_policy,
    :inner,
    :memory,
    :dt,
    :cells,
    :peak_rate,
    :profile,
    :initialized,
    :phase,
    :ledger_step,
    _YEE_PML_LEDGER_FIELDS...,
)

# Schema 2 adds the complex-frequency-shifted kappa/alpha face peaks. Classical
# kappa=1/alpha=0 configurations keep writing the unchanged schema-1 payload.
const _YEE_PML_CHECKPOINT_FIELDS_V2 = (_YEE_PML_CHECKPOINT_FIELDS..., :kappa_peak, :alpha_peak)
const _YEE_PML_POLICY_V1 = :causal_directional_kappa1_alpha0_midpoint_kdk_original_h_v1
const _YEE_PML_POLICY_V2 = :causal_directional_cfs_kappa_alpha_midpoint_kdk_original_h_v2
const _YEE_PML_PROFILE_POLICY_V1 = :index_staggered_polynomial_v1
const _YEE_PML_PROFILE_POLICY_V2 = :index_staggered_polynomial_kappa_linear_alpha_v2

# True when any face stretch differs from the classical kappa=1, alpha=0 map.
function _yp_cfs(model::YeePML)
    kappa = any(pair -> any(k -> k != 1, pair), model.kappa_peak)
    return kappa || any(pair -> any(a -> !_particle_stored_zero(a), pair), model.alpha_peak)
end

function _checkpoint_state(model::YeePML)
    _yp_validate_config(model)
    _yp_validate_storage(model)
    _yp_boundary(model)
    saved = (
        integrator = :yee_ade_pml,
        schema_version = 1,
        pml_policy = _YEE_PML_POLICY_V1,
        profile_policy = _YEE_PML_PROFILE_POLICY_V1,
        inner = _checkpoint_state(model.inner),
        memory = (E = model._memory.E, B = model._memory.B),
        dt = model.dt,
        cells = model.cells,
        peak_rate = model.peak_rate,
        profile = model.profile,
        initialized = true,
        phase = :ready,
        ledger_step = model.ledger_step,
        initial_energy = model.initial_energy,
        last_exchange = model.last_exchange,
        total_exchange = model.total_exchange,
        last_field_defect = model.last_field_defect,
        total_field_defect = model.total_field_defect,
    )
    _yp_cfs(model) || return saved
    return merge(
        saved,
        (
            schema_version = 2,
            pml_policy = _YEE_PML_POLICY_V2,
            profile_policy = _YEE_PML_PROFILE_POLICY_V2,
            kappa_peak = model.kappa_peak,
            alpha_peak = model.alpha_peak,
        ),
    )
end

function _yp_checkpoint_memory(s, model::YeePML{D,T}) where {D,T}
    _validate_checkpoint_container(s, (:E, :B))
    length(keys(s)) == 2 ||
        throw(ArgumentError("PML checkpoint contains unsupported memory families"))
    s.E isa NTuple{3,NTuple{2,Union{Nothing,Array{T,D}}}} &&
        s.B isa NTuple{3,NTuple{2,Union{Nothing,Array{T,D}}}} || throw(
        ArgumentError(
            "PML checkpoint memories must use ordinary matching CPU arrays or absent slots",
        ),
    )
    memory = _YeePMLMemory{D,T}(s.E, s.B)
    _yp_memory_storage(memory, model.inner.g, model.cells)
    return memory
end

function _validate_checkpoint_state(s, model::YeePML{D,T}) where {D,T}
    _yp_validate_config(model; cache = false)
    # A classical destination accepts only schema 1 and a CFS destination only
    # schema 2; neither stretch is silently migrated into the other.
    cfs = _yp_cfs(model)
    required = cfs ? _YEE_PML_CHECKPOINT_FIELDS_V2 : _YEE_PML_CHECKPOINT_FIELDS
    _validate_checkpoint_container(s, required)
    length(keys(s)) == length(required) ||
        throw(ArgumentError("PML checkpoint contains unsupported fields"))
    s.integrator === :yee_ade_pml &&
        s.schema_version === (cfs ? 2 : 1) &&
        s.pml_policy === (cfs ? _YEE_PML_POLICY_V2 : _YEE_PML_POLICY_V1) &&
        s.profile_policy === (cfs ? _YEE_PML_PROFILE_POLICY_V2 : _YEE_PML_PROFILE_POLICY_V1) ||
        throw(ArgumentError("unsupported PML checkpoint schema or policy"))
    _validate_checkpoint_state(s.inner, model.inner)
    fixed = (:dt, :cells, :peak_rate, :profile)
    for name in (cfs ? (fixed..., :kappa_peak, :alpha_peak) : fixed)
        saved, expected = getproperty(s, name), getfield(model, name)
        typeof(saved) === typeof(expected) && isequal(saved, expected) ||
            throw(ArgumentError("PML checkpoint $name does not match destination"))
    end
    memory = _yp_checkpoint_memory(s.memory, model)
    rates = _yee_profile_axis_cache(model.inner.g, s.cells, s.peak_rate, s.profile, one(_YeeLayerQ))
    _yp_memory_values(memory, model.inner.g, rates, s.inner.step)
    _yee_check_independent_arrays((s.inner.fields.E..., s.inner.fields.B..., _yp_arrays(memory)...))
    fields = YeeFields{D,T}(s.inner.fields.E, s.inner.fields.B)
    energy = _yee_layer_energy(fields, model.inner)
    _yp_validate_budget(s, energy, s.inner.time, s.inner.step, s.dt, T)
    return nothing
end

function _restore_checkpoint_state!(model::YeePML, s)
    # Old field/memory/clock/ledger/cache values are replaceable. Only fixed
    # representation/configuration and destination storage gate this restore.
    _yp_validate_config(model; cache = false)
    _yp_validate_storage(model; check_pec = false, cache = false)
    _validate_checkpoint_state(s, model)
    saved = deepcopy(s)
    _validate_checkpoint_state(saved, model)
    memory = _yp_checkpoint_memory(saved.memory, model)
    rates = _yee_profile_axis_cache(
        model.inner.g,
        saved.cells,
        saved.peak_rate,
        saved.profile,
        one(_YeeLayerQ),
    )
    # Matching destination kappa/alpha peaks were checked above (schema 2) or
    # are the classical values (schema 1), so these tables equal the saved ones.
    kappas, alphas = _yp_axis_tables(
        model.inner.g,
        model.cells,
        model.kappa_peak,
        model.alpha_peak,
        model.profile,
    )
    # The whole source graph is detached. Canonical nested restore completes its
    # own detachment/checks before its first store. Fixed-size copies and typed
    # already-prepared assignments only follow that physical publication.
    _restore_checkpoint_state!(model.inner, saved.inner)
    _yp_copy_memory!(model._memory, memory)
    model._axis_rate = rates
    model._axis_kappa = kappas
    model._axis_alpha = alphas
    model.initial_energy = saved.initial_energy
    model.last_exchange = saved.last_exchange
    model.total_exchange = saved.total_exchange
    model.last_field_defect = saved.last_field_defect
    model.total_field_defect = saved.total_field_defect
    model.ledger_step = saved.ledger_step
    model.initialized = true
    model.phase = :ready
    return model
end

"""
    save_checkpoint(path, model::YeePML)

Atomically save the distinct causal directional ADE PML schema, fixed staggered
profile/timestep, synchronized vacuum fields/clock, every live memory and exact
signed exchange/field-defect ledgers. Ready count-zero memories must all be
stored zero; advanced memories remain actual state. Classical kappa=1/alpha=0
configurations write schema 1; any CFS kappa/alpha face writes schema 2 with
both peak tuples. Derived caches/candidates are omitted. No scalar-absorber,
forcing or particle state is inferred.
"""
function save_checkpoint(path::AbstractString, model::YeePML)
    _yp_acquire!(model)
    try
        return _save_checkpoint(path, model, _checkpoint_state(model))
    finally
        model.busy[] = false
    end
end

"""
    load_checkpoint!(model::YeePML, path)

Validate matching configuration and complete incoming PML history, detach all
fields/memories together, rebuild derived rate/kappa/alpha caches and restore
verbatim. Schema 1 restores only into a classical destination and schema 2 only
into a CFS destination with identical kappa/alpha peaks. Old
replaceable destination values may be stale. Physical/memory arrays and clock
Refs retain identities; no zero-memory migration, field projection or history
reconstruction occurs. Trusted Serialization/ordinary-copy/exclusive-access
premises apply. Runtime continuation acceptance is deferred.
"""
function load_checkpoint!(model::YeePML, path::AbstractString)
    _yp_acquire!(model)
    try
        return _restore_checkpoint_state!(model, deserialize(path))
    finally
        model.busy[] = false
    end
end

"Verify the archive checksum and restore the complete Yee PML state."
function load_archive!(model::YeePML, path::AbstractString)
    _yp_acquire!(model)
    try
        return _restore_checkpoint_state!(model, load_run(path).state)
    finally
        model.busy[] = false
    end
end

"""
    archive_run(path, model::YeePML; rng_seed, kwargs...)

Archive the same complete ADE PML state through the checksummed run container.
The seed is provenance only. Default units/boundary metadata describe the actual
vacuum/PEC/periodic grid and the distinct directional PML, either classical
kappa1/alpha0 or CFS kappa/alpha; no RNG, source waveform or measured
reflection result is supplied. Restore with `load_archive!(model, path)`.
"""
function archive_run(
    path::AbstractString,
    model::YeePML;
    normalization::Union{Nothing,AbstractString} = nothing,
    boundary_desc::Union{Nothing,AbstractString} = nothing,
    kwargs...,
)
    stretch = _yp_cfs(model) ? "CFS_PML_kappa_alpha" : "ADE_PML_kappa1_alpha0"
    normalization === nothing && (normalization = "epsilon0=1;mu0=1/c^2;directional_" * stretch)
    boundary_desc === nothing && (
        boundary_desc =
            join(map(p -> p ? "periodic" : "pec", model.inner.g.periodic), ",")::String *
            ";directional_ADE_PML"
    )
    _yp_acquire!(model)
    try
        return _archive_run(
            path,
            model,
            _checkpoint_state(model);
            normalization,
            boundary_desc,
            kwargs...,
        )
    finally
        model.busy[] = false
    end
end
