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
const _YEE_PML_POLICY_V3 = :causal_directional_kappa1_alpha0_midpoint_kdk_prescribed_current_v3
const _YEE_PML_POLICY_V4 = :causal_directional_cfs_kappa_alpha_midpoint_kdk_prescribed_current_v4
const _YEE_PML_PROFILE_POLICY_V1 = :index_staggered_polynomial_v1
const _YEE_PML_PROFILE_POLICY_V2 = :index_staggered_polynomial_kappa_linear_alpha_v2

# True when any face stretch differs from the classical kappa=1, alpha=0 map.
function _yp_cfs(model::YeePML)
    kappa = any(pair -> any(k -> k != 1, pair), model.kappa_peak)
    return kappa || any(pair -> any(a -> !_particle_stored_zero(a), pair), model.alpha_peak)
end

function _yp_checkpoint_policy(cfs, driven)
    if driven
        return cfs ? (4, _YEE_PML_POLICY_V4) : (3, _YEE_PML_POLICY_V3)
    end
    return cfs ? (2, _YEE_PML_POLICY_V2) : (1, _YEE_PML_POLICY_V1)
end

function _checkpoint_state(model::YeePML)
    _yp_validate_config(model)
    _yp_validate_storage(model)
    _yp_boundary(model)
    cfs = _yp_cfs(model)
    schema_version, pml_policy = _yp_checkpoint_policy(cfs, model.prescribed_current)
    saved = (
        integrator = :yee_ade_pml,
        schema_version = schema_version,
        pml_policy = pml_policy,
        profile_policy = cfs ? _YEE_PML_PROFILE_POLICY_V2 : _YEE_PML_PROFILE_POLICY_V1,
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
    cfs && (saved = merge(saved, (kappa_peak = model.kappa_peak, alpha_peak = model.alpha_peak)))
    return model.prescribed_current ? merge(saved, (current = model.current,)) : saved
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
    cfs = _yp_cfs(model)
    driven = model.prescribed_current
    schema_version, pml_policy = _yp_checkpoint_policy(cfs, driven)
    required = cfs ? _YEE_PML_CHECKPOINT_FIELDS_V2 : _YEE_PML_CHECKPOINT_FIELDS
    driven && (required = (required..., :current))
    _validate_checkpoint_container(s, required)
    length(keys(s)) == length(required) ||
        throw(ArgumentError("PML checkpoint contains unsupported fields"))
    s.integrator === :yee_ade_pml &&
        s.schema_version === schema_version &&
        s.pml_policy === pml_policy &&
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
    current = driven ? s.current : nothing
    fields = YeeFields{D,T}(s.inner.fields.E, s.inner.fields.B)
    _yp_validate_current(model, current, fields.E, s.inner.step)
    _yee_check_independent_arrays((
        fields.E...,
        fields.B...,
        _yp_arrays(memory)...,
        _yp_current_arrays(current)...,
    ))
    energy = _yee_layer_energy(fields, model.inner)
    _yp_validate_budget(s, energy, s.inner.time, s.inner.step, s.dt, T, current)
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
    model.current = model.prescribed_current ? saved.current : nothing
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
both peak tuples. Prescribed current uses classical schema 3 or CFS schema 4
and includes the latest electric-stage witness and exact source-work history.
Derived caches and candidates are omitted.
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
verbatim. The classical or CFS stretch, kappa/alpha peaks and prescribed-current
policy must match the destination. Driven schemas recompute latest source work
from the saved electric-stage witness. Replaceable destination values may be
stale. Restore retains physical and memory array identities and clock Refs. Trusted Serialization/ordinary-copy/exclusive-access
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
kappa1/alpha0 or CFS kappa/alpha, and identify prescribed-current mode when
enabled. Future impulses are supplied by the caller. Restore with
`load_archive!(model, path)`.
"""
function archive_run(
    path::AbstractString,
    model::YeePML;
    normalization::Union{Nothing,AbstractString} = nothing,
    boundary_desc::Union{Nothing,AbstractString} = nothing,
    kwargs...,
)
    stretch = _yp_cfs(model) ? "CFS_PML_kappa_alpha" : "ADE_PML_kappa1_alpha0"
    if normalization === nothing
        drive = model.prescribed_current ? ";prescribed_transverse_current" : ""
        normalization = "epsilon0=1;mu0=1/c^2;directional_" * stretch * drive
    end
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
