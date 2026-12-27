const _AMV_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :policy,
    :phase,
    :T,
    :nbase,
    :lengths,
    :periodic_axes,
    :addresses,
    :c,
    :time,
    :step,
    :last_dt,
    :last_roundoff_work,
    :electric,
    :magnetic,
)
const _AMV_CONSTITUTIVE_FIELDS = (_AMV_CHECKPOINT_FIELDS..., :constitutive)
# Each medium keeps its schema. The policy additionally identifies the
# numerical geometry, including the particle and regrid interpolation.
const _AMV_LEGACY_POLICIES = (
    :constant_consistent_yee_hodge_exact_kdk_v1,
    :weighted_yee_hodge_exact_kdk_v1,
    :diagonal_whitney_rt_fan_exact_kdk_v1,
)
const _AMV_LEAF_POLICIES = (
    :constant_consistent_yee_hodge_exact_kdk_v2,
    :weighted_yee_hodge_exact_kdk_v2,
    :diagonal_whitney_rt_fan_exact_kdk_v2,
)

const _AMV_SLAB_POLICIES =
    (:slab_moments_yee_hodge_exact_kdk_v3, :weighted_slab_moments_yee_hodge_exact_kdk_v3)

function _amv_checkpoint_medium(model, constitutive)
    version = _amv_fan_medium(model) ? 3 : constitutive === nothing ? 1 : 2
    model.metric === :slab_moments && return version, _AMV_SLAB_POLICIES[version]
    policies = model.topology.legacy_numbering ? _AMV_LEGACY_POLICIES : _AMV_LEAF_POLICIES
    return version, policies[version]
end

function _amv_checkpoint_snapshot(model::AdaptiveMaxwellVacuum{T}) where {T}
    _amv_storage(model)
    topology = model.topology
    _amv_phase(model, model.time, model.step, model.last_dt, model.last_roundoff_work)
    _amv_fields(model, model.electric, model.magnetic)
    constitutive = _amv_constitutive(model)
    schema_version, policy = _amv_checkpoint_medium(model, constitutive)
    state = (
        integrator = :adaptive_maxwell_vacuum,
        schema_version = schema_version,
        policy = policy,
        phase = :synchronized,
        T = T,
        nbase = topology.nbase,
        lengths = topology.L,
        periodic_axes = topology.periodic_axes,
        addresses = copy(topology.addresses),
        c = model.c,
        time = model.time,
        step = model.step,
        last_dt = model.last_dt,
        last_roundoff_work = model.last_roundoff_work,
        electric = copy(model.electric),
        magnetic = copy(model.magnetic),
    )
    constitutive === nothing && return state
    return merge(state, (constitutive = deepcopy(constitutive),))
end

function _checkpoint_state(model::AdaptiveMaxwellVacuum)
    _amv_acquire(model)
    try
        _amv_fixed_clock(model)
        return _amv_checkpoint_snapshot(model)
    finally
        _amv_release(model)
    end
end

function _validate_checkpoint_state(saved, model::AdaptiveMaxwellVacuum{T}) where {T}
    _amv_mode(T)
    constitutive = _amv_constitutive(model)
    required = constitutive === nothing ? _AMV_CHECKPOINT_FIELDS : _AMV_CONSTITUTIVE_FIELDS
    schema_version, policy = _amv_checkpoint_medium(model, constitutive)
    _validate_checkpoint_container(saved, required)
    keys(saved) == required || throw(ArgumentError("adaptive Maxwell checkpoint keys differ"))
    legacy = model.topology.legacy_numbering
    other = legacy ? _AMV_LEAF_POLICIES : _AMV_LEGACY_POLICIES
    saved.policy === other[schema_version] && _ayt_numbering_mismatch(!legacy)
    saved.integrator === :adaptive_maxwell_vacuum &&
        saved.schema_version === schema_version &&
        saved.policy === policy &&
        saved.phase === :synchronized &&
        saved.T === T ||
        throw(ArgumentError("adaptive Maxwell checkpoint policy, phase or precision differs"))
    if constitutive !== nothing
        coefficients = get(saved, :constitutive, nothing)
        typeof(coefficients) === typeof(constitutive) && isequal(coefficients, constitutive) ||
            throw(
                ArgumentError("adaptive Maxwell checkpoint leaf constitutive coefficients differ"),
            )
    end
    topology = model.topology
    for (name, expected) in (
        (:nbase, topology.nbase),
        (:lengths, topology.L),
        (:periodic_axes, topology.periodic_axes),
        (:addresses, topology.addresses),
        (:c, model.c),
    )
        value = getproperty(saved, name)
        typeof(value) === typeof(expected) && isequal(value, expected) ||
            throw(ArgumentError("adaptive vacuum checkpoint $(name) differs"))
    end
    _amv_phase(model, saved.time, saved.step, saved.last_dt, saved.last_roundoff_work)
    _amv_fixed_clock(saved)
    saved.electric isa Vector{T} && saved.magnetic isa Vector{T} ||
        throw(ArgumentError("adaptive vacuum checkpoint fields need ordinary exact-type vectors"))
    Base.mightalias(saved.electric, saved.magnetic) &&
        throw(ArgumentError("adaptive vacuum checkpoint electric and magnetic arrays overlap"))
    _amv_fields(model, saved.electric, saved.magnetic)
    return nothing
end

function _amv_restore_locked!(model, saved)
    _amv_storage(model)
    _validate_checkpoint_state(saved, model)
    electric, magnetic = copy(saved.electric), copy(saved.magnetic)
    return _amv_publish!(
        model,
        electric,
        magnetic,
        saved.time,
        saved.step,
        saved.last_dt,
        deepcopy(saved.last_roundoff_work),
    )
end

function _restore_checkpoint_state!(model::AdaptiveMaxwellVacuum, saved)
    _amv_acquire(model)
    try
        return _amv_restore_locked!(model, saved)
    finally
        _amv_release(model)
    end
end

"""Atomically save the adaptive vacuum's synchronized fields and fixed-step phase."""
function save_checkpoint(path::AbstractString, model::AdaptiveMaxwellVacuum)
    _amv_acquire(model)
    try
        return _save_checkpoint(path, model, _amv_checkpoint_snapshot(model))
    finally
        _amv_release(model)
    end
end

"""Restore adaptive Maxwell fields with matching topology, speed and leaf coefficients."""
function load_checkpoint!(model::AdaptiveMaxwellVacuum, path::AbstractString)
    _amv_acquire(model)
    try
        return _amv_restore_locked!(model, deserialize(path))
    finally
        _amv_release(model)
    end
end

function archive_run(
    path::AbstractString,
    model::AdaptiveMaxwellVacuum;
    rng_seed::Integer = 0,
    boundary_desc::AbstractString = "adaptive Yee periodic axes $(model.topology.periodic_axes)",
    normalization::AbstractString = "epsilon0=1",
    kwargs...,
)
    _amv_acquire(model)
    try
        return _archive_run(
            path,
            model,
            _amv_checkpoint_snapshot(model);
            rng_seed,
            boundary_desc,
            normalization,
            kwargs...,
        )
    finally
        _amv_release(model)
    end
end

function load_archive!(model::AdaptiveMaxwellVacuum, path::AbstractString)
    _amv_acquire(model)
    try
        return _amv_restore_locked!(model, load_run(path).state)
    finally
        _amv_release(model)
    end
end
