# checkpoint.jl — checkpoint/restart of the deterministic simulation state.
#
# The deterministic steppers use no RNG, so their restart state contains model
# and shape, particle phase space + provenance, canonical B,
# carried E with its current in resistive models, evolving electron pressure
# when present, the scalar transport carried ion force with its policy version,
# time/step counters, and the previous particle timestep. The frozen n+1/2 moments are scratch
# recomputed every step, so they are not stored.
# CAM-CL also retains its two magnetic copies, prior output, and subcycle phase.
# Electrostatic PIC retains E, density, background density, and priming/timestep
# state; the per-particle field gather buffers are scratch.
# Electromagnetic PIC also retains each species separately, its fast/full-step
# phase, and the charge snapshots/current used by continuity diagnostics.
# Hall-MHD retains the fluid fields, their public derived values, model, and
# clock. Inactive stage lapJ can be carried into the public fields; the other RK
# stage values are scratch. Hall-MHD carries no staggered timestep history.
# CollisionalHybridStepper extends these owners in collisional_checkpoint.jl
# with full RNG state, a fixed-step source ledger and every public hybrid field.
# ponytail: stdlib Serialization (no extra dep). Swap for HDF5 when cross-version
# or cross-language portability is needed.

using Serialization

const _HybridCheckpointStepper{D,T} = Union{HybridStepper{D,T},CAMCLStepper{D,T}}
const _ElectrostaticCheckpointStepper = Union{Electrostatic1D,ElectrostaticPIC}
const _ElectromagneticCheckpointStepper = Union{EMPIC1D,EMPIC}
const _ClosedYeeCheckpointStepper = Union{
    YeeLongitudinalPIC,
    YeeElectromagneticPIC,
    YeeImpactLongitudinalPIC,
    YeeAbsorbingLongitudinalPIC,
}
const _CheckpointStepper = Union{
    _HybridCheckpointStepper,
    _ElectrostaticCheckpointStepper,
    _ElectromagneticCheckpointStepper,
}

const _CHECKPOINT_REQUIRED_FIELDS = (
    :integrator,
    :D,
    :T,
    :ncell,
    :L,
    :model,
    :shape,
    :x,
    :v,
    :weight,
    :id,
    :tag,
    :q,
    :m,
    :B,
    :E,
    :time,
    :step,
    :last_dt,
)

const _ESPIC_CHECKPOINT_REQUIRED_FIELDS = (
    :integrator,
    :D,
    :T,
    :ncell,
    :L,
    :n0,
    :x,
    :v,
    :weight,
    :id,
    :tag,
    :q,
    :m,
    :E,
    :ne,
    :primed,
    :last_dt,
)

const _EMPIC_CHECKPOINT_REQUIRED_FIELDS = (
    :integrator,
    :D,
    :T,
    :ncell,
    :L,
    :n0,
    :c,
    :shape,
    :relativistic,
    :mobile,
    :mi,
    :n_sub,
    :electrons,
    :ions,
    :fields,
    :time,
    :step,
    :last_dt,
    :last_sub_dt,
)

const _CHECKPOINT_PARTICLE_FIELDS = (:x, :v, :weight, :id, :tag, :q, :m)

const _COLLECTION_CHECKPOINT_REQUIRED_FIELDS = (
    filter(k -> !(k in _CHECKPOINT_PARTICLE_FIELDS), _CHECKPOINT_REQUIRED_FIELDS)...,
    :particle_layout,
    :species,
)

const _HALL_CHECKPOINT_REQUIRED_FIELDS =
    (:integrator, :D, :T, :ncell, :L, :model, :fields, :stage_lapJ, :floor_count, :time, :step)

# The type of a saved record tells its fields and their types. Without @nospecialize the checks
# would be compiled again for each of these types.
function _validate_checkpoint_container(
    @nospecialize(s),
    @nospecialize(required = _CHECKPOINT_REQUIRED_FIELDS),
)
    s isa NamedTuple ||
        throw(ArgumentError("checkpoint file does not contain a valid checkpoint container"))
    absent = Symbol[]
    for name in required
        haskey(s, name) || push!(absent, name)
    end
    isempty(absent) ||
        throw(ArgumentError("checkpoint is missing required fields: $(join(absent, ", "))"))
    return nothing
end

function _validate_checkpoint_vector(name::Symbol, @nospecialize(a), N::Int, ::Type{T}) where {T}
    a isa AbstractVector ||
        throw(ArgumentError("checkpoint $(name) is $(typeof(a)), expected AbstractVector{$T}"))
    eltype(a) === T || throw(
        ArgumentError(
            "checkpoint $(name) eltype $(eltype(a)) ≠ $T (would silently convert on restore)",
        ),
    )
    length(a) == N ||
        throw(ArgumentError("checkpoint $(name) length $(length(a)) ≠ particle count $N"))
    _check_particle_vector_axes(name, a, N)
    return nothing
end

function _validate_checkpoint_array(
    name::Symbol,
    @nospecialize(a),
    reference::AbstractArray{T},
) where {T}
    a isa AbstractArray ||
        throw(ArgumentError("checkpoint $(name) is $(typeof(a)), expected AbstractArray{$T}"))
    eltype(a) === T || throw(
        ArgumentError(
            "checkpoint $(name) eltype $(eltype(a)) ≠ $T (would silently convert on restore)",
        ),
    )
    axes(a) == axes(reference) ||
        throw(ArgumentError("checkpoint $(name) axes $(axes(a)) ≠ $(axes(reference))"))
    return nothing
end

function _validate_checkpoint_particle_scalars(@nospecialize(s), ::Type{T}) where {T}
    s.q isa T || throw(
        ArgumentError("checkpoint q type $(typeof(s.q)) ≠ $T (would silently convert on restore)"),
    )
    s.m isa T || throw(
        ArgumentError("checkpoint m type $(typeof(s.m)) ≠ $T (would silently convert on restore)"),
    )
    _validated_charge_mass(s.q, s.m, T)
    return nothing
end

function _validate_checkpoint_scalar_state(@nospecialize(s), ::Type{T}) where {T}
    _validate_checkpoint_particle_scalars(s, T)
    _validate_checkpoint_time_state(s, T)
    return nothing
end

function _validate_checkpoint_clock_state(@nospecialize(s), ::Type{T}) where {T}
    s.time isa T || throw(
        ArgumentError(
            "checkpoint time type $(typeof(s.time)) ≠ $T (would silently convert on restore)",
        ),
    )
    _require_finite_nonnegative_real("checkpoint time", s.time, T)
    s.step isa Int || throw(
        ArgumentError(
            "checkpoint step type $(typeof(s.step)) ≠ Int (would fail or convert on restore)",
        ),
    )
    s.step >= 0 || throw(ArgumentError("checkpoint step must be nonnegative"))
    return nothing
end

function _validate_checkpoint_time_state(@nospecialize(s), ::Type{T}) where {T}
    _validate_checkpoint_clock_state(s, T)
    s.last_dt isa T || throw(ArgumentError("checkpoint last_dt type $(typeof(s.last_dt)) ≠ $T"))
    isfinite(s.last_dt) && s.last_dt >= zero(T) ||
        throw(ArgumentError("checkpoint last_dt must be finite and nonnegative"))
    (s.step == 0 ? iszero(s.last_dt) : s.last_dt > zero(T)) || throw(
        ArgumentError("checkpoint last_dt must be zero before stepping and positive afterward"),
    )
    return nothing
end

_validate_checkpoint_particle_state(@nospecialize(s), dims::Val) =
    _validate_checkpoint_particle_state(s, dims, s.T)

function _validate_checkpoint_particle_state(@nospecialize(s), ::Val{D}, ::Type{T}) where {D,T}
    s.x isa Tuple || throw(ArgumentError("checkpoint positions must be stored as a tuple"))
    s.v isa Tuple || throw(ArgumentError("checkpoint velocities must be stored as a tuple"))
    length(s.x) == D ||
        throw(ArgumentError("checkpoint has $(length(s.x)) position arrays, expected $D"))
    length(s.v) == 3 ||
        throw(ArgumentError("checkpoint has $(length(s.v)) velocity arrays, expected 3"))
    s.weight isa AbstractVector ||
        throw(ArgumentError("checkpoint weight is $(typeof(s.weight)), expected AbstractVector"))
    N = length(s.weight)
    _validate_checkpoint_vector(:weight, s.weight, N, T)
    for d = 1:D
        _validate_checkpoint_vector(Symbol(:x, d), s.x[d], N, T)
    end
    for c = 1:3
        _validate_checkpoint_vector(Symbol(:v, c), s.v[c], N, T)
    end
    _validate_checkpoint_vector(:id, s.id, N, UInt64)
    _validate_checkpoint_vector(:tag, s.tag, N, UInt32)
    return nothing
end

function _checkpoint_species(@nospecialize(s), dims::Val{D}, ::Type{T}) where {D,T}
    _validate_checkpoint_container(s, _CHECKPOINT_PARTICLE_FIELDS)
    _validate_checkpoint_particle_state(s, dims, T)
    _validate_checkpoint_particle_scalars(s, T)
    # A validated wrapper reuses the mover's species and relativistic checks
    # without copying particle arrays or converting saved scalar types.
    return ParticleSet{D,T}(s.x, s.v, s.weight, s.id, s.tag, s.q, s.m)
end

function _checkpoint_populations(@nospecialize(records), dims::Val{D}, ::Type{T}) where {D,T}
    records isa AbstractVector ||
        throw(ArgumentError("checkpoint species must be an ordered vector"))
    populations = ParticleSet{D,T}[]
    for record in records
        push!(populations, _checkpoint_species(record, dims, T))
    end
    return populations
end

function _validate_checkpoint_field_components(name::Symbol, @nospecialize(components), reference)
    components isa Tuple ||
        throw(ArgumentError("checkpoint $name fields must be stored as a tuple"))
    length(components) == length(reference) || throw(
        ArgumentError(
            "checkpoint has $(length(components)) $name arrays, expected $(length(reference))",
        ),
    )
    for c in eachindex(reference)
        _validate_checkpoint_array(Symbol(name, c), components[c], reference[c])
    end
    return nothing
end

function _validate_checkpoint_fields(@nospecialize(saved), fields::NamedTuple)
    _validate_checkpoint_container(saved, keys(fields))
    for (name, reference) in pairs(fields)
        if reference isa Tuple
            _validate_checkpoint_field_components(name, getproperty(saved, name), reference)
        else
            _validate_checkpoint_array(name, getproperty(saved, name), reference)
        end
    end
    return nothing
end

# Strict stage and closed-schema copies already have the exact field inventory.
function _copy_checkpoint_fields!(fields::NamedTuple{names}, saved::NamedTuple{names}) where {names}
    for (destination, source) in zip(values(fields), values(saved))
        if destination isa Tuple
            map(copyto!, destination, source)
        else
            copyto!(destination, source)
        end
    end
    return nothing
end

_restore_checkpoint_fields!(fields::NamedTuple{names}, saved::NamedTuple{names}) where {names} =
    _copy_checkpoint_fields!(fields, saved)

function _restore_checkpoint_fields!(fields::NamedTuple{names}, saved::NamedTuple) where {names}
    # IO validators admit fields by name. Select the destination inventory
    # before copying, leaving the model-specific admission rules in place.
    _validate_checkpoint_container(saved, names)
    return _copy_checkpoint_fields!(fields, NamedTuple{names}(saved))
end

function _validate_checkpoint_field_state(
    @nospecialize(s),
    st::_HybridCheckpointStepper{D,T},
) where {D,T}
    _validate_checkpoint_field_components(:B, s.B, st.fields.B)
    _validate_checkpoint_field_components(:E, s.E, st.fields.E)
    if _evolves_pressure(s.model.closure)
        _validate_checkpoint_container(s, (:pe,))
        s.pe isa Array{T,D} || throw(ArgumentError("checkpoint pe must be stored as Array{$T,$D}"))
        _validate_evolving_pressure(s.pe, st.g; context = "checkpoint electron pressure")
    end
    current = _checkpoint_current(s.model, st.fields)
    _validate_checkpoint_fields(s, current)
    for name in keys(current)
        _validate_checkpoint_finite(getproperty(s, name), "checkpoint $name")
    end
    _validate_checkpoint_friction(s, st)
    _transports_electrons(s.model.closure) && _validate_checkpoint_transport_state(s, st)
    _validate_checkpoint_friction_field(s, st)
    _validate_checkpoint_gyrotropic_state(s, st, s.model.closure)
    # The directional closures check both fields when validating their
    # pressure or transport policy. Other closures still carry B and E.
    if !(
        s.model.closure isa Union{
            FieldAlignedConductingElectrons,
            _FluxLimitedTransportClosure,
            _FaceFluxTransportClosure,
            EvolvingCGLElectrons,
        }
    )
        _validate_checkpoint_finite((s.B..., s.E...), "hybrid checkpoint field")
    end
    return nothing
end

# A checkpoint can append a second species before its first deposit. The
# single-population force and E already give every recoil in this case, even
# after a restart that did not store the corresponding J.
function _common_transport_recoil(field, recoil, E, force)
    all(component -> all(iszero, component), field) || return false
    for r in recoil, c = 1:3, i in eachindex(E[c])
        r[c][i] == E[c][i] - force[c][i] || return false
    end
    return true
end

function _validate_checkpoint_friction_field(
    @nospecialize(s),
    st::_HybridCheckpointStepper{D,T},
) where {D,T}
    names = (:friction_field_policy, :friction_field, :friction_current)
    # Legacy records omit the whole group. They can push the existing ions
    # verbatim and recover the field on the next accepted Ohm law.
    isdisjoint(keys(s), names) && return nothing
    _validate_checkpoint_container(s, names)
    haskey(s, :friction) && _carries_friction_field(s.model) ||
        throw(ArgumentError("checkpoint friction field requires a resistive transport mixture"))
    s.friction_field_policy === 1 ||
        throw(ArgumentError("unsupported checkpoint friction field policy"))
    field, current = s.friction_field, s.friction_current
    arrays = AbstractArray[s.E..., s.Eforce..., s.B..., s.pe, s.friction_density]
    append!(arrays, Iterators.flatten(s.friction))
    for p in s.species
        append!(arrays, (p.x..., p.v..., p.weight, p.id, p.tag))
    end
    for name in (:friction_field, :friction_current)
        components = getproperty(s, name)
        name === :friction_current && components === nothing && continue
        components isa NTuple{3,Array{T,D}} ||
            throw(ArgumentError("checkpoint $name must hold three Array{$T,$D}"))
        _validate_checkpoint_field_components(name, components, st.fields.E)
        _validate_checkpoint_finite(components, "checkpoint $name")
        append!(arrays, components)
    end
    _particle_arrays_overlap(arrays) &&
        throw(ArgumentError("checkpoint friction fields must have independent storage"))
    if current === nothing
        _common_transport_recoil(field, s.friction, s.E, s.Eforce) ||
            throw(ArgumentError("checkpoint without friction current requires common recoil"))
        return nothing
    end
    η, ηH = T(s.model.η), T(s.model.ηH)
    return _check_transport_friction_law(s.E, s.Eforce, current, field, η, ηH, st.g)
end

# Replay the carried transport law in its original order. The magnetic
# field may have changed since this calculation, so curl(B) cannot supply J.
# Specialize this loop on the arrays, independently of the checkpoint schema.
function _check_transport_friction_law(E, force, current, field, η, ηH, g)
    base = if iszero(ηH)
        nothing
    else
        work = map(similar, field)
        _add_complete_transport_field!(work, force, current, map(similar, field), η, ηH, g)
        work
    end
    for c = 1:3, i in eachindex(E[c])
        value = base === nothing ? _ohmic_field_value(force[c][i], η, current[c][i]) : base[c][i]
        isequal(value + field[c][i], E[c][i]) ||
            throw(ArgumentError("checkpoint friction field disagrees with the carried E"))
    end
    return nothing
end

function _validate_checkpoint_friction(
    @nospecialize(s),
    st::_HybridCheckpointStepper{D,T},
) where {D,T}
    count = haskey(s, :particle_layout) ? length(s.species) : 1
    if !_rubs(s.model, T, count)
        haskey(s, :friction) && throw(
            ArgumentError(
                "checkpoint friction requires several resistive species or a Coulomb model",
            ),
        )
        return nothing
    end
    _validate_checkpoint_container(s, (:friction,))
    s.friction isa Vector{NTuple{3,Array{T,D}}} && length(s.friction) == count ||
        throw(ArgumentError("checkpoint friction must be one stored vector field per ion species"))
    for field in s.friction
        _validate_checkpoint_field_components(:friction, field, st.fields.E)
        _validate_checkpoint_finite(field, "checkpoint ion friction")
    end
    names =
        s.model isa CoulombHybridModel ? (:friction_density, :resistivity) : (:friction_density,)
    _validate_checkpoint_container(s, names)
    for name in names
        field = getproperty(s, name)
        _validate_checkpoint_array(name, field, st.fields.n)
        all(x -> isfinite(x) && x >= 0, field) ||
            throw(ArgumentError("checkpoint $name must be finite and nonnegative"))
    end
    if s.model isa CoulombHybridModel && _particle_stored_zero(s.model.resistivity)
        all(_particle_stored_zero, s.resistivity) || throw(
            ArgumentError(
                "checkpoint cell resistivity must vanish when Coulomb resistivity is zero",
            ),
        )
        # Viscosity acts on the ions through E. Only the hyperresistive
        # field can still contribute to their recoil in this model.
        if _particle_stored_zero(s.model.ηH)
            for field in s.friction, component in field
                all(_particle_stored_zero, component) || throw(
                    ArgumentError(
                        "checkpoint ion recoil must vanish without resistivity or hyperresistivity",
                    ),
                )
            end
        end
    end
    return nothing
end

const _GYROTROPIC_CHECKPOINT_POLICY = :stored_pressure_pair_projected_moment_rk4_v1

function _validate_checkpoint_gyrotropic_state(@nospecialize(s), st, ::ElectronClosure)
    isdisjoint(keys(s), (:parallel_pressure, :gyrotropic_policy, :gyrotropic_history)) ||
        throw(ArgumentError("gyrotropic checkpoint metadata requires EvolvingCGLElectrons"))
    return nothing
end

function _validate_checkpoint_gyrotropic_state(
    @nospecialize(s),
    st::HybridStepper{D,T},
    closure::EvolvingCGLElectrons,
) where {D,T}
    _validate_checkpoint_container(s, (:parallel_pressure, :gyrotropic_policy, :gyrotropic_history))
    s.gyrotropic_policy === _GYROTROPIC_CHECKPOINT_POLICY ||
        throw(ArgumentError("unsupported gyrotropic pressure checkpoint policy"))
    s.parallel_pressure isa Array{T,D} &&
        s.B isa NTuple{3,Array{T,D}} &&
        s.E isa NTuple{3,Array{T,D}} ||
        throw(ArgumentError("checkpoint gyrotropic fields require ordinary matching Arrays"))
    _validate_checkpoint_finite(s.E, "checkpoint gyrotropic electric field")
    scalar = !haskey(s, :particle_layout)
    populations =
        scalar ? [_checkpoint_species(s, Val(D), T)] : _checkpoint_populations(s.species, Val(D), T)
    scalar &&
        !isone(only(populations).q) &&
        throw(ArgumentError("gyrotropic scalar checkpoints require unit ion charge"))
    particle_arrays =
        Tuple(a for ps in populations for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    _gyrotropic_independent((s.pe, s.parallel_pressure, s.B..., s.E...), particle_arrays)
    _require_independent_hybrid_species(populations)
    for ps in populations
        _validate_moment_particles(ps)
        _require_finite_particle_velocities(ps, "checkpoint gyrotropic ions")
    end
    _validate_gyrotropic_state(s.pe, s.parallel_pressure, s.B, closure, st.g)
    _validate_gyrotropic_history(s.gyrotropic_history, s.pe, s.parallel_pressure, st.g, s.step)
    return nothing
end

_evolving_pressure_checkpoint_copy(@nospecialize(s), ::ElectronClosure) = s
_evolving_pressure_checkpoint_copy(
    @nospecialize(s),
    ::Union{EvolvingCGLElectrons,_FaceFluxTransportClosure},
) = deepcopy(s)

_restore_checkpoint_gyrotropic!(st, @nospecialize(s), ::ElectronClosure) = nothing
function _restore_checkpoint_gyrotropic!(
    st::HybridStepper,
    @nospecialize(s),
    ::EvolvingCGLElectrons,
)
    copyto!(st.fields.cgl_dp, s.parallel_pressure)
    _publish_gyrotropic_history!(st, s.gyrotropic_history)
    return nothing
end

# Version of the TransportElectrons payload meaning (carried ion force E_force
# with constant dissipative transport). It is required; old payloads carry no force.
const _TRANSPORT_POLICY_VERSION = 1
# Conduction starts from the deviation of the temperature along each axis, rounded once, and
# removes the mean heat of all cells.
const _CONDUCTION_PREPARATION = :rounded_axis_deviation_global_mean
const _CONDUCTION_POLICY_VERSION = 2
const _FIELD_ALIGNED_CONDUCTION_POLICY_VERSION = 3
const _FLUX_LIMITED_CONDUCTION_POLICY_VERSION = 4
const _FIELD_ALIGNED_FLUX_LIMITED_POLICY_VERSION = 5
const _FIELD_ALIGNED_SPITZER_POLICY_VERSION = 6
const _FACE_FLUX_LIMITED_POLICY_VERSION = 7
const _CARTESIAN_FACE_FLUX_LIMITED_POLICY_VERSION = 8
const _JOINT_FACE_FLUX_LIMITED_POLICY_VERSION = 9

# The tags of the transport and conduction methods must be those that this version writes.
function _validate_checkpoint_tags(@nospecialize(s), @nospecialize(expected), method)
    _validate_checkpoint_container(s, keys(expected))
    for name in keys(expected)
        getproperty(s, name) === getproperty(expected, name) ||
            throw(ArgumentError("unsupported $method checkpoint policy"))
    end
    return nothing
end

function _validate_checkpoint_finite(@nospecialize(fields), context)
    for field in fields
        _validate_pressure_finite(field, context)
    end
    return nothing
end

_validate_checkpoint_conduction_state(@nospecialize(s), ::ElectronClosure) = nothing
function _validate_checkpoint_conduction_state(@nospecialize(s), closure::ConductingElectrons)
    return _validate_checkpoint_tags(
        s,
        _conduction_checkpoint_state(closure),
        "electron conduction",
    )
end

function _validate_checkpoint_conduction_state(
    @nospecialize(s),
    closure::FieldAlignedConductingElectrons,
)
    expected = _conduction_checkpoint_state(closure)
    _validate_checkpoint_tags(s, expected, "field-aligned conduction")
    # Admission follows the incoming model, including zero-to-active restore.
    # The derived direction/gradient workspace is recomputed, never loaded.
    T = eltype(s.pe)
    _electron_conductivity(closure, T)
    _validate_checkpoint_finite((s.B..., s.E...), "field-aligned checkpoint field")
    _validate_field_aligned_direction(closure, s.B, T)
    return nothing
end

function _validate_checkpoint_conduction_state(
    @nospecialize(s),
    closure::_FluxLimitedTransportClosure,
)
    expected = _conduction_checkpoint_state(closure)
    _validate_checkpoint_tags(s, expected, "flux-limited conduction")
    _validate_flux_pressure(s.pe, closure)
    _validate_checkpoint_finite((s.B..., s.E...), "flux-limited checkpoint field")
    _validate_field_aligned_direction(closure, s.B, eltype(s.pe))
    return nothing
end

function _validate_checkpoint_conduction_state(@nospecialize(s), closure::_FaceFluxTransportClosure)
    expected = _conduction_checkpoint_state(closure, ndims(s.pe))
    _validate_checkpoint_tags(s, expected, "face flux-limited conduction")
    _validate_checkpoint_container(s, (:conduction_history,))
    _validate_face_history(s.conduction_history, s.step, closure)
    _validate_checkpoint_finite((s.B..., s.E...), "face flux-limited checkpoint field")
    physical = (s.pe, s.B..., s.E...)
    for i in eachindex(physical), j = 1:i-1
        _particle_arrays_mightalias(physical[i], physical[j]) &&
            throw(ArgumentError("face flux-limited checkpoint fields must be independent"))
    end
    return nothing
end

function _validate_checkpoint_transport_state(
    @nospecialize(s),
    st::_HybridCheckpointStepper{D,T},
) where {D,T}
    _validate_checkpoint_container(s, (:transport_policy_version, :Eforce))
    _validate_checkpoint_conduction_state(s, s.model.closure)
    if !(s.model.closure isa Union{_FluxLimitedTransportClosure,_FaceFluxTransportClosure}) &&
       (haskey(s, :conduction_saturation) || haskey(s, :conduction_admission))
        throw(ArgumentError("flux-limited conduction tags require a flux-limited closure"))
    end
    s.transport_policy_version === _TRANSPORT_POLICY_VERSION || throw(
        ArgumentError(
            "checkpoint transport_policy_version $(repr(s.transport_policy_version)) ≠ $_TRANSPORT_POLICY_VERSION",
        ),
    )
    s.Eforce isa NTuple{3,Array{T,D}} ||
        throw(ArgumentError("checkpoint Eforce must be stored as three Array{$T,$D}"))
    # A valid writer stores independent arrays; shared payload storage
    # indicates a malformed or hand-edited state.
    others = Any[s.E..., s.B..., s.pe]
    for c = 1:3
        force = s.Eforce[c]
        _require_grid_array(:Eforce, c, force, st.g)
        _validate_pressure_finite(force, "checkpoint transport ion force")
        for other in others
            _particle_arrays_mightalias(force, other) &&
                throw(ArgumentError("checkpoint Eforce must not alias other saved fields"))
        end
        push!(others, force)
    end
    if !haskey(s, :particle_layout)
        isone(s.q) || throw(ArgumentError("transport scalar checkpoint populations require q = 1"))
    end
    return nothing
end

function _validate_checkpoint_integrator_state(
    @nospecialize(s),
    st::_HybridCheckpointStepper{D,T},
) where {D,T}
    expected = st isa CAMCLStepper ? :camcl : :rk4
    s.integrator === expected ||
        throw(ArgumentError("checkpoint integrator $(s.integrator) ≠ $expected"))
    if st isa CAMCLStepper
        _validate_checkpoint_container(s, (:Blead, :Blag, :Bout, :cl_h, :cl_live))
        _validate_checkpoint_fields(s, (Blead = st.Blead, Blag = st.Blag, Bout = st.Bout))
        s.cl_h isa T || throw(ArgumentError("checkpoint cl_h type $(typeof(s.cl_h)) ≠ $T"))
        s.cl_live isa Bool || throw(ArgumentError("checkpoint cl_live must be a Bool"))
        isfinite(s.cl_h) && s.cl_h >= zero(T) ||
            throw(ArgumentError("checkpoint cl_h must be finite and nonnegative"))
        s.cl_live &&
            iszero(s.cl_h) &&
            throw(ArgumentError("checkpoint live cyclic-leapfrog state requires positive cl_h"))
        if s.cl_live
            # A live pair was advanced with at least two subcycles. The
            # user may have edited B, so it need not match the last output.
            s.cl_h <= s.last_dt / 2 ||
                throw(ArgumentError("checkpoint CAM-CL substep exceeds half the last interval"))
            _validate_checkpoint_finite(
                (s.Blead..., s.Blag..., s.Bout...),
                "checkpoint CAM-CL field",
            )
        end
    end
    return nothing
end

function _validate_checkpoint_grid(@nospecialize(s), g::FourierGrid{D,T}) where {D,T}
    s.D == D || throw(ArgumentError("checkpoint dimension $(s.D) ≠ $D"))
    s.T == T || throw(
        ArgumentError(
            "checkpoint eltype $(s.T) ≠ $T (would silently convert and break bitwise restart)",
        ),
    )
    s.ncell == g.n || throw(ArgumentError("checkpoint grid $(s.ncell) ≠ $(g.n)"))
    s.L == g.L || throw(ArgumentError("checkpoint box lengths $(s.L) ≠ $(g.L)"))
    return nothing
end

# A raw pointer is process-local even when it is nested in an isbits parameter.
# Ordinary isbits configuration still avoids graph allocation entirely.
function _checkpoint_pointer_free_bits(::Type{T}) where {T}
    isbitstype(T) || return false
    T <: Ptr && return false
    for field in fieldtypes(T)
        _checkpoint_pointer_free_bits(field) || return false
    end
    return true
end

_checkpoint_backing_arrays(value::BitArray) = (value.chunks,)
_checkpoint_backing_arrays(value::Dict) = (value.slots, value.keys, value.vals)
_checkpoint_backing_arrays(value::IdDict) = (value.ht,)
_checkpoint_backing_arrays(value::Expr) = (value.args,)

function _queue_checkpoint_object!(pending, edges, item, logical, stored = true)
    push!(pending, (item, logical))
    edges === nothing || push!(edges, (item, stored))
    return nothing
end

# Walk logical storage and stored metadata. Array parents do not expand a view's
# logical extent, and standard container capacity stays opaque. A later logical
# visit upgrades a metadata visit; each object is expanded at most once per mode.
# Optional edge records distinguish actual serialized fields from synthetic
# custom-container iteration, without invoking a serializer or constructor.
function _visit_checkpoint_objects(f, @nospecialize(roots); backing = nothing, record = nothing)
    pending = Tuple{Any,Bool}[(roots, true)]
    seen = IdDict{Any,Bool}()
    while !isempty(pending)
        value, logical = pop!(pending)
        T = typeof(value)
        (
            (isbitstype(T) && (record === nothing || _checkpoint_pointer_free_bits(T))) ||
            value isa Union{String,Symbol,Module,Type}
        ) && continue
        haskey(seen, value) && (seen[value] || !logical) && continue
        seen[value] = logical
        logical && f(value)
        edges = record === nothing ? nothing : Tuple{Any,Bool}[]
        copied_view = value isa SubArray && parent(value) isa Array
        if value isa BitArray
            for buffer in _checkpoint_backing_arrays(value)
                backing === nothing || backing(buffer)
                record === nothing || _queue_checkpoint_object!(pending, edges, buffer, false)
            end
        elseif value isa AbstractArray && !(value isa AbstractRange)
            if logical && (
                !isbitstype(eltype(value)) ||
                (record !== nothing && !_checkpoint_pointer_free_bits(eltype(value)))
            )
                stored = value isa Union{Array,Memory} || copied_view
                for i in eachindex(value)
                    isassigned(value, i) &&
                        _queue_checkpoint_object!(pending, edges, value[i], true, stored)
                end
            end
            if !(value isa Union{Array,Memory})
                array_parent = parent(value)
                array_parent === value ||
                    _queue_checkpoint_object!(pending, edges, array_parent, false, !copied_view)
                for i = 1:fieldcount(T)
                    isdefined(value, i) || continue
                    item = getfield(value, i)
                    array_parent !== value && item === array_parent && continue
                    # Array-backed views serialize fresh parents and indices.
                    _queue_checkpoint_object!(pending, edges, item, true, !copied_view)
                end
            end
        elseif value isa AbstractDict
            stored = value isa Union{Dict,IdDict}
            for (key, item) in value
                _queue_checkpoint_object!(pending, edges, key, true, stored)
                _queue_checkpoint_object!(pending, edges, item, true, stored)
            end
            if stored
                if backing !== nothing
                    foreach(backing, _checkpoint_backing_arrays(value))
                end
            else
                for i = 1:fieldcount(T)
                    isdefined(value, i) &&
                        _queue_checkpoint_object!(pending, edges, getfield(value, i), true)
                end
            end
        elseif value isa Expr && record !== nothing
            # Expr serializes each argument, rebuilding its args vector.
            _queue_checkpoint_object!(pending, edges, value.head, true)
            _queue_checkpoint_object!(pending, edges, value.args, true, false)
            for item in value.args
                _queue_checkpoint_object!(pending, edges, item, true)
            end
        elseif value isa Set
            _queue_checkpoint_object!(pending, edges, value.dict, true)
        elseif value isa Core.SimpleVector
            for item in value
                _queue_checkpoint_object!(pending, edges, item, true)
            end
        else
            if value isa AbstractSet
                for item in value
                    _queue_checkpoint_object!(pending, edges, item, true, false)
                end
            end
            for i = 1:fieldcount(T)
                isdefined(value, i) &&
                    _queue_checkpoint_object!(pending, edges, getfield(value, i), true)
            end
        end
        record === nothing || record(value, logical, edges)
    end
    return nothing
end

# The owner is the object whose serialized data allocation will hold the logical
# array after loading. Generic wrappers preserve their declared parent; Arrays,
# Memory and each serialized Array-backed SubArray allocate their own data.
function _checkpoint_serialization_owner(array::AbstractArray)
    seen = IdSet{Any}()
    while true
        array in seen && throw(ArgumentError("checkpoint array parent cycle"))
        push!(seen, array)
        array isa Union{Array,Memory} && return array
        array isa BitArray && return array.chunks
        array isa SubArray && parent(array) isa Array && return array
        next = parent(array)
        next === array && return array
        array = next
    end
end

# The packed chunks holding the elements a parent chain reads, if a BitArray
# stores them. A parent cycle reports none, keeping the generic alias check.
function _checkpoint_packed_chunks(array::AbstractArray)
    seen = IdSet{Any}()
    while !(array in seen)
        array isa BitArray && return array.chunks
        push!(seen, array)
        next = parent(array)
        next === array && return nothing
        array = next
    end
    return nothing
end

function _validate_checkpoint_configuration_graph(
    @nospecialize(configuration),
    graph,
    require_independent,
)
    # Logical iteration can expose a raw pointer that lives in a wrapper's data.
    # Built-in value codecs reconstruct their private native resources instead.
    reached = IdSet{Any}()
    pending = Any[configuration]
    while !isempty(pending)
        value = pop!(pending)
        value in reached && continue
        push!(reached, value)
        haskey(graph, value) || continue
        if value isa FFTW.FFTWPlan || (value isa Ptr && value != C_NULL)
            throw(
                ArgumentError("checkpoint configuration contains a process-local native resource"),
            )
        end
        for (item, _) in graph[value].edges
            push!(pending, item)
        end
    end

    # Serialization tracks most mutable objects once. Immutable containers and
    # the BigInt/Regex value codecs are emitted per incoming edge. Counts capped
    # at two expose copied aliases while keeping fan-out and cycles bounded.
    counts = IdDict{Any,Int}()
    pending = Any[configuration]
    while !isempty(pending)
        value = pop!(pending)
        haskey(graph, value) || continue
        count = get(counts, value, 0)
        cycle_tracked = ismutable(value) && !(value isa Union{BigInt,Regex})
        count == (cycle_tracked ? 1 : 2) && continue
        counts[value] = count + 1
        for (item, stored) in graph[value].edges
            stored && push!(pending, item)
        end
    end

    claims = Tuple{AbstractArray,Any}[]
    copied = IdSet{Any}()
    tables = Union{Dict,IdDict,Expr}[]
    for (value, node) in graph
        get(counts, value, 0) > 0 || continue
        value isa Union{BigInt,Regex} &&
            get(counts, value, 0) > 1 &&
            throw(
                ArgumentError("checkpoint configuration repeats a value that serialization copies"),
            )
        value isa Union{Dict,IdDict,Expr} && push!(tables, value)
        node.logical && value isa AbstractArray || continue
        owner = _checkpoint_serialization_owner(value)
        push!(claims, (value, owner))
        if owner isa SubArray && parent(owner) isa Array
            get(counts, owner, 0) > 1 && throw(
                ArgumentError("checkpoint configuration repeats a view that serialization copies"),
            )
            if !(owner in copied)
                push!(copied, owner)
                indices = parentindices(owner)
                for (i, index) in enumerate(indices)
                    index isa AbstractArray && !(index isa AbstractRange) || continue
                    for j = 1:(i-1)
                        other = indices[j]
                        other isa AbstractArray &&
                            !(other isa AbstractRange) &&
                            _particle_arrays_mightalias(index, other) &&
                            throw(
                                ArgumentError(
                                    "checkpoint view indices alias storage that serialization copies independently",
                                ),
                            )
                    end
                    push!(claims, (index, owner))
                end
            end
        end
    end
    # Each reconstructed buffer is a separate allocation, including buffers
    # shared by distinct containers before serialization. Keep capacity opaque.
    for table in tables
        for (i, buffer) in enumerate(_checkpoint_backing_arrays(table))
            require_independent(buffer)
            push!(claims, (buffer, (table, i)))
        end
    end
    for i in eachindex(claims)
        array, owner = claims[i]
        for j = 1:(i-1)
            other, other_owner = claims[j]
            owner === other_owner && continue
            _particle_arrays_mightalias(array, other) && throw(
                ArgumentError(
                    "checkpoint configuration aliases storage that serialization copies independently",
                ),
            )
        end
    end
    return nothing
end

# FFT plans and scratch belong to the spectral solver and cannot be restored as
# detached configuration; the Yee geometry grids own no solver scratch.
_checkpoint_owned_scratch(g::FourierGrid) = (g.plan, g.iplan, g.cbuf, g.tbuf, g.abuf, g.sbuf)
_checkpoint_owned_scratch(::Union{YeeGrid,NonuniformYeeGrid}) = ()
function _register_checkpoint_configuration_owned!(
    remember,
    remember_backing,
    owned,
    @nospecialize(s),
    st,
)
    # Configuration is replaced on restore, whereas these arrays are copied into
    # destination storage. Include the payload to reject retained incoming links.
    for name in keys(s)
        name in (:model, :shape) && continue
        _visit_checkpoint_objects(remember, getproperty(s, name); backing = remember_backing)
    end
    # Capture must also reject links to scratch and Refs omitted from the payload.
    # Read-only grid geometry is independent configuration; FFT plans and scratch
    # belong to the solver and cannot be restored as detached configuration.
    owned[st] = true
    for name in fieldnames(typeof(st))
        name in (:g, :model, :shape) && continue
        _visit_checkpoint_objects(remember, getfield(st, name); backing = remember_backing)
    end
    _visit_checkpoint_objects(remember, _checkpoint_owned_scratch(st.g); backing = remember_backing)
    return nothing
end

function _validate_checkpoint_configuration(@nospecialize(s), st, @nospecialize(configuration))
    _checkpoint_pointer_free_bits(typeof(configuration)) && return nothing
    return _validate_checkpoint_configuration_registered(
        configuration,
    ) do remember, remember_backing, owned
        _register_checkpoint_configuration_owned!(remember, remember_backing, owned, s, st)
    end
end

function _validate_checkpoint_configuration_registered(
    @nospecialize(register_owned!),
    @nospecialize(configuration),
)
    _checkpoint_pointer_free_bits(typeof(configuration)) && return nothing
    # Whether any visit reached an object logically, not only as backing storage.
    owned = IdDict{Any,Bool}()
    arrays = AbstractArray[]
    function remember(value, logical = true)
        # Equal immutable metadata can be shared by value without owning state.
        # Its mutable children are still visited and registered independently.
        (ismutable(value) || value isa AbstractArray) || return nothing
        if haskey(owned, value)
            owned[value] |= logical
        else
            owned[value] = logical
            value isa AbstractArray && push!(arrays, value)
        end
        return nothing
    end
    remember_backing(buffer) = remember(buffer, false)
    register_owned!(remember, remember_backing, owned)
    graph = IdDict{Any,NamedTuple{(:logical, :edges),Tuple{Bool,Vector{Tuple{Any,Bool}}}}}()
    function record(value, logical, edges)
        # Serialization has dedicated value codecs for these types; their private
        # pointers are reconstructed rather than emitted as stored fields.
        value isa Union{Regex,BigInt} && empty!(edges)
        graph[value] = (logical = logical, edges = edges)
        return nothing
    end
    function require_independent(value)
        haskey(owned, value) && throw(
            ArgumentError(
                "checkpoint configuration must not reference evolving simulation storage",
            ),
        )
        if value isa AbstractArray
            # A value read through a BitArray shares that array's chunks. They link
            # it to state only if state reached them logically; packed backing
            # alone defers to the owned views' logical extents (Julia >= 1.13.3
            # reports every view of a BitArray as sharing its chunks).
            chunks = _checkpoint_packed_chunks(value)
            for array in arrays
                linked = array === chunks ? owned[array] : _particle_arrays_mightalias(value, array)
                linked && throw(
                    ArgumentError(
                        "checkpoint configuration must not alias evolving simulation storage",
                    ),
                )
            end
        end
    end
    _visit_checkpoint_objects(require_independent, configuration; record)
    _validate_checkpoint_configuration_graph(configuration, graph, require_independent)
    return nothing
end

function _validate_checkpoint_state(@nospecialize(s), st::_HybridCheckpointStepper{D,T}) where {D,T}
    collection = s isa NamedTuple && haskey(s, :particle_layout)
    _validate_checkpoint_container(
        s,
        collection ? _COLLECTION_CHECKPOINT_REQUIRED_FIELDS : _CHECKPOINT_REQUIRED_FIELDS,
    )
    _validate_checkpoint_grid(s, st.g)
    typeof(s.model) === typeof(st.model) ||
        throw(ArgumentError("checkpoint model type $(typeof(s.model)) ≠ $(typeof(st.model))"))
    typeof(s.shape) === typeof(st.shape) ||
        throw(ArgumentError("checkpoint shape type $(typeof(s.shape)) ≠ $(typeof(st.shape))"))
    _validate_evolving_model(s.model, T)
    if haskey(s, :conduction_temperature_law) && !(
        s.model.closure isa
        Union{FieldAlignedSpitzerConductingElectrons,JointFaceFluxLimitedConductingElectrons}
    )
        throw(
            ArgumentError("checkpoint tensor temperature law differs from the configured closure"),
        )
    end
    if haskey(s, :conduction_history) && !(s.model.closure isa _FaceFluxTransportClosure)
        throw(
            ArgumentError(
                "checkpoint face-conduction history requires the face flux-limited closure",
            ),
        )
    end
    if collection
        s.particle_layout === :collection ||
            throw(ArgumentError("unsupported checkpoint particle layout $(s.particle_layout)"))
        _validate_checkpoint_time_state(s, T)
        _validate_hybrid_species(_checkpoint_populations(s.species, Val(D), T))
    else
        _validate_checkpoint_scalar_state(s, T)
        _validate_checkpoint_particle_state(s, Val(D))
        _validate_checkpoint_finite((s.x..., s.v..., s.weight), "hybrid checkpoint particle data")
    end
    _validate_hybrid_clock_phase(s.time, s.step, s.last_dt)
    _validate_checkpoint_field_state(s, st)
    _validate_checkpoint_integrator_state(s, st)
    _validate_checkpoint_configuration(s, st, (s.model, s.shape))
    return nothing
end

_espic_checkpoint_integrator(::Electrostatic1D) = :espic1d
_espic_checkpoint_integrator(st::ElectrostaticPIC) =
    st.collection === nothing ? :espic : :espic_collection

# Native CIC records omit the shape and native scalar CIC omits the schema.
# Compensated collections always name their shape and carry accepted offsets.
_espic_compensated(st) =
    st isa ElectrostaticPIC && st.collection !== nothing && st.collection.coordinates !== nothing
_espic_collection_schema(st) = _espic_compensated(st) ? 3 : st.shape isa CIC ? 1 : 2
_espic_shape_fields(::CIC) = (;)
_espic_shape_fields(shape::_PeriodicESShape) = (schema_version = 2, shape = shape)

function _validate_espic_checkpoint_shape(@nospecialize(s), st)
    get(s, :shape, CIC()) === st.shape ||
        throw(ArgumentError("electrostatic checkpoint shape differs from its destination"))
    get(s, :schema_version, 1) === _espic_collection_schema(st) ||
        throw(ArgumentError("unsupported electrostatic checkpoint schema"))
    if _espic_compensated(st)
        _validate_checkpoint_container(s, (:shape, :particle_coordinates, :offsets))
        s.particle_coordinates === :compensated ||
            throw(ArgumentError("electrostatic checkpoint coordinate policy differs"))
    elseif haskey(s, :particle_coordinates) || haskey(s, :offsets)
        throw(ArgumentError("unexpected electrostatic checkpoint coordinate history"))
    end
    return nothing
end

function _validate_espic_checkpoint_phase(@nospecialize(s), ::Type{T}) where {T}
    s.primed isa Bool || throw(ArgumentError("checkpoint primed must be a Bool"))
    s.last_dt isa T &&
        isfinite(s.last_dt) &&
        (s.primed ? s.last_dt > zero(T) : iszero(s.last_dt)) ||
        throw(ArgumentError("checkpoint last_dt must be positive exactly when primed"))
    return nothing
end

function _validate_checkpoint_state(@nospecialize(s), st::_ElectrostaticCheckpointStepper)
    if s isa NamedTuple && haskey(s, :particle_layout)
        st isa ElectrostaticPIC && st.collection !== nothing || throw(
            ArgumentError(
                "collection checkpoint requires a collection ElectrostaticPIC destination",
            ),
        )
        return _validate_espic_collection_checkpoint(s, st)
    end
    st isa ElectrostaticPIC &&
        st.collection !== nothing &&
        throw(ArgumentError("collection ElectrostaticPIC requires a collection checkpoint"))
    _validate_checkpoint_container(s, _ESPIC_CHECKPOINT_REQUIRED_FIELDS)
    _validate_espic_checkpoint_shape(s, st)
    _validate_checkpoint_grid(s, st.g)
    expected = _espic_checkpoint_integrator(st)
    s.integrator === expected ||
        throw(ArgumentError("checkpoint integrator $(s.integrator) ≠ $expected"))
    T = eltype(st.ne)
    _validate_checkpoint_particle_scalars(s, T)
    s.q == -one(T) && s.m == one(T) ||
        throw(ArgumentError("electrostatic checkpoint requires electrons with q = -1 and m = 1"))
    s.n0 isa T && isequal(s.n0, st.n0) ||
        throw(ArgumentError("checkpoint background density $(s.n0) ≠ $(st.n0)"))
    _validate_espic_checkpoint_phase(s, T)
    _validate_checkpoint_particle_state(s, Val(length(st.g.n)))
    _validate_checkpoint_finite((s.x..., s.v..., s.weight), "electrostatic checkpoint particles")
    _validate_checkpoint_array(:ne, s.ne, st.ne)
    if st isa Electrostatic1D
        _validate_checkpoint_array(:E, s.E, st.E)
    else
        _validate_checkpoint_field_components(:E, s.E, st.E)
    end
    electric = st isa Electrostatic1D ? (s.E,) : s.E
    _validate_checkpoint_finite((s.ne, electric...), "electrostatic checkpoint fields")
    return nothing
end

function _checkpoint_particle_state(ps::ParticleSet)
    return (x = ps.x, v = ps.v, weight = ps.weight, id = ps.id, tag = ps.tag, q = ps.q, m = ps.m)
end

function _checkpoint_state(st::_HybridCheckpointStepper{D,T}, ps::ParticleSet{D,T}) where {D,T}
    _evolves_pressure(st.model.closure) && _validate_pressure_storage(st, ps)
    return _friction_checkpoint_state(st, ps, _checkpoint_particle_state(ps))
end

function _checkpoint_state(
    st::_HybridCheckpointStepper{D,T},
    species::AbstractVector{<:ParticleSet},
) where {D,T}
    species isa AbstractVector{<:ParticleSet{D,T}} ||
        throw(ArgumentError("checkpoint species must match the stepper dimension and precision"))
    _evolves_pressure(st.model.closure) && _validate_pressure_storage(st, species)
    particles = (
        particle_layout = :collection,
        species = [_checkpoint_particle_state(ps) for ps in species],
    )
    return _friction_checkpoint_state(st, species, particles)
end

# The friction belongs to the velocities at the time of E, which are not stored. The density and
# the resistivity of that time set the next recommended step.
function _friction_checkpoint_state(st, ps, particles)
    _check_hybrid_checkpoint_storage(st, ps)
    # Preparing a record for a different population layout must not change
    # the next kick, even if validation or the file write then fails.
    prepared = _prepared_friction(st, st.friction, ps)
    prepared === nothing && return _hybrid_checkpoint_state(st, particles)
    (; recoil, resistivity) = prepared
    friction = (; friction = recoil, friction_density = st.fields.n)
    isempty(resistivity) || (friction = (; friction..., resistivity))
    if prepared.carries_field && _carries_friction_field(st.model)
        field = prepared.field
        common = _common_transport_recoil(field, recoil, st.fields.E, st.pressure_work.Eforce)
        friction = (;
            friction...,
            friction_field_policy = 1,
            friction_field = field,
            friction_current = common ? nothing : st.fields.J,
        )
    end
    return _hybrid_checkpoint_state(st, (; particles..., friction...))
end

# The next push removes the resistive part of E from the ion force. It needs the current of the
# Ohm's law that gave E, because B can have been set since. Transport closures store their force.
function _checkpoint_current(model, f)
    (_evolves_pressure(model.closure) || !_has_resistive_field(model, eltype(f.n))) && return (;)
    iszero(eltype(f.n)(model.ηH)) && return (; J = f.J)
    return (; J = f.J, lapJ = f.lapJ)
end

# Stored scalar pressure; transport also stores its policy
# version and the carried ion force, which cannot be rebuilt from half-time
# particle moments.
# Only HybridStepper owns the force; other steppers reject the closure.
_pressure_checkpoint_state(st, ::ElectronClosure) = (pe = st.fields.pe,)
function _pressure_checkpoint_state(st::HybridStepper, closure::EvolvingCGLElectrons)
    _validate_gyrotropic_state(st.fields.pe, st.fields.cgl_dp, st.fields.B, closure, st.g)
    _validate_gyrotropic_boundary(st)
    return (
        pe = st.fields.pe,
        parallel_pressure = st.fields.cgl_dp,
        gyrotropic_policy = _GYROTROPIC_CHECKPOINT_POLICY,
        gyrotropic_history = deepcopy(_gyrotropic_work(st).history[]),
    )
end
_conduction_checkpoint_state(::ElectronClosure) = NamedTuple()
_conduction_checkpoint_state(::ConductingElectrons) = (
    conduction_policy_version = _CONDUCTION_POLICY_VERSION,
    conduction_preparation = _CONDUCTION_PREPARATION,
)
_conduction_checkpoint_state(::FieldAlignedConductingElectrons) = (
    conduction_policy_version = _FIELD_ALIGNED_CONDUCTION_POLICY_VERSION,
    conduction_operator = :odd_tensor_diagonal_nyquist,
    conduction_direction = :original_Q_nonzero_projector,
    conduction_preparation = _CONDUCTION_PREPARATION,
)
_conduction_checkpoint_state(::FluxLimitedConductingElectrons) = (
    conduction_policy_version = _FLUX_LIMITED_CONDUCTION_POLICY_VERSION,
    conduction_operator = :odd_joint_diagonal_nyquist,
    conduction_saturation = :harmonic_cm77_original_factors,
    conduction_preparation = _CONDUCTION_PREPARATION,
    conduction_admission = :prepared_vector_cap_projected_entropy,
)
const _FIELD_ALIGNED_FLUX_TAGS = (
    conduction_operator = :odd_tensor_diagonal_nyquist,
    conduction_direction = :original_Q_nonzero_B3_projector,
    conduction_saturation = :harmonic_cm77_full_spatial_tensor,
    conduction_preparation = _CONDUCTION_PREPARATION,
    conduction_admission = :prepared_vector_cap_projected_entropy,
)
_conduction_checkpoint_state(::FieldAlignedFluxLimitedConductingElectrons) = merge(
    (conduction_policy_version = _FIELD_ALIGNED_FLUX_LIMITED_POLICY_VERSION,),
    _FIELD_ALIGNED_FLUX_TAGS,
)
_conduction_checkpoint_state(::FieldAlignedSpitzerConductingElectrons) = merge(
    (conduction_policy_version = _FIELD_ALIGNED_SPITZER_POLICY_VERSION,),
    _FIELD_ALIGNED_FLUX_TAGS,
    (conduction_temperature_law = :original_quotient_spitzer_common_tensor,),
)
function _conduction_checkpoint_state(::FaceFluxLimitedConductingElectrons, dimensions)
    return (
        conduction_policy_version = dimensions == 1 ? _FACE_FLUX_LIMITED_POLICY_VERSION :
                                    _CARTESIAN_FACE_FLUX_LIMITED_POLICY_VERSION,
        conduction_operator = dimensions == 1 ? :periodic_1d_conservative_face_divergence :
                              :periodic_cartesian_conservative_face_divergence,
        conduction_saturation = :harmonic_hot_donor_cap,
        conduction_admission = :positive_ssprk2_symmetric_split,
    )
end
function _conduction_checkpoint_state(closure::JointFaceFluxLimitedConductingElectrons, dimensions)
    return (
        conduction_policy_version = _JOINT_FACE_FLUX_LIMITED_POLICY_VERSION,
        conduction_operator = :periodic_entropy_adjoint_field_aligned_faces,
        conduction_saturation = :joint_directional_donor_cap,
        conduction_admission = :positive_entropy_guarded_ssprk2_split,
        conduction_temperature_law = closure.reference_temperature === nothing ? :constant_tensor :
                                     :capped_spitzer_tensor,
    )
end
_pressure_checkpoint_state(st::HybridStepper, closure::_ScalarTransportClosure) = merge(
    (
        pe = st.fields.pe,
        transport_policy_version = _TRANSPORT_POLICY_VERSION,
        Eforce = st.pressure_work.Eforce,
    ),
    _conduction_checkpoint_state(closure),
)

function _pressure_checkpoint_state(st::HybridStepper{D}, c::_FaceFluxTransportClosure) where {D}
    return merge(
        (
            pe = st.fields.pe,
            transport_policy_version = _TRANSPORT_POLICY_VERSION,
            Eforce = st.pressure_work.Eforce,
            conduction_history = deepcopy(_face_conduction_history(st)),
        ),
        _conduction_checkpoint_state(c, D),
    )
end

_restore_transport_checkpoint_force!(st, @nospecialize(s), ::ElectronClosure) = nothing
function _restore_transport_checkpoint_force!(
    st::HybridStepper,
    @nospecialize(s),
    ::_ScalarTransportClosure,
)
    foreach(copyto!, st.pressure_work.Eforce, s.Eforce)
    return nothing
end

_restore_face_checkpoint_history!(::CAMCLStepper, @nospecialize(s)) = nothing
function _restore_face_checkpoint_history!(st::HybridStepper, @nospecialize(s))
    st.model.closure isa _FaceFluxTransportClosure || return nothing
    _publish_hybrid_thermal_history!(st, s.conduction_history)
    return nothing
end

function _hybrid_checkpoint_state(
    st::_HybridCheckpointStepper{D,T},
    particles::NamedTuple,
) where {D,T}
    common = (;
        integrator = st isa CAMCLStepper ? :camcl : :rk4,
        D = D,
        T = T,
        ncell = st.g.n,
        L = st.g.L,
        model = st.model,
        shape = st.shape,
        particles...,
        B = st.fields.B,
        E = st.fields.E,
        time = st.time[],
        step = st.step[],
        last_dt = st.last_dt[],
        _checkpoint_current(st.model, st.fields)...,
    )
    if _evolves_pressure(st.model.closure)
        return merge(common, _pressure_checkpoint_state(st, st.model.closure))
    end
    if st isa CAMCLStepper
        return merge(
            common,
            (
                Blead = st.Blead,
                Blag = st.Blag,
                Bout = st.Bout,
                cl_h = st.cl_h[],
                cl_live = st.cl_live[],
            ),
        )
    end
    return common
end

function _checkpoint_state(st::_ElectrostaticCheckpointStepper, ps::ParticleSet{D,T}) where {D,T}
    st isa ElectrostaticPIC && _espic_require_scalar(st)
    _check_scalar_pic_storage(st, ps)
    return (;
        integrator = _espic_checkpoint_integrator(st),
        D = D,
        T = T,
        ncell = st.g.n,
        L = st.g.L,
        n0 = st.n0,
        _checkpoint_particle_state(ps)...,
        E = st.E,
        ne = st.ne,
        primed = st.primed[],
        last_dt = st.last_dt[],
        _espic_shape_fields(st.shape)...,
    )
end

_empic_checkpoint_integrator(::EMPIC1D) = :empic1d
_empic_checkpoint_integrator(::EMPIC) = :empic
_empic_checkpoint_fields(st::EMPIC1D) = _empic_physical_fields(st)
_empic_checkpoint_fields(st::EMPIC) = _empic_physical_fields(st)

function _checkpoint_state(
    st::_ElectromagneticCheckpointStepper,
    electrons::ParticleSet,
    ions::Union{Nothing,ParticleSet} = nothing,
)
    _require_scalar_empic(st)
    _check_scalar_pic_storage(st, electrons, ions)
    return (
        integrator = _empic_checkpoint_integrator(st),
        D = length(st.g.n),
        T = typeof(st.n0),
        ncell = st.g.n,
        L = st.g.L,
        n0 = st.n0,
        c = st.c,
        shape = st.shape,
        relativistic = st.relativistic,
        mobile = st.mobile,
        mi = st.mi,
        n_sub = st.n_sub,
        electrons = _checkpoint_particle_state(electrons),
        ions = ions === nothing ? nothing : _checkpoint_particle_state(ions),
        fields = _empic_checkpoint_fields(st),
        time = st.time[],
        step = st.step[],
        last_dt = st.last_dt[],
        last_sub_dt = st.last_sub_dt[],
    )
end

function _validate_checkpoint_state(@nospecialize(s), st::_ElectromagneticCheckpointStepper)
    if s isa NamedTuple && haskey(s, :particle_layout)
        st.collection !== nothing || throw(
            ArgumentError(
                "collection checkpoint requires an electromagnetic collection destination",
            ),
        )
        return _validate_empic_collection_checkpoint(s, st)
    end
    st.collection !== nothing &&
        throw(ArgumentError("electromagnetic collection requires a collection checkpoint"))
    _validate_checkpoint_container(s, _EMPIC_CHECKPOINT_REQUIRED_FIELDS)
    _validate_checkpoint_grid(s, st.g)
    expected = _empic_checkpoint_integrator(st)
    s.integrator === expected ||
        throw(ArgumentError("checkpoint integrator $(s.integrator) ≠ $expected"))
    typeof(s.shape) === typeof(st.shape) ||
        throw(ArgumentError("checkpoint shape type $(typeof(s.shape)) ≠ $(typeof(st.shape))"))
    T = s.T
    for name in (:n0, :c, :mi)
        value = getproperty(s, name)
        value isa T || throw(ArgumentError("checkpoint $name type $(typeof(value)) ≠ $T"))
    end
    _require_finite_nonnegative_real("checkpoint n0", s.n0, T)
    _require_finite_positive_real("checkpoint c", s.c, T)
    _require_finite_positive_real("checkpoint mi", s.mi, T)
    s.relativistic isa Bool || throw(ArgumentError("checkpoint relativistic must be a Bool"))
    s.mobile isa Bool || throw(ArgumentError("checkpoint mobile must be a Bool"))
    s.mobile == st.mobile ||
        throw(ArgumentError("checkpoint ion mobility does not match destination"))
    s.n_sub isa Int && s.n_sub >= 1 ||
        throw(ArgumentError("checkpoint n_sub must be a positive Int"))
    _validate_checkpoint_time_state(s, T)
    s.last_sub_dt isa T ||
        throw(ArgumentError("checkpoint last_sub_dt type $(typeof(s.last_sub_dt)) ≠ $T"))
    isfinite(s.last_sub_dt) && zero(T) <= s.last_sub_dt <= s.last_dt ||
        throw(ArgumentError("checkpoint last_sub_dt must lie between zero and last_dt"))
    (s.step == 0 ? iszero(s.last_sub_dt) : s.last_sub_dt > zero(T)) || throw(
        ArgumentError("checkpoint last_sub_dt must be zero before stepping and positive afterward"),
    )
    _validate_empic_clock_phase(s.time, s.step, s.last_dt, s.last_sub_dt)
    dims = Val(s.D)
    electrons = _checkpoint_species(s.electrons, dims, T)
    _require_empic_electrons(electrons)
    _validate_checkpoint_finite(
        (electrons.x..., electrons.v..., electrons.weight),
        "checkpoint electrons",
    )
    s.relativistic && _require_subluminal_velocities(electrons, s.c, "checkpoint electrons")
    if s.mobile
        s.ions === nothing && throw(ArgumentError("mobile checkpoint requires ion particles"))
        ions = _checkpoint_species(s.ions, dims, T)
        _require_empic_ions(ions, s.mi)
        _validate_checkpoint_finite((ions.x..., ions.v..., ions.weight), "checkpoint ions")
        s.relativistic && _require_subluminal_velocities(ions, s.c, "checkpoint ions")
        _particle_sets_mightalias(electrons, ions) &&
            throw(ArgumentError("checkpoint electron and ion storage must be independent"))
    else
        s.ions === nothing ||
            throw(ArgumentError("immobile checkpoint cannot contain ion particles"))
    end
    _validate_checkpoint_fields(s.fields, _empic_checkpoint_fields(st))
    for name in keys(_empic_checkpoint_fields(st))
        a = getproperty(s.fields, name)
        _validate_checkpoint_finite(a isa Tuple ? a : (a,), "electromagnetic checkpoint fields")
    end
    _validate_checkpoint_configuration(s, st, s.shape)
    return nothing
end

_hall_checkpoint_fields(st::HallMHDState) = _hybrid_field_state(st.fields)

function _checkpoint_state(st::HallMHDState{D,T}) where {D,T}
    return (
        integrator = :hall_mhd,
        D = D,
        T = T,
        ncell = st.g.n,
        L = st.g.L,
        model = st.model,
        fields = _hall_checkpoint_fields(st),
        # Ohm's law leaves inactive lapJ components intact when ηH is zero;
        # a later Hall step copies them from stage into the public fields.
        stage_lapJ = st.stage.lapJ,
        floor_count = st.fields.floor_count[],
        time = st.time[],
        step = st.step[],
    )
end

function _validate_checkpoint_state(@nospecialize(s), st::HallMHDState{D,T}) where {D,T}
    _validate_checkpoint_container(s, _HALL_CHECKPOINT_REQUIRED_FIELDS)
    _validate_checkpoint_grid(s, st.g)
    s.integrator === :hall_mhd ||
        throw(ArgumentError("checkpoint integrator $(s.integrator) ≠ hall_mhd"))
    typeof(s.model) === typeof(st.model) ||
        throw(ArgumentError("checkpoint model type $(typeof(s.model)) ≠ $(typeof(st.model))"))
    # Reuse the model's numeric contract without replacing its closure object.
    HallMHDModel(
        s.model.closure;
        Ti = s.model.Ti,
        η = s.model.η,
        ηH = s.model.ηH,
        nfloor = s.model.nfloor,
    )
    _validate_checkpoint_clock_state(s, T)
    s.floor_count isa Int && 0 <= s.floor_count <= length(st.fields.n) ||
        throw(ArgumentError("checkpoint floor_count must be an Int within the grid cell count"))
    _validate_checkpoint_fields(s.fields, _hall_checkpoint_fields(st))
    _validate_checkpoint_field_components(:stage_lapJ, s.stage_lapJ, st.stage.lapJ)
    _validate_checkpoint_configuration(s, st, s.model)
    return nothing
end

function _restore_checkpoint_state!(st::HallMHDState, @nospecialize(s))
    _validate_checkpoint_state(s, st)
    st.model = s.model
    _restore_checkpoint_fields!(_hall_checkpoint_fields(st), s.fields)
    foreach(copyto!, st.stage.lapJ, s.stage_lapJ)
    st.fields.floor_count[] = s.floor_count
    st.time[] = s.time
    st.step[] = s.step
    return st
end

# Scalar PIC does not have a collection owner to check the destination.
# A resize of a particle leaf can otherwise resize a field or a gather buffer
# before the field copy. Include the scratch of the next step as well.
_scalar_pic_buffers(st::Electrostatic1D) = (st.ne, st.E, st.Ep)
_scalar_pic_buffers(st::ElectrostaticPIC) = (st.ne, st.E..., st.Ep...)
_scalar_pic_buffers(st::_ElectromagneticCheckpointStepper) =
    (_empic_transaction_fields(st)..., _empic_electron_gathers(st)..., _empic_ion_gathers(st)...)

function _check_scalar_pic_storage(st, electrons, ions = nothing)
    g = st.g
    arrays = AbstractArray[
        _scalar_pic_buffers(st)...,
        g.cbuf,
        g.tbuf,
        g.abuf,
        g.sbuf,
        g.kfull...,
        g.kvec...,
        g.ik...,
        g.midx...,
    ]
    if st isa _ElectromagneticCheckpointStepper && st.transaction !== nothing
        saved = st.transaction
        append!(arrays, saved.fields)
        append!(arrays, saved.electron_gathers)
        append!(arrays, saved.ion_gathers)
        append!(arrays, saved.fft)
        for ps in (saved.electrons, saved.ions)
            ps === nothing || append!(arrays, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
        end
    end
    for ps in (electrons, ions)
        ps === nothing || append!(arrays, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    _particle_arrays_overlap(arrays) &&
        throw(ArgumentError("checkpoint particles, fields and solver storage must not alias"))
    return nothing
end

# Restoring particles can resize their vectors before the field and recoil
# copies. A link into a gather, a rollback buffer or the Fourier grid would
# instead corrupt the next step. Check both writers and destinations.
function _check_hybrid_checkpoint_storage(st, particles)
    g = st.g
    arrays = AbstractArray[
        _implicit_hybrid_field_arrays(st.fields)...,
        st.fn,
        st.fui...,
        st.Escr...,
        st.Ep...,
        st.Bp...,
        st.vpred...,
        st.xmid...,
        st.work,
        g.cbuf,
        g.tbuf,
        g.abuf,
        g.sbuf,
        g.kfull...,
        g.kvec...,
        g.ik...,
        g.midx...,
    ]
    if st isa CAMCLStepper
        append!(arrays, (st.Blead..., st.Blag..., st.Bout..., st.rhs...))
    else
        append!(arrays, (st.k1..., st.k2..., st.k3..., st.k4..., st.Btmp...))
        w = st.pressure_work
        if w !== nothing
            append!(arrays, _implicit_hybrid_field_arrays(w.saved))
            append!(arrays, (w.ue..., w.divue, w.kp..., w.ptmp, w.x0..., w.v0...))
            w.Eforce === nothing || append!(arrays, (w.Eforce..., w.saved_Eforce...))
            append!(arrays, _conduction_arrays(w.conduction))
        end
    end
    f = st.friction
    if f !== nothing
        append!(arrays, _friction_arrays(f))
        append!(arrays, Iterators.flatten(f.saved))
        append!(arrays, (f.ratio, f.resistivity, f.saved_resistivity))
        f.saved_field === nothing || append!(arrays, f.saved_field)
        v = f.viscosity
        v === nothing || append!(arrays, (v.slopes..., v.stress..., v.work, v.heat))
    end
    for ps in _pressure_populations(particles)
        append!(arrays, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    _particle_arrays_overlap(arrays) &&
        throw(ArgumentError("checkpoint particles, fields and solver storage must not alias"))
    return nothing
end

function _validate_checkpoint_destination(ps::ParticleSet, N::Int)
    _particle_components_mightalias(ps) &&
        throw(ArgumentError("checkpoint destination particle components must not alias"))
    return _require_particle_resize_support(ps, N, "checkpoint")
end

function _restore_checkpoint_particles!(ps::ParticleSet{D}, @nospecialize(s)) where {D}
    N = length(s.weight)
    for d = 1:D
        length(ps.x[d]) == N || resize!(ps.x[d], N)
        copyto!(ps.x[d], s.x[d])
    end
    for c = 1:3
        length(ps.v[c]) == N || resize!(ps.v[c], N)
        copyto!(ps.v[c], s.v[c])
    end
    length(ps.weight) == N || resize!(ps.weight, N)
    copyto!(ps.weight, s.weight)
    length(ps.id) == N || resize!(ps.id, N)
    copyto!(ps.id, s.id)
    length(ps.tag) == N || resize!(ps.tag, N)
    copyto!(ps.tag, s.tag)
    ps.q = s.q
    ps.m = s.m
    return ps
end

function _validate_hybrid_checkpoint_restore(
    st::_HybridCheckpointStepper{D,T},
    ps::ParticleSet{D,T},
    @nospecialize(s),
) where {D,T}
    _validate_checkpoint_state(s, st)
    haskey(s, :particle_layout) &&
        throw(ArgumentError("collection checkpoint requires a species collection destination"))
    N = length(s.weight)
    _validate_checkpoint_destination(ps, N)
    _evolves_pressure(st.model.closure) && _validate_pressure_storage(st, ps)
    _check_hybrid_checkpoint_storage(st, ps)
    _require_thermal_checkpoint_particle_stores(ps, st.model.closure)
    return N
end

function _validate_hybrid_checkpoint_restore(
    st::_HybridCheckpointStepper{D,T},
    species::AbstractVector{<:ParticleSet},
    @nospecialize(s),
) where {D,T}
    _validate_checkpoint_state(s, st)
    haskey(s, :particle_layout) ||
        throw(ArgumentError("species collection destination requires a collection checkpoint"))
    species isa AbstractVector{<:ParticleSet{D,T}} ||
        throw(ArgumentError("destination species must match the stepper dimension and precision"))
    length(species) == length(s.species) ||
        throw(ArgumentError("checkpoint population count does not match destination"))
    _require_independent_hybrid_species(species)
    total = 0
    for (ps, record) in zip(species, s.species)
        count = length(record.weight)
        _validate_checkpoint_destination(ps, count)
        _require_thermal_checkpoint_particle_stores(ps, st.model.closure)
        total += count # Saved populations have already passed the total-count overflow check.
    end
    _evolves_pressure(st.model.closure) && _validate_pressure_storage(st, species)
    _check_hybrid_checkpoint_storage(st, species)
    return total
end

function _restore_validated_hybrid_checkpoint!(st, ps::ParticleSet, @nospecialize(s), count::Int)
    s = _evolving_pressure_checkpoint_copy(s, st.model.closure)
    _resize_hybrid_particle_workspaces!(st, count)
    _restore_checkpoint_particles!(ps, s)
    _restore_hybrid_checkpoint_fields!(st, s)
    return _restore_checkpoint_friction!(st, ps, s)
end

_require_thermal_checkpoint_particle_stores(ps, ::ElectronClosure) = nothing
_require_thermal_checkpoint_particle_stores(ps, ::EvolvingCGLElectrons) =
    _require_particle_ordinary_stores(ps, "gyrotropic checkpoint restore")
_require_thermal_checkpoint_particle_stores(ps, ::_FaceFluxTransportClosure) =
    _require_particle_ordinary_stores(ps, "face conduction checkpoint restore")

function _restore_validated_hybrid_checkpoint!(
    st,
    species::AbstractVector,
    @nospecialize(s),
    count::Int,
)
    s = _evolving_pressure_checkpoint_copy(s, st.model.closure)
    _resize_hybrid_particle_workspaces!(st, count)
    for (ps, record) in zip(species, s.species)
        _restore_checkpoint_particles!(ps, record)
    end
    _restore_hybrid_checkpoint_fields!(st, s)
    return _restore_checkpoint_friction!(st, species, s)
end

function _restore_checkpoint_friction!(st, ps, @nospecialize(s))
    _prepare_friction!(st, ps; replace = true)
    w = st.friction
    w === nothing && return st
    foreach((a, b) -> foreach(copyto!, a, b), w.recoil, s.friction)
    copyto!(st.fields.n, s.friction_density)
    isempty(w.resistivity) || copyto!(w.resistivity, s.resistivity)
    _restore_friction_field!(w, get(s, :friction_field, nothing))
    current = get(s, :friction_current, nothing)
    current === nothing || foreach(copyto!, st.fields.J, current)
    return st
end

function _restore_checkpoint_state!(
    st::_HybridCheckpointStepper{D,T},
    ps::ParticleSet{D,T},
    @nospecialize(s),
) where {D,T}
    count = _validate_hybrid_checkpoint_restore(st, ps, s)
    return _restore_validated_hybrid_checkpoint!(st, ps, s, count)
end

function _restore_checkpoint_state!(
    st::_HybridCheckpointStepper,
    species::AbstractVector{<:ParticleSet},
    @nospecialize(s),
)
    count = _validate_hybrid_checkpoint_restore(st, species, s)
    return _restore_validated_hybrid_checkpoint!(st, species, s, count)
end

function _restore_hybrid_checkpoint_fields!(st::_HybridCheckpointStepper, @nospecialize(s))
    st.model = s.model
    st.shape = s.shape
    for c = 1:3
        copyto!(st.fields.B[c], s.B[c])
        copyto!(st.fields.E[c], s.E[c])
    end
    for (name, current) in pairs(_checkpoint_current(st.model, st.fields))
        foreach(copyto!, current, getproperty(s, name))
    end
    _evolves_pressure(st.model.closure) && copyto!(st.fields.pe, s.pe)
    _restore_transport_checkpoint_force!(st, s, st.model.closure)
    _restore_checkpoint_gyrotropic!(st, s, st.model.closure)
    _restore_face_checkpoint_history!(st, s)
    st.time[] = s.time
    st.step[] = s.step
    st.last_dt[] = s.last_dt
    if st isa CAMCLStepper
        for (destination, saved) in ((st.Blead, s.Blead), (st.Blag, s.Blag), (st.Bout, s.Bout)),
            c = 1:3

            copyto!(destination[c], saved[c])
        end
        st.cl_h[] = s.cl_h
        st.cl_live[] = s.cl_live
    end
    return st
end

function _resize_empic_checkpoint_workspaces!(st::EMPIC1D, ne, ni)
    _ensure_electron_buffers!(st, ne)
    _ensure_ion_buffers!(st, ni)
    return nothing
end

function _resize_empic_checkpoint_workspaces!(st::EMPIC, ne, ni)
    _ensure_empic_electron_buffers!(st, ne)
    _ensure_empic_ion_buffers!(st, ni)
    return nothing
end

_restore_checkpoint_state!(
    st::_ElectromagneticCheckpointStepper,
    electrons::ParticleSet,
    @nospecialize(s),
) = _restore_checkpoint_state!(st, electrons, nothing, s)

function _restore_checkpoint_state!(
    st::_ElectromagneticCheckpointStepper,
    electrons::ParticleSet,
    ions::Union{Nothing,ParticleSet},
    @nospecialize(s),
)
    _require_scalar_empic(st)
    _validate_checkpoint_state(s, st)
    D, T = s.D, s.T
    electrons isa ParticleSet{D,T} || throw(
        ArgumentError("checkpoint electrons do not match destination dimension and precision"),
    )
    if ions === nothing
        s.mobile && throw(
            ArgumentError(
                "mobile checkpoint requires destination ions of matching dimension and precision",
            ),
        )
    else
        s.mobile || throw(ArgumentError("immobile checkpoint does not restore ion particles"))
        ions isa ParticleSet{D,T} || throw(
            ArgumentError(
                "mobile checkpoint requires destination ions of matching dimension and precision",
            ),
        )
        _particle_sets_mightalias(electrons, ions) &&
            throw(ArgumentError("destination electron and ion storage must be independent"))
    end
    ne = length(s.electrons.weight)
    ni = ions === nothing ? 0 : length(s.ions.weight)
    _validate_checkpoint_destination(electrons, ne)
    ions === nothing || _validate_checkpoint_destination(ions, ni)
    _check_scalar_pic_storage(st, electrons, ions)
    _resize_empic_checkpoint_workspaces!(st, ne, ni)
    for name in (:n0, :c, :shape, :relativistic, :mi, :n_sub)
        setproperty!(st, name, getproperty(s, name))
    end
    _restore_checkpoint_particles!(electrons, s.electrons)
    ions === nothing || _restore_checkpoint_particles!(ions, s.ions)
    _restore_checkpoint_fields!(_empic_checkpoint_fields(st), s.fields)
    st.time[] = s.time
    st.step[] = s.step
    st.last_dt[] = s.last_dt
    st.last_sub_dt[] = s.last_sub_dt
    return st
end

function _restore_checkpoint_state!(
    st::_ElectrostaticCheckpointStepper,
    ps::ParticleSet{D,T},
    @nospecialize(s),
) where {D,T}
    _validate_checkpoint_state(s, st)
    s.D == D && s.T === T || throw(
        ArgumentError("checkpoint particles do not match destination dimension and precision"),
    )
    N = length(s.weight)
    _validate_checkpoint_destination(ps, N)
    _check_scalar_pic_storage(st, ps)
    _resize_espic_particle_workspaces!(st, N)
    _restore_checkpoint_particles!(ps, s)
    copyto!(st.ne, s.ne)
    if st isa Electrostatic1D
        copyto!(st.E, s.E)
    else
        for c = 1:3
            copyto!(st.E[c], s.E[c])
        end
    end
    st.primed[] = s.primed
    st.last_dt[] = s.last_dt
    return st
end

"""
    save_checkpoint(path, model) -> path
    save_checkpoint(path, model, particles) -> path
    save_checkpoint(path, model, electrons, ions) -> path

Write the complete state of a run to the file `path`. After [`load_checkpoint!`](@ref) the run
continues with the same bits.

Pass the particles as in the steps of the model: one [`ParticleSet`](@ref), the vector of the
populations, or electrons and ions, where `ions` is `nothing` unless they move. A model that owns
its particles and a model without particles take none.

The record holds the configuration of the model, its fields, the particles with their IDs and
tags, the clock and the last time step. It also holds what an integrator carries from one step to
the next, such as the field copies and the subcycle phase of [`CAMCLStepper`](@ref), the current
Laplacian of [`HallMHDState`](@ref), the accumulated work and entropy of a heat-flux limiter, or
the random numbers of collisions. The guide of each model in `docs` describes its record and the
version of its schema.

The state is checked before anything is written. Particle arrays must not share memory. The
configuration must not refer to an array that the run changes, because the file would then hold
a separate copy of it. An array type of another package must therefore define `parent` and
`Base.mightalias`.

`Serialization` ties the file to the types of this package. Restore it with the version that wrote
it, unless the guide of the model names older schemas that can still be read.

The new contents are written to a temporary file in the same directory, which then replaces
`path`, so a failure leaves the old file as it was. An existing file keeps its permissions and a new
one gets 0600. A symbolic link is followed, while other hard links keep the old contents. No other
process may change the directory meanwhile, and a crash of the operating system can still lose the
file.
"""
function save_checkpoint(path::AbstractString, st::_CheckpointStepper, ps::ParticleSet)
    return _save_checkpoint(path, st, _checkpoint_state(st, ps))
end

function save_checkpoint(path::AbstractString, st::HallMHDState)
    return _save_checkpoint(path, st, _checkpoint_state(st))
end

function save_checkpoint(
    path::AbstractString,
    st::Union{_HybridCheckpointStepper,ElectrostaticPIC,EMPIC,EMPIC1D},
    species::AbstractVector{<:ParticleSet},
)
    return _save_checkpoint(path, st, _collection_checkpoint_source(st, species))
end

function save_checkpoint(
    path::AbstractString,
    st::_ElectromagneticCheckpointStepper,
    electrons::ParticleSet,
    ions::Union{Nothing,ParticleSet},
)
    return _save_checkpoint(path, st, _checkpoint_state(st, electrons, ions))
end

function _validate_checkpoint_state(
    saved,
    st::Union{MetalMaxwellVacuum,MetalYeeEMStepper,MetalHybridStepper},
)
    throw(ArgumentError("checkpoint validation requires a resident Metal implementation"))
end

_collection_checkpoint_source(st, species) = _checkpoint_state(st, species)

function _checked_checkpoint_state(@nospecialize(st), @nospecialize(state))
    _validate_checkpoint_state(state, st)
    return state
end

function _save_checkpoint(path::AbstractString, @nospecialize(st), @nospecialize(state))
    _atomic_serialize(path, _checked_checkpoint_state(st, state))
    return path
end

"""
    load_checkpoint!(model, path) -> model
    load_checkpoint!(model, particles, path) -> model
    load_checkpoint!(model, electrons, ions, path) -> model

Restore a file of [`save_checkpoint`](@ref) in place. Further steps give the same bits as those of
the original run. Do not call `init!` after loading, because it resets the clock.

Build `model` like the saved one, with the same type, grid, number format and shape function, and
pass the same number of populations. What a model fixes when it is built must agree with the file,
for example its background density or its walls. The saved parameters, fields and particles then
replace the present ones. Particle arrays are resized. An array that cannot be resized must
already have the saved length.

The whole record is checked before the first array changes, so a refused file leaves the model and
the particles as they were.
"""
function load_checkpoint!(st::_CheckpointStepper, ps::ParticleSet, path::AbstractString)
    return _restore_checkpoint_state!(st, ps, deserialize(path))
end

"""
    load_archive!(model, particles..., path)

Verify the checksum of a file of [`archive_run`](@ref). Then restore the model and its particles
like [`load_checkpoint!`](@ref).
"""
load_archive!(st::_CheckpointStepper, ps::ParticleSet, path::AbstractString) =
    _restore_checkpoint_state!(st, ps, load_run(path).state)

load_archive!(st::HallMHDState, path::AbstractString) =
    _restore_checkpoint_state!(st, load_run(path).state)

load_archive!(
    st::Union{_HybridCheckpointStepper,ElectrostaticPIC},
    species::AbstractVector{<:ParticleSet},
    path::AbstractString,
) = _restore_checkpoint_state!(st, species, load_run(path).state)

load_archive!(
    st::_ElectromagneticCheckpointStepper,
    electrons::ParticleSet,
    ions::Union{Nothing,ParticleSet},
    path::AbstractString,
) = _restore_checkpoint_state!(st, electrons, ions, load_run(path).state)

function load_checkpoint!(st::HallMHDState, path::AbstractString)
    return _restore_checkpoint_state!(st, deserialize(path))
end

function load_checkpoint!(
    st::Union{_HybridCheckpointStepper,ElectrostaticPIC,EMPIC,EMPIC1D},
    species::AbstractVector{<:ParticleSet},
    path::AbstractString,
)
    return _restore_checkpoint_state!(st, species, deserialize(path))
end

function load_checkpoint!(
    st::_ElectromagneticCheckpointStepper,
    electrons::ParticleSet,
    ions::Union{Nothing,ParticleSet},
    path::AbstractString,
)
    return _restore_checkpoint_state!(st, electrons, ions, deserialize(path))
end


const _ESPIC_COLLECTION_CHECKPOINT_FIELDS = (
    :integrator,
    :D,
    :T,
    :ncell,
    :L,
    :n0,
    :particle_layout,
    :schema_version,
    :neutrality,
    :charge_rtol,
    :species,
    :E,
    :ne,
    :primed,
    :last_dt,
    :initialized,
)

function _validate_espic_offsets(s, L::NTuple{D}) where {D}
    offsets = s.offsets
    offsets isa Vector{Vector{NTuple{D,Float64}}} && axes(offsets) == axes(s.species) ||
        throw(ArgumentError("invalid electrostatic checkpoint offset populations"))
    for (i, ps) in enumerate(s.species)
        isassigned(offsets, i) && axes(offsets[i]) == axes(ps.id) ||
            throw(ArgumentError("invalid electrostatic checkpoint offset count"))
        for p in eachindex(ps.id), d = 1:D
            δ = offsets[i][p][d]
            iszero(δ) && continue
            x = ps.x[d][p]
            origin = iszero(x) && δ < 0 ? L[d] : x
            neighbor = δ < 0 ? prevfloat(origin) : nextfloat(origin)
            gap = abs(Float64(neighbor) - Float64(origin))
            inside = 2abs(δ) < gap || (2abs(δ) == gap && iseven(reinterpret(UInt32, origin)))
            s.primed && isfinite(δ) && 0 <= x < L[d] && inside ||
                throw(ArgumentError("invalid electrostatic checkpoint rounding remainder"))
        end
    end
    return nothing
end

function _espic_checkpoint_offsets(history::_ESPICCoordinates{D}, species) where {D}
    return Vector{NTuple{D,Float64}}[
        [_espic_offset(history, i, ps, p) for p in eachindex(ps.id)] for
        (i, ps) in enumerate(species)
    ]
end

function _espic_load_offsets(::_ESPICCoordinates{D}, s) where {D}
    return Vector{_ESPICDriftPoint{D}}[
        [_ESPICDriftPoint(ps.id[p], map(x -> x[p], ps.x), row[p]) for p in eachindex(row)] for
        (ps, row) in zip(s.species, s.offsets)
    ]
end

function _validate_espic_collection_checkpoint(
    @nospecialize(s),
    st::ElectrostaticPIC{D,T},
) where {D,T}
    _validate_checkpoint_container(s, _ESPIC_COLLECTION_CHECKPOINT_FIELDS)
    _validate_espic_checkpoint_shape(s, st)
    _validate_checkpoint_grid(s, st.g)
    s.integrator === :espic_collection && s.particle_layout === :collection ||
        throw(ArgumentError("unsupported electrostatic collection checkpoint"))
    work = _espic_collection(st)
    s.n0 isa T && isequal(s.n0, st.n0) ||
        throw(ArgumentError("checkpoint background_charge does not match destination"))
    s.neutrality === work.neutrality ||
        throw(ArgumentError("checkpoint neutrality policy does not match destination"))
    s.charge_rtol isa T && isequal(s.charge_rtol, work.charge_rtol) ||
        throw(ArgumentError("checkpoint charge_rtol does not match destination"))
    _validate_espic_checkpoint_phase(s, T)
    s.initialized isa Bool || throw(ArgumentError("checkpoint initialized must be a Bool"))
    s.primed && !s.initialized && throw(ArgumentError("primed checkpoint must be initialized"))
    _espic_validate_species(st, _checkpoint_populations(s.species, Val(D), T))
    work.coordinates === nothing || _validate_espic_offsets(s, st.g.L)
    _validate_checkpoint_array(:ne, s.ne, st.ne)
    _validate_checkpoint_field_components(:E, s.E, st.E)
    all(a -> all(isfinite, a), (s.ne, s.E...)) ||
        throw(ArgumentError("checkpoint electrostatic fields must be finite"))
    return nothing
end

function _checkpoint_state(
    st::ElectrostaticPIC{D,T},
    species::AbstractVector{<:ParticleSet},
) where {D,T}
    work = _espic_collection(st)
    work.initialized[] && _espic_require_bound_species(work, species)
    record = (
        integrator = :espic_collection,
        D = D,
        T = T,
        ncell = st.g.n,
        L = st.g.L,
        n0 = st.n0,
        particle_layout = :collection,
        schema_version = _espic_collection_schema(st),
        neutrality = work.neutrality,
        charge_rtol = work.charge_rtol,
        species = [_checkpoint_particle_state(ps) for ps in species],
        E = st.E,
        ne = st.ne,
        primed = st.primed[],
        last_dt = st.last_dt[],
        initialized = work.initialized[],
    )
    if work.coordinates !== nothing
        offsets = _espic_checkpoint_offsets(work.coordinates, species)
        return (; record..., shape = st.shape, particle_coordinates = :compensated, offsets)
    end
    return merge(record, _espic_shape_fields(st.shape))
end

function _restore_checkpoint_state!(
    st::ElectrostaticPIC{D,T},
    species::AbstractVector{<:ParticleSet},
    @nospecialize(s),
) where {D,T}
    work = _espic_collection(st)
    _validate_checkpoint_state(s, st)
    species isa AbstractVector{<:ParticleSet{D,T}} ||
        throw(ArgumentError("destination species must match grid dimension and precision"))
    length(species) == length(s.species) ||
        throw(ArgumentError("checkpoint population count does not match destination"))
    # The record replaces the particles, so only their storage must be valid.
    _espic_validate_owner_types(work, species)
    _espic_validate_storage(st, species)
    history = work.coordinates
    offsets = history === nothing ? nothing : _espic_load_offsets(history, s)
    for (ps, record) in zip(species, s.species)
        _require_particle_resize_support(ps, length(record.weight), "checkpoint")
    end
    for (ps, record) in zip(species, s.species)
        _restore_checkpoint_particles!(ps, record)
    end
    copyto!(st.ne, s.ne)
    foreach(copyto!, st.E, s.E)
    empty!(work.owners)
    append!(work.owners, species)
    if history !== nothing
        history.accepted = offsets
        empty!(history.proposed)
    end
    work.initialized[] = s.initialized
    st.primed[] = s.primed
    st.last_dt[] = s.last_dt
    return st
end
