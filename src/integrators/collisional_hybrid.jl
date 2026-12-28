# First-order composition of the canonical hybrid and local-Coulomb owners.

include("collisional_hybrid_intervals.jl")

_hybrid_two_sided(split) =
    split === :coulomb_field_coulomb ||
    split === :coulomb_boris_coulomb ||
    split === :coulomb_joined_boris_coulomb

# An initial synchronized velocity needs no backward prime. The joined
# variant returns to the carried map only once a preceding interval exists.
_hybrid_integer_opening(split, first_step) =
    split === :coulomb_boris_coulomb || (first_step && split === :coulomb_joined_boris_coulomb)
_hybrid_direct_kick(st, step) =
    _hybrid_integer_opening(st.split, step == 1) && _collisional_active(st.coulomb_log)

const _CollisionalPopulation{D,T} =
    ParticleSet{D,T,Vector{T},Vector{T},Vector{T},Vector{UInt64},Vector{UInt32}}

mutable struct _CollisionalTransaction{D,T,R,F}
    fields::HybridFields{D,T}
    Eforce::F
    x::NTuple{D,Vector{T}}
    v::NTuple{3,Vector{T}}
    rng::R
    clock::Tuple{T,Int,T}
    # The hybrid step inside this one keeps the friction that the opening collisions have
    # changed. These copies belong to the state before them.
    recoil::Vector{NTuple{3,Array{T,D}}}
    resistivity::Array{T,D}
    friction_field::Union{Nothing,NTuple{3,Array{T,D}}}
end

"""
    CollisionalHybridStepper(inner::HybridStepper, species::AbstractVector;
        dt, rng, coulomb_log, epsilon0, weight_to_number, u_floor=1e-3,
        angle_law=:takizuka_abe, electron_ion=nothing, variable_intervals=false,
        split=:field_then_coulomb)

First-order CPU composition of [`HybridStepper`](@ref) with cell-local
[`collide_coulomb!`](@ref). Each nonzero `step!(stepper, species, dt)` pushes the
particles and advances B to `t+dt`, scatters the velocities for the interval `dt`
at the new positions (velocities stay at the half level `t+dt/2`), and then forms
the integer-time moments and carried E from the scattered velocities. The result
equals `step!(inner, ...)`, `collide_coulomb!(..., dt; ...)` and a recomputation
of the moments, Ohm's law and carried E, without forming E twice. Opt-in
`electron_ion=ElectronIonThermalExchange(...)` then exchanges stored electron
pressure and ion thermal energy before that recomputation. The source duration
is the accepted field interval. Its input velocities are carried at that
interval's midpoint. Call `init!` before active stepping.

Supports Float32/Float64, D=1:3, standard Vector particle storage, positive ions,
NGP/CIC/TSC/PCS, ideal massless `IsothermalElectrons`, `EvolvingElectrons` or `CGLElectrons`, and
`TransportElectrons`, `ConductingElectrons`, `FieldAlignedConductingElectrons` or
`FluxLimitedConductingElectrons`, `FieldAlignedFluxLimitedConductingElectrons` or
`FieldAlignedSpitzerConductingElectrons`
with constant `η ≥ 0`, `ηH ≥ 0`
and `de2 = 0`. Conduction retains its original-quotient numerical policy and guard.
With stored pressure, initialize `inner.fields.pe` before `init!`; the field
substep evolves pressure and the ion-ion collision substep leaves it unchanged.
CGL keeps its algebraic global invariants and recomputes the full pressure-tensor
force at each trial-B stage. Its `pe` is scratch; no electron heat reservoir or
scalar thermal exchange is admitted. Full anisotropic fields are rolled back and
persisted under CGL schema 4. The existing force floor and raw-B energy limits
remain; this composition adds no global conservation or stability theorem.
Thermal exchange requires grid γ=T(5/3) and actual ne≥nfloor. NGP keeps its
simultaneous nodal star; CIC/TSC/PCS use ordered positive frame/node overlap edges;
it omits drag and finite electron momentum. Ohmic/hyperresistive heating and
conduction occur only in the field stages. Transport rolls back its independently
carried ion force as well as the full E. The ordered populations,
counts, charges, masses and model are fixed. By default every nonzero
duration must equal the bound `dt`. With `variable_intervals=true`, positive
durations can change and the last accepted duration joins the canonical
staggered field kick. This option records exact source intervals for restart.
`dt = 0` leaves the state and random stream intact. With both sources inactive
the physical evolution reproduces plain `HybridStepper` stepping exactly.

`split=:coulomb_field_coulomb` (requires `variable_intervals=true` and
`electron_ion=nothing`) instead applies `h/2` of Coulomb scattering on each
side of the field step, in integer-time velocities. Before the push, the
carried velocities are mapped to `t` by a Boris map of duration `p/2` (`p` the
previous accepted interval; none on the first step) in the stored E and B, and
scattered at the old positions. E is formed again from the scattered
velocities, and all markers are mapped back by `-p/2` in this new field. After
the field advance, a predictor E at `t+h` maps the new half-level velocities
forward by `h/2`. They are scattered at the new positions and mapped back in
the same way before the canonical carried-E formation. If no velocity changes
in a half, all markers keep their carried bits. Exact receipts are read
with `HybridPlasmaPIC.collisional_hybrid_collision_work`. The split is a
method definition, not an order claim.

`split=:coulomb_boris_coulomb` has the same requirements and collision
halves. It uses the scattered velocity at `t` directly in a forward Boris
kick of duration `h/2`. The inverse map at the opening supplies the carried
work receipt only. This avoids an Euler prime at the first step and a
rotation across two intervals at later steps.

`split=:coulomb_joined_boris_coulomb` takes that forward Boris half kick
on the first accepted interval only. Subsequent intervals use the joined
kick of `:coulomb_field_coulomb`. All three two-sided policies reduce to
the plain hybrid update, including its initial prime, for zero logarithms.

The wrapper borrows the inner stepper exclusively and deep-copies an explicit
Xoshiro or MersenneTwister RNG. Independent wrappers need independent
inner steppers and populations.

A failed operation restores particle positions/velocities, every public field,
the clock, source ledger/report and RNG in place, so a retry draws the same numbers.
Private scratch (inner workspaces, collision bins) may change. Initialization
resets the physical clock but preserves the current RNG stream.
Checkpoint/restart retains the full advanced RNG state for the same Julia version
and environment; a seed alone is only provenance.
"""
mutable struct CollisionalHybridStepper{D,T,S,R,L,M,SH,G<:FourierGrid{D,T},F,X,W,H,P}
    const inner::S
    # Concrete, so the collision call dispatches statically and allocates nothing.
    const grid::G
    const species::Vector{_CollisionalPopulation{D,T}}
    const identities::Vector{Tuple{Int,T,T}}
    const model::M
    const shape::SH
    const dt::T
    const intervals::H
    const coulomb_log::L
    const log_binding::L
    const epsilon0::T
    const weight_to_number::T
    const u_floor::T
    const angle_law::Symbol
    const rng::R
    const workspace::CoulombCollisionWorkspace{T}
    const transaction::_CollisionalTransaction{D,T,R,F}
    const busy::Threads.Atomic{Bool}
    const electron_ion::X
    const thermal_work::W
    const split::Symbol
    # Carried-velocity scratch of the two-sided split; `nothing` for the Lie split.
    const phase_work::P
    thermal_report::Union{Nothing,NamedTuple}
    phase::Symbol
    source_time::T
    source_count::Int
    # Accepted two-sided receipts; all zero for the Lie split.
    last_initial_work::_CollisionalHybridWork
    last_endpoint_work::_CollisionalHybridWork
    cumulative_work::_CollisionalHybridWork
    # In-flight endpoint receipt, set by the source hook and cleared at every exit.
    pending_endpoint_work::Union{Nothing,_CollisionalHybridWork}
end

function _validate_collisional_model(inner::HybridStepper{D,T}) where {D,T}
    T <: Union{Float32,Float64} ||
        throw(ArgumentError("CollisionalHybridStepper requires Float32 or Float64"))
    model = inner.model
    model.closure isa _FaceFluxTransportClosure &&
        throw(ArgumentError("face flux-limited conduction requires a standalone HybridStepper"))
    model.closure isa
    Union{IsothermalElectrons,EvolvingElectrons,_ScalarTransportClosure,CGLElectrons} || throw(
        ArgumentError(
            "CollisionalHybridStepper requires isothermal, evolving-pressure, scalar-transport or CGL electrons",
        ),
    )
    if _transports_electrons(model.closure)
        iszero(model.de2) || throw(ArgumentError("collisional scalar transport requires de2 = 0"))
    else
        (iszero(model.η) && iszero(model.ηH) && iszero(model.de2)) ||
            throw(ArgumentError("ideal collisional electrons require η = ηH = de2 = 0"))
    end
    if model.closure isa IsothermalElectrons
        _require_finite_nonnegative_real("Te", model.closure.Te, T)
    elseif model.closure isa CGLElectrons
        _validate_collisional_cgl_coefficients(model.closure)
    else
        _validate_evolving_model(model, T)
    end
    _require_finite_positive_real("nfloor", model.nfloor, T)
    inner.shape isa Union{NGP,CIC,TSC,PCS} ||
        throw(ArgumentError("CollisionalHybridStepper requires NGP, CIC, TSC or PCS"))
    return nothing
end

_collisional_closure_values(c::IsothermalElectrons) = (c.Te,)
_collisional_closure_values(c::Union{EvolvingElectrons,TransportElectrons}) = (c.γ,)
_collisional_closure_values(c::ConductingElectrons) = (c.γ, c.κ)
_collisional_closure_values(c::FieldAlignedConductingElectrons) =
    (c.γ, c.κ_parallel, c.κ_perpendicular)
_collisional_closure_values(c::FluxLimitedConductingElectrons) =
    (c.γ, c.κ, c.electron_mass, c.α, c.conductivity, c.reference_temperature)
_collisional_closure_values(c::FieldAlignedFluxLimitedConductingElectrons) =
    (c.γ, c.κ_parallel, c.κ_perpendicular, c.electron_mass, c.α)
_collisional_closure_values(c::FieldAlignedSpitzerConductingElectrons) =
    (c.γ, c.κ_parallel, c.κ_perpendicular, c.electron_mass, c.α, c.reference_temperature)
_collisional_closure_values(c::CGLElectrons) = (c.Cperp, c.Cpar)

function _validate_collisional_cgl_coefficients(closure::CGLElectrons{C}) where {C}
    C in (Float16, Float32, Float64, BigFloat) ||
        throw(ArgumentError("collisional CGL requires standard floating invariant coefficients"))
    for coefficient in (closure.Cperp, closure.Cpar)
        isfinite(coefficient) && coefficient >= zero(C) ||
            throw(ArgumentError("collisional CGL invariants must be finite and nonnegative"))
    end
    return nothing
end

# Composite identity compares BigFloat backing storage, which changes on
# checkpoint copy. Bind the original scalar values instead of their addresses.
_collisional_coulomb(::HybridModel) = (0.0, 0.0)
_collisional_coulomb(model::CoulombHybridModel) = (model.resistivity, model.viscosity)
function _collisional_model_matches(a::_HybridModels, b::_HybridModels)
    return typeof(a) === typeof(b) && isequal(
        (
            a.η,
            a.ηH,
            a.nfloor,
            a.de2,
            _collisional_coulomb(a),
            _collisional_closure_values(a.closure),
        ),
        (
            b.η,
            b.ηH,
            b.nfloor,
            b.de2,
            _collisional_coulomb(b),
            _collisional_closure_values(b.closure),
        ),
    )
end

function _validate_collisional_rng(rng::Random.Xoshiro)
    iszero(rng.s0 | rng.s1 | rng.s2 | rng.s3) &&
        throw(ArgumentError("Xoshiro must have a nonzero recurrence state"))
    return nothing
end

function _validate_collisional_rng(rng::Random.MersenneTwister)
    # Invoke the installed stdlib storage/cache contracts, without copying or
    # drawing. The temporary wrapper is unused; its arrays remain caller-owned.
    Random.DSFMT.DSFMT_state(rng.state.val)
    Random.MersenneTwister(
        rng.seed,
        rng.state,
        rng.vals,
        rng.ints,
        rng.idxF,
        rng.idxI,
        rng.adv,
        rng.adv_jump,
        rng.adv_vals,
        rng.adv_ints,
    )
    # mt_pop! consumes only the unexhausted [1,2) Float64 cache. Empty caches may
    # contain reset zeros; validating those as draws would reject valid seeds.
    for i = (rng.idxF+1):length(rng.vals)
        1.0 <= rng.vals[i] < 2.0 ||
            throw(ArgumentError("MersenneTwister has an invalid live Float64 cache"))
    end
    return nothing
end

_validate_collisional_rng(rng) =
    throw(ArgumentError("CollisionalHybridStepper requires Xoshiro or MersenneTwister"))

_collisional_rng_buffers(::Random.Xoshiro) = ()
_collisional_rng_buffers(rng::Random.MersenneTwister) = (rng.state.val, rng.vals, rng.ints)

function _validate_collisional_rng_pair(live, candidate, context::AbstractString)
    # Both stdlib owners validate fixed recurrence/cache sizes before any copy!.
    # copy!(MersenneTwister) shares seed metadata; draws never mutate that seed.
    _validate_collisional_rng(live)
    _validate_collisional_rng(candidate)
    live === candidate &&
        throw(ArgumentError("$context live and candidate RNGs must be independent"))
    # Mapping over the mixed buffer types keeps all nine comparisons allocation-free.
    a, b = _collisional_rng_buffers(live), _collisional_rng_buffers(candidate)
    any(map(u -> any(map(v -> _particle_arrays_mightalias(u, v), b)), a)) &&
        throw(ArgumentError("$context RNG recurrence and caches must be independent"))
    return nothing
end

# Stock metadata is read-only across draws; copy! may share it between streams.
_collisional_rng_metadata(::Random.Xoshiro) = ()
_collisional_rng_metadata(rng::Random.MersenneTwister) = (rng.seed, rng.adv_jump)

# Restore replaces stream values; only stock copy! destination storage is required.
_validate_collisional_rng_storage(::Random.Xoshiro) = nothing
function _validate_collisional_rng_storage(rng::Random.MersenneTwister)
    Random.DSFMT.DSFMT_state(rng.state.val)
    length(rng.vals) == Random.MT_CACHE_F && length(rng.ints) == (Random.MT_CACHE_I >> 4) ||
        throw(ArgumentError("MersenneTwister copy destination has invalid cache storage"))
    buffers = _collisional_rng_buffers(rng)
    for i in eachindex(buffers), j = 1:(i-1)
        _particle_arrays_mightalias(buffers[i], buffers[j]) &&
            throw(ArgumentError("MersenneTwister recurrence and cache buffers must be independent"))
    end
    return nothing
end

function _validate_collisional_populations(species, g::FourierGrid{D,T}) where {D,T}
    species isa AbstractVector{<:ParticleSet{D,T}} ||
        throw(ArgumentError("collisional populations must match grid dimension and precision"))
    for ps in species
        ps isa _CollisionalPopulation{D,T} ||
            throw(ArgumentError("collisional populations require standard Vector storage"))
    end
    return _validate_local_coulomb_species(species, g)
end

function CollisionalHybridStepper(
    inner::HybridStepper{D,T},
    species::AbstractVector;
    dt::Real,
    rng,
    coulomb_log,
    epsilon0::Real,
    weight_to_number::Real,
    u_floor::Real = 1e-3,
    angle_law::Symbol = :takizuka_abe,
    electron_ion = nothing,
    variable_intervals::Bool = false,
    split::Symbol = :field_then_coulomb,
) where {D,T}
    split === :field_then_coulomb ||
        _hybrid_two_sided(split) ||
        throw(ArgumentError("unsupported collisional hybrid split policy"))
    two_sided = _hybrid_two_sided(split)
    two_sided &&
        !variable_intervals &&
        throw(ArgumentError("two-sided collisional hybrid split requires variable_intervals=true"))
    two_sided &&
        electron_ion !== nothing &&
        throw(ArgumentError("two-sided collisional hybrid split excludes electron-ion exchange"))
    _validate_collisional_model(inner)
    _validate_collisional_populations(species, inner.g)
    # Charge, mass and total count are bound here; repeated calls check their
    # identity and delegate changing storage/values to the local collision guard.
    count = _validate_hybrid_species(species)
    (iszero(inner.time[]) && iszero(inner.step[]) && iszero(inner.last_dt[])) ||
        throw(ArgumentError("construct collisional stepping from an unadvanced inner stepper"))
    h = _require_finite_positive_real("collisional dt", dt, T)
    _require_resolved_dt("collisional reference dt", h, dt)
    intervals = if variable_intervals
        _collisional_interval_mode()
        _collisional_variable_intervals(T)
    else
        nothing
    end
    epsilon = _require_finite_positive_real("epsilon0", epsilon0, T)
    number_scale = _require_finite_positive_real("weight_to_number", weight_to_number, T)
    uf = _require_finite_positive_real("u_floor", u_floor, T)
    _coulomb_angle_law(angle_law)
    _validate_coulomb_logs(coulomb_log, length(species), T)
    logs = coulomb_log isa Real ? T(coulomb_log) : Matrix{T}(coulomb_log)
    thermal = _bind_electron_ion(electron_ion, inner, species)
    _validate_collisional_rng(rng)
    _validate_checkpoint_configuration((;), inner, (rng,))
    owned_rng = deepcopy(rng)
    populations = Vector{_CollisionalPopulation{D,T}}(species)
    transaction = _CollisionalTransaction(
        HybridFields{D,T}(inner.g.n; anisotropic = is_anisotropic(inner.model.closure)),
        _transport_force_storage(inner.g, inner.model.closure),
        ntuple(_ -> zeros(T, count), D),
        ntuple(_ -> zeros(T, count), 3),
        deepcopy(owned_rng),
        (zero(T), 0, zero(T)),
        NTuple{3,Array{T,D}}[],
        zeros(T, ntuple(_ -> 0, D)),
        nothing,
    )
    phase_work = two_sided ? ntuple(_ -> zeros(T, count), 3) : nothing
    st = CollisionalHybridStepper(
        inner,
        inner.g,
        populations,
        [(nparticles(ps), ps.q, ps.m) for ps in populations],
        deepcopy(inner.model),
        inner.shape,
        h,
        intervals,
        logs,
        copy(logs),
        epsilon,
        number_scale,
        uf,
        angle_law,
        owned_rng,
        CoulombCollisionWorkspace(populations, inner.g),
        transaction,
        Threads.Atomic{Bool}(false),
        thermal,
        _electron_ion_work(thermal, inner, populations),
        split,
        phase_work,
        nothing,
        :uninitialized,
        zero(T),
        0,
        _zero_collisional_hybrid_work(),
        _zero_collisional_hybrid_work(),
        _zero_collisional_hybrid_work(),
        nothing,
    )
    _validate_collisional_fields(st)
    _validate_electron_ion_binding(st)
    return st
end

# Flatten the statically known public-field groups without a boxed iterator or
# temporary Vector. All leaves have the same Array{T,D} type, including empties.
@inline _collisional_field_arrays(array::Array) = (array,)
@inline _collisional_field_arrays(::Tuple{}) = ()
@inline _collisional_field_arrays(groups::Tuple) =
    (_collisional_field_arrays(first(groups))..., _collisional_field_arrays(Base.tail(groups))...)

function _validate_collisional_fields(st::CollisionalHybridStepper)
    f, saved = st.inner.fields, st.transaction.fields
    arrays = _collisional_field_arrays(values(_hybrid_field_state(f)))
    references = _collisional_field_arrays(values(_hybrid_field_state(saved)))
    for i in eachindex(arrays)
        size(arrays[i]) == size(references[i]) ||
            throw(DimensionMismatch("collisional field dimensions must match the grid"))
        _require_all_finite("collisional field", arrays[i], "composition")
    end
    for i in eachindex(arrays)
        for j = 1:(i-1)
            _particle_arrays_mightalias(arrays[i], arrays[j]) &&
                throw(ArgumentError("collisional public fields must have independent storage"))
        end
        for ps in st.species
            _mightalias_particle_storage(arrays[i], ps) &&
                throw(ArgumentError("collisional public fields must not alias particle storage"))
        end
    end
    f.floor_count[] >= 0 || throw(ArgumentError("density floor count must be nonnegative"))
    # Pressure is persistent state for this closure. Reuse the inner owner's
    # positivity and independence checks before saving or mutating either state.
    _evolves_pressure(st.model.closure) && _validate_pressure_step_state(st.inner, st.species)
    _validate_collisional_force_storage(st, st.transaction.Eforce)
    # Every closure draws from the live stream. Rollback needs an independent
    # snapshot even when the field update itself has no persistent pressure.
    _validate_collisional_rng_pair(st.rng, st.transaction.rng, "collisional hybrid rollback")
    _validate_collisional_cgl_storage(st, st.model.closure)
    _validate_collisional_phase_work(st, st.phase_work)
    return nothing
end

_validate_collisional_phase_work(st, ::Nothing) = nothing
function _validate_collisional_phase_work(st, work::NTuple{3,Vector})
    count = sum(first, st.identities; init = 0)
    inner, saved = st.inner, st.transaction
    fields = _collisional_field_arrays(values(_hybrid_field_state(inner.fields)))
    # The carried copy is read together with the gathered inner fields and
    # written while particles change; it must share storage with none of them.
    others = (saved.x..., saved.v..., inner.Ep..., inner.Bp..., inner.vpred..., inner.work)
    for (i, array) in enumerate(work)
        length(array) == count ||
            throw(DimensionMismatch("collisional hybrid phase scratch must match particle count"))
        for j = 1:(i-1)
            _particle_arrays_mightalias(array, work[j]) &&
                throw(ArgumentError("collisional hybrid phase scratch must be independent"))
        end
        for ps in st.species
            _mightalias_particle_storage(array, ps) &&
                throw(ArgumentError("collisional hybrid phase scratch must not alias particles"))
        end
        for other in (others..., fields...)
            _particle_arrays_mightalias(array, other) &&
                throw(ArgumentError("collisional hybrid phase scratch aliases other storage"))
        end
    end
    return nothing
end

# The snapshot is written before the first draw and read again on failure.
# A repeated component destroys the first copy even if the step fails before
# changing that component. Keep the plain grid and marker tuples homogeneous.
function _collisional_rollback_disjoint(a, others)
    for b in others
        _particle_arrays_mightalias(a, b) &&
            throw(ArgumentError("collisional rollback requires independent storage"))
    end
    return nothing
end

_collisional_rollback_friction_disjoint(a, ::Nothing) = nothing
function _collisional_rollback_friction_disjoint(a, f::_SpeciesFriction)
    _collisional_rollback_disjoint(a, f.density)
    for vectors in (f.flux, f.recoil, f.saved), v in vectors
        _collisional_rollback_disjoint(a, v)
    end
    _collisional_rollback_disjoint(a, (f.current..., f.share, f.field..., f.heat))
    _collisional_rollback_disjoint(a, (f.resistivity, f.saved_resistivity))
    _collisional_rollback_disjoint(a, (f.ratio,))
    f.saved_field === nothing || _collisional_rollback_disjoint(a, f.saved_field)
    v = f.viscosity
    if v !== nothing
        _collisional_rollback_disjoint(a, (v.slopes..., v.stress..., v.work, v.heat))
    end
    return nothing
end

function _validate_collisional_rollback_group(st, buffers, live)
    for (i, a) in enumerate(buffers)
        for j = 1:(i-1)
            _particle_arrays_mightalias(a, buffers[j]) &&
                throw(ArgumentError("collisional rollback requires independent storage"))
        end
        for ps in st.species
            _mightalias_particle_storage(a, ps) &&
                throw(ArgumentError("collisional rollback must not alias particles"))
        end
        for cell in st.workspace.populations
            _collisional_rollback_disjoint(a, cell.velocity)
        end
        _collisional_rollback_disjoint(a, live)
    end
    return _validate_collisional_stage_storage(st, buffers)
end

# The opening scatter writes its velocity buffers while the saved carries,
# gathers and fields still describe the opening state. The field stages then
# write their own scratch before the closing scatter uses the same buffers.
function _validate_collisional_stage_storage(st, buffers; check_rng = true)
    inner, w = st.inner, st.inner.pressure_work
    gathers = (inner.Ep..., inner.Bp..., inner.vpred..., inner.xmid..., inner.work)
    fields = (inner.fn, inner.fui..., inner.Escr..., inner.Btmp...)
    stages = (inner.k1..., inner.k2..., inner.k3..., inner.k4...)
    for a in buffers
        _collisional_rollback_disjoint(a, (st.grid.kfull..., st.grid.kvec...))
        if check_rng && st.rng isa Random.MersenneTwister
            _collisional_rollback_disjoint(a, (st.rng.vals, st.transaction.rng.vals))
        end
        _collisional_rollback_disjoint(a, gathers)
        _collisional_rollback_disjoint(a, fields)
        _collisional_rollback_disjoint(a, stages)
        _collisional_rollback_friction_disjoint(a, inner.friction)
        st.phase_work === nothing || _collisional_rollback_disjoint(a, st.phase_work)
        if w !== nothing
            _collisional_rollback_disjoint(a, (w.x0..., w.v0...))
            _collisional_rollback_disjoint(a, (w.ue..., w.divue, w.kp..., w.ptmp))
            saved_fields = _collisional_field_arrays(values(_hybrid_field_state(w.saved)))
            _collisional_rollback_disjoint(a, saved_fields)
            _collisional_rollback_disjoint(a, _conduction_arrays(w.conduction))
            if w.Eforce !== nothing
                forces = (w.Eforce..., w.saved_Eforce..., st.transaction.Eforce...)
                _collisional_rollback_disjoint(a, forces)
            end
        end
    end
    return nothing
end

function _validate_collisional_live_storage(st)
    live = _collisional_field_arrays(values(_hybrid_field_state(st.inner.fields)))
    _validate_collisional_stage_storage(st, live)
    # A write into the backup cache during either half corrupts the live
    # stream when a later field failure restores that backup.
    if st.rng isa Random.MersenneTwister
        caches = (st.rng.vals, st.transaction.rng.vals)
        _validate_collisional_stage_storage(st, caches; check_rng = false)
    end
    for ps in st.species
        _validate_collisional_stage_storage(st, (ps.x..., ps.v..., ps.weight))
    end
    for cell in st.workspace.populations
        _validate_collisional_stage_storage(st, cell.velocity)
        for a in cell.velocity
            _collisional_rollback_disjoint(a, live)
        end
        for a in _coulomb_index_arrays(cell)
            _collisional_rollback_disjoint(a, st.grid.midx)
        end
    end
    return nothing
end

# The inner step has its own copy of the force *after* the opening scatter.
# A failed outer step still needs every ion's recoil from before that scatter.
_validate_collisional_friction_rollback(st, ::Nothing, live, saved, particles) = nothing
function _validate_collisional_friction_rollback(st, f::_SpeciesFriction, live, saved, particles)
    w = st.transaction
    # On the first save the outer owner allocates these copies from scratch.
    if !isempty(w.recoil)
        length(w.recoil) == length(f.recoil) && size(w.resistivity) == size(f.resistivity) ||
            throw(DimensionMismatch("collisional friction rollback layout differs"))
    end
    if w.friction_field !== nothing
        all(a -> size(a) == st.grid.n, w.friction_field) ||
            throw(DimensionMismatch("collisional friction field rollback must match the grid"))
    end
    fields = w.friction_field === nothing ? (w.resistivity,) : (w.resistivity, w.friction_field...)
    _validate_collisional_rollback_group(st, fields, live)
    for a in fields
        _collisional_rollback_disjoint(a, particles)
        _collisional_rollback_disjoint(a, saved)
    end
    for (i, recoil) in enumerate(w.recoil)
        _validate_collisional_rollback_group(st, recoil, live)
        for a in recoil
            size(a) == st.grid.n ||
                throw(DimensionMismatch("collisional recoil rollback must match the grid"))
            _collisional_rollback_disjoint(a, particles)
            _collisional_rollback_disjoint(a, saved)
            _collisional_rollback_disjoint(a, fields)
            for j = 1:(i-1)
                _collisional_rollback_disjoint(a, w.recoil[j])
            end
        end
    end
    return nothing
end

# The existing CGL check below also checks the complete configuration graph.
_validate_collisional_scalar_rollback(st, ::CGLElectrons) = nothing
function _validate_collisional_scalar_rollback(st, ::ElectronClosure)
    w, inner = st.transaction, st.inner
    saved = _collisional_field_arrays(values(_hybrid_field_state(w.fields)))
    live = _collisional_field_arrays(values(_hybrid_field_state(inner.fields)))
    (w.fields.floor_count === inner.fields.floor_count || w.fields.floor_count === inner.step) &&
        throw(ArgumentError("collisional rollback requires independent counters"))
    count = sum(first, st.identities; init = 0)
    particles = (w.x..., w.v...)
    for array in particles
        length(array) == count ||
            throw(DimensionMismatch("collisional particle rollback must match fixed populations"))
        _collisional_rollback_disjoint(array, saved)
    end
    _validate_collisional_rollback_group(st, particles, live)
    _validate_collisional_rollback_group(st, saved, live)
    _validate_collisional_friction_rollback(st, inner.friction, live, saved, particles)
    return nothing
end

_validate_collisional_cgl_storage(st, ::ElectronClosure) = nothing
function _validate_collisional_cgl_storage(st, ::CGLElectrons)
    w = st.transaction
    saved = _collisional_field_arrays(values(_hybrid_field_state(w.fields)))
    live = _collisional_field_arrays(values(_hybrid_field_state(st.inner.fields)))
    for array in (saved..., live...)
        size(array) == st.grid.n || throw(
            DimensionMismatch("collisional CGL fields and rollback must have full grid layout"),
        )
    end
    count = sum(first, st.identities; init = 0)
    for array in (w.x..., w.v...)
        length(array) == count || throw(
            DimensionMismatch(
                "collisional CGL particle rollback length must match fixed populations",
            ),
        )
    end
    # Enumerate logical snapshot roles: the graph deliberately permits the same
    # Array owner to recur, but two rollback roles cannot share that storage.
    buffers = (saved..., w.x..., w.v..., _collisional_rng_buffers(w.rng)...)
    for i in eachindex(buffers), j = 1:(i-1)
        _particle_arrays_mightalias(buffers[i], buffers[j]) &&
            throw(ArgumentError("collisional CGL rollback roles must have independent storage"))
    end
    # Stock RNG seed/advance metadata may be shared read-only by copy!. Only
    # recurrence/cache buffers enter the snapshot independence boundary.
    _validate_checkpoint_configuration_registered((
        w.fields,
        w.x,
        w.v,
        _collisional_rng_buffers(w.rng),
    ),) do remember, backing, owned
        _register_checkpoint_configuration_owned!(remember, backing, owned, (;), st.inner)
        _visit_checkpoint_objects(remember, (st.species, st.workspace, st.rng); backing)
    end
    return nothing
end

@inline _collisional_force(st::CollisionalHybridStepper) =
    _transports_electrons(st.model.closure) ? st.inner.pressure_work.Eforce : nothing

_validate_collisional_force_storage(st, ::Nothing) = nothing
function _validate_collisional_force_storage(st, saved::NTuple{3})
    _validate_transport_force_storage(st.inner, st.species, saved)
    for a in saved
        for b in _collisional_force(st)
            _particle_arrays_mightalias(a, b) &&
                throw(ArgumentError("collisional force rollback must have independent storage"))
        end
        _collisional_rollback_friction_disjoint(a, st.inner.friction)
        st.phase_work === nothing || _collisional_rollback_disjoint(a, st.phase_work)
        for cell in st.workspace.populations
            _collisional_rollback_disjoint(a, cell.velocity)
        end
    end
    return nothing
end

function _validate_collisional_binding(st::CollisionalHybridStepper, species)
    st.intervals === nothing || _collisional_interval_mode()
    st.phase in (:ready, :uninitialized) ||
        throw(ArgumentError("collisional state is in flight or has an invalid phase"))
    length(species) == length(st.species) ||
        throw(ArgumentError("collisional species count is fixed"))
    axes(species, 1) == Base.OneTo(length(species)) ||
        throw(ArgumentError("collisional species must use one-based axes"))
    for a in eachindex(st.species)
        ps = species[a]
        ps === st.species[a] ||
            throw(ArgumentError("collisional species identities and order are fixed"))
        isequal((nparticles(ps), ps.q, ps.m), st.identities[a]) ||
            throw(ArgumentError("collisional particle counts, charges and masses are fixed"))
    end
    st.inner.g === st.grid || throw(ArgumentError("collisional grid is fixed"))
    _validate_collisional_model(st.inner)
    _collisional_model_matches(st.inner.model, st.model) && isequal(st.inner.shape, st.shape) ||
        throw(ArgumentError("collisional model and shape are fixed"))
    isequal(st.coulomb_log, st.log_binding) ||
        throw(ArgumentError("collisional Coulomb logarithms are fixed"))
    # The bound vector holds the same validated objects with a concrete eltype.
    _validate_collisional_populations(st.species, st.grid)
    _validate_collisional_fields(st)
    _validate_collisional_live_storage(st)
    _validate_collisional_scalar_rollback(st, st.model.closure)
    _validate_electron_ion_binding(st)
    return nothing
end

function _validate_collisional_boundary(st::CollisionalHybridStepper)
    st.phase === :ready || throw(ArgumentError("initialize collisional stepping before use"))
    inner = st.inner
    isequal(st.source_time, inner.time[]) && st.source_count == inner.step[] ||
        throw(ArgumentError("collisional source ledger does not match the field clock"))
    isfinite(st.source_time) && st.source_time >= 0 && st.source_count >= 0 ||
        throw(ArgumentError("collisional source ledger must be finite and nonnegative"))
    if st.intervals === nothing
        (
            st.source_count == 0 ? iszero(inner.last_dt[]) && iszero(st.source_time) :
            isequal(inner.last_dt[], st.dt) && st.dt <= st.source_time
        ) || throw(ArgumentError("collisional timestep history does not match its fixed dt"))
        # Both clocks can agree on an unreachable time. Apply the same rounded
        # additions as the checkpoint reader before consuming any random draws.
        isequal(st.source_time, _fixed_step_replayed_time(st.dt, st.source_count)) ||
            throw(ArgumentError("fixed collisional source clock differs from replay"))
    else
        _validate_collisional_variable_boundary(
            st.intervals,
            (inner.time[], inner.step[], inner.last_dt[]),
            _hybrid_direct_kick(st, st.source_count),
        )
    end
    _validate_electron_ion_clock(st)
    st.pending_endpoint_work === nothing ||
        throw(ArgumentError("collisional hybrid boundary cannot hold an in-flight receipt"))
    _validate_collisional_hybrid_work(
        st,
        (st.last_initial_work, st.last_endpoint_work, st.cumulative_work),
        st.source_count,
    )
    return nothing
end

# Receipts are accepted ledger values; they have no operand replay. Before an
# active two-sided step, and always for the Lie split, they are exactly zero.
# The first opening half acts on synchronous physical velocities, so its two
# receipts agree, and the first cumulative value is the sum of both halves.
function _validate_collisional_hybrid_work(st, receipts, count::Int)
    for work in receipts
        work isa _CollisionalHybridWork && all(value -> denominator(value) > 0, work) ||
            throw(ArgumentError("collisional hybrid work must hold two finite exact values"))
        # Each term m*w*v^2/2 uses stored binary floats. Differences, sums
        # over markers and reductions across ranks preserve this denominator form.
        all(value -> ispow2(denominator(value)), work) ||
            throw(ArgumentError("collisional hybrid work requires power-of-two denominators"))
    end
    initial, endpoint, cumulative = receipts
    if !_hybrid_two_sided(st.split) || count == 0 || !_collisional_active(st.coulomb_log)
        all(work -> all(iszero, work), receipts) ||
            throw(ArgumentError("collisional hybrid work requires an accepted two-sided step"))
    elseif count == 1
        isequal(initial[1], initial[2]) && isequal(cumulative, map(+, initial, endpoint)) ||
            throw(ArgumentError("collisional hybrid first-step work is inconsistent"))
    end
    return nothing
end

_collisional_hybrid_completed_dt(st) = st.intervals === nothing ? st.dt : st.inner.last_dt[]

"""
    HybridPlasmaPIC.collisional_hybrid_phase(st, species)

Return the detached last interval of a variable-interval collisional hybrid
run. The field and source clocks, carried velocity times and represented
field kick are reported separately. The value is `nothing` at the initialized
boundary before the first step.
"""
function collisional_hybrid_phase(st::CollisionalHybridStepper, species::AbstractVector)
    _acquire_collisional!(st)
    try
        _validate_collisional_binding(st, species)
        _validate_collisional_boundary(st)
        history = st.intervals
        history === nothing && throw(
            ArgumentError(
                "collisional hybrid interval diagnostics require variable_intervals=true",
            ),
        )
        return deepcopy(history.last)
    finally
        st.busy[] = false
    end
end

"""
    HybridPlasmaPIC.collisional_hybrid_collision_work(st, species)

Return detached exact receipts of a two-sided collisional hybrid wrapper. Each
value is the `Rational{BigInt}` change of `sum(m*w*|v|^2/2)` over the markers a
Coulomb half changed, in stored mass, weight and velocity units. The
`synchronous` values measure the change of the integer-time velocities that
were scattered. The `carried` values measure the change of the stored carried
velocities after the inverse Boris map. In the direct Boris split this
opening inverse is evaluated only for the receipt. `last_initial_*` is the opening half
at the old positions, `last_endpoint_*` the endpoint half at the new
positions, and `cumulative_*` sums both halves of every accepted step since
`init!`. The Lie split has no receipts and throws.
"""
function collisional_hybrid_collision_work(st::CollisionalHybridStepper, species::AbstractVector)
    _acquire_collisional!(st)
    try
        _validate_collisional_binding(st, species)
        _validate_collisional_boundary(st)
        _hybrid_two_sided(st.split) || throw(
            ArgumentError(
                "collisional hybrid work requires split=:coulomb_field_coulomb, :coulomb_boris_coulomb or :coulomb_joined_boris_coulomb",
            ),
        )
        return deepcopy((
            split_policy = st.split,
            last_initial_synchronous = st.last_initial_work[1],
            last_initial_carried = st.last_initial_work[2],
            last_endpoint_synchronous = st.last_endpoint_work[1],
            last_endpoint_carried = st.last_endpoint_work[2],
            cumulative_synchronous = st.cumulative_work[1],
            cumulative_carried = st.cumulative_work[2],
        ))
    finally
        st.busy[] = false
    end
end

_save_collisional_friction!(w, ::Nothing) = nothing
function _save_collisional_friction!(w, friction::_SpeciesFriction)
    (; recoil, resistivity) = friction
    w.friction_field = _save_friction_field(w.friction_field, friction)
    if isempty(w.recoil)
        # The model has made its friction since the last call. The ion species are fixed.
        w.recoil, w.resistivity = map(field -> map(copy, field), recoil), copy(resistivity)
        return nothing
    end
    return _copy_friction!(w.recoil, w.resistivity, recoil, resistivity)
end
_restore_collisional_friction!(w, ::Nothing) = nothing
function _restore_collisional_friction!(w, friction::_SpeciesFriction)
    # Without a copy the first start of the model has failed, and has undone its own changes.
    isempty(w.recoil) && return nothing
    _restore_friction_field!(friction, w.friction_field)
    return _copy_friction!(friction.recoil, friction.resistivity, w.recoil, w.resistivity)
end

function _save_collisional_transaction!(st::CollisionalHybridStepper{D}) where {D}
    w, inner = st.transaction, st.inner
    _copy_hybrid_fields!(w.fields, inner.fields)
    _copy_transport_force!(w.Eforce, _collisional_force(st))
    _save_collisional_friction!(w, inner.friction)
    offset = 0
    for ps in st.species
        count = nparticles(ps)
        for d = 1:D
            copyto!(w.x[d], offset + 1, ps.x[d], 1, count)
        end
        for c = 1:3
            copyto!(w.v[c], offset + 1, ps.v[c], 1, count)
        end
        offset += count
    end
    copy!(w.rng, st.rng)
    w.clock = (inner.time[], inner.step[], inner.last_dt[])
    return nothing
end

function _restore_collisional_transaction!(st::CollisionalHybridStepper{D}) where {D}
    w, inner = st.transaction, st.inner
    _copy_hybrid_fields!(inner.fields, w.fields)
    _copy_transport_force!(_collisional_force(st), w.Eforce)
    _restore_collisional_friction!(w, inner.friction)
    offset = 0
    for ps in st.species
        count = nparticles(ps)
        for d = 1:D
            copyto!(ps.x[d], 1, w.x[d], offset + 1, count)
        end
        for c = 1:3
            copyto!(ps.v[c], 1, w.v[c], offset + 1, count)
        end
        offset += count
    end
    copy!(st.rng, w.rng)
    inner.time[], inner.step[], inner.last_dt[] = w.clock
    return nothing
end

function _acquire_collisional!(st::CollisionalHybridStepper)
    Threads.atomic_cas!(st.busy, false, true) &&
        throw(ArgumentError("concurrent or reentrant collisional operation"))
    return nothing
end

function init!(st::CollisionalHybridStepper, species::AbstractVector)
    _acquire_collisional!(st)
    try
        return _init_collisional!(st, species)
    finally
        st.busy[] = false
    end
end

function _init_collisional!(st::CollisionalHybridStepper, species::AbstractVector)
    _validate_collisional_binding(st, species)
    empty_runs = _collisional_empty_intervals(st.intervals)
    prior_intervals = _collisional_interval_snapshot(st.intervals)
    _save_collisional_transaction!(st)
    previous_phase = st.phase
    previous_ledger = (st.source_time, st.source_count)
    previous_report = st.thermal_report
    previous_work = (st.last_initial_work, st.last_endpoint_work, st.cumulative_work)
    zero_work = _zero_collisional_hybrid_work()
    st.phase = :inflight
    completed = false
    try
        init!(st.inner, st.species)
        _validate_collisional_fields(st)
        st.source_time = st.inner.time[]
        st.source_count = st.inner.step[]
        _collisional_reset_intervals!(st.intervals, empty_runs)
        st.thermal_report = nothing
        st.thermal_work === nothing || (st.thermal_work.pending = nothing)
        st.last_initial_work, st.last_endpoint_work, st.cumulative_work =
            zero_work, zero_work, zero_work
        completed = true
        return st
    finally
        if !completed
            _restore_collisional_transaction!(st)
            _collisional_restore_intervals!(st.intervals, prior_intervals)
            st.source_time, st.source_count = previous_ledger
            st.thermal_report = previous_report
            st.last_initial_work, st.last_endpoint_work, st.cumulative_work = previous_work
        end
        st.pending_endpoint_work = nothing
        st.phase = completed ? :ready : previous_phase
    end
end

@inline _collisional_active(logs::Real) = !iszero(logs)
@inline _collisional_active(logs::AbstractMatrix) = any(!iszero, logs)

# The canonical post-field source sees integer positions/pe and half-level v.
# Its default ion-only subflow leaves pe fixed; opt-in thermal exchange follows
# it before the existing owner recomputes moments, pressure force and carried E.
function _apply_hybrid_source!(st::CollisionalHybridStepper, species, dtT)
    _hybrid_two_sided(st.split) && return _collisional_hybrid_endpoint!(st, species, dtT)
    if st.electron_ion === nothing || _collisional_active(st.coulomb_log)
        collide_coulomb!(
            species,
            st.grid,
            dtT;
            coulomb_log = st.coulomb_log,
            epsilon0 = st.epsilon0,
            weight_to_number = st.weight_to_number,
            u_floor = st.u_floor,
            angle_law = st.angle_law,
            rng = st.rng,
            workspace = st.workspace,
        )
    end
    _apply_electron_ion!(st.electron_ion, st, species, dtT)
    return nothing
end

# ----------------------------------------------------- two-sided synchronized split

function _collisional_hybrid_phase_kick(
    v::NTuple{3,T},
    E::NTuple{3,T},
    B::NTuple{3,T},
    factor,
    lag::T,
) where {T<:Union{Float32,Float64}}
    next = _boris_kick_checked(v..., E..., B..., factor, lag)
    all(isfinite, next) ||
        throw(ArgumentError("collisional hybrid velocity phase map exceeds numeric range"))
    return next
end

@inline _collisional_hybrid_velocity(ps, p) = (ps.v[1][p], ps.v[2][p], ps.v[3][p])
@inline _collisional_hybrid_gathered(fields, p) = (fields[1][p], fields[2][p], fields[3][p])

# The serial and pencil owners supply the same three-component gathers.
# Only the serial owner packs all populations into one carried-velocity buffer.
function _collisional_hybrid_map!(ps::ParticleSet, electric, magnetic, lag)
    n = nparticles(ps)
    factor = _validated_boris_factor(ps)
    for p = 1:n
        E = _collisional_hybrid_gathered(electric, p)
        B = _collisional_hybrid_gathered(magnetic, p)
        v = _collisional_hybrid_velocity(ps, p)
        next = _collisional_hybrid_phase_kick(v, E, B, factor, lag)
        for c = 1:3
            ps.v[c][p] = next[c]
        end
    end
    return nothing
end

# The exact kinetic energy that the collisions added to the integer-time velocities, and whether any
# velocity changed. `work` holds the carried velocities, and the forward map gives the velocities
# before the collisions again, which avoids a second scratch.
function _collisional_hybrid_scattered(ps::ParticleSet, work, offset, electric, magnetic, lag)
    energy, changed = _ExactTripleSum(), false
    factor = _validated_boris_factor(ps)
    for p = 1:nparticles(ps)
        before = _collisional_hybrid_gathered(work, offset + p)
        after = _collisional_hybrid_velocity(ps, p)
        if !iszero(lag)
            E = _collisional_hybrid_gathered(electric, p)
            B = _collisional_hybrid_gathered(magnetic, p)
            before = _collisional_hybrid_phase_kick(before, E, B, factor, lag)
        end
        isequal(before, after) && continue
        changed = true
        _particle_stored_zero(ps.weight[p]) ||
            _add_speed2_change!(energy, ps.weight[p], before, after)
    end
    return _exact_rational(ps.m) / 2 * _exact_rational(energy), changed
end

# Evaluate the inverse once. Both policies account for the same change in
# carried kinetic energy. A direct opening retains the integer velocities.
function _collisional_hybrid_carried!(
    ps::ParticleSet,
    work,
    offset,
    electric,
    magnetic,
    lag,
    direct,
)
    energy = _ExactTripleSum()
    factor = _validated_boris_factor(ps)
    for p = 1:nparticles(ps)
        E = _collisional_hybrid_gathered(electric, p)
        B = _collisional_hybrid_gathered(magnetic, p)
        v = _collisional_hybrid_velocity(ps, p)
        back = _collisional_hybrid_phase_kick(v, E, B, factor, -lag)
        if !direct
            for c = 1:3
                ps.v[c][p] = back[c]
            end
        end
        _particle_stored_zero(ps.weight[p]) && continue
        old = _collisional_hybrid_gathered(work, offset + p)
        _add_speed2_change!(energy, ps.weight[p], old, back)
    end
    return _exact_rational(ps.m) / 2 * _exact_rational(energy)
end

function _collisional_hybrid_force!(
    inner::HybridStepper{D,T},
    s::Int,
    ps::ParticleSet{D,T},
    offset::Int,
) where {D,T}
    electric = _particle_electric_field(inner)
    ws = _hybrid_particle_workspace(inner, (offset+1):(offset+nparticles(ps)))
    gather_vector!(ws.Ep, _population_field(inner, electric, s), ps, inner.g, inner.shape)
    gather_vector!(ws.Bp, inner.fields.B, ps, inner.g, inner.shape)
    return ws
end

function _collisional_hybrid_shift!(inner, species, lag)
    offset = 0
    for (s, ps) in enumerate(species)
        ws = _collisional_hybrid_force!(inner, s, ps, offset)
        _collisional_hybrid_map!(ps, ws.Ep, ws.Bp, lag)
        offset += nparticles(ps)
    end
    return nothing
end

# One Coulomb half of the length `duration` in the frame of the integer-time velocities. A nonzero
# `lag` maps the carried velocities forward with a frozen Boris map in the current particle force
# and B at the current positions. After the collisions, the electric field of the new velocities
# replaces the old one, and all markers are mapped back with it. The next kick uses this field, too.
# With the old field on the way back, their difference, which is of the order of the interval, would
# act on the velocities for the time `lag`. This would reduce the order of the split to one.
# With no change, the fields stay and the carried work is zero. Only a direct
# opening keeps the already synchronized velocities for the forward half kick.
# Return the exact receipts. The caller owns the transaction; every failure rolls back.
function _collisional_hybrid_half!(
    st::CollisionalHybridStepper{D,T},
    species,
    duration::T,
    lag::T,
    direct::Bool = false,
) where {D,T}
    inner, work = st.inner, st.phase_work
    work isa NTuple{3,Vector{T}} ||
        throw(ArgumentError("two-sided collisional hybrid split lacks its phase scratch"))
    _resize_hybrid_particle_workspaces!(inner, length(work[1]))
    offset = 0
    for ps in species
        n = nparticles(ps)
        for c = 1:3
            copyto!(work[c], offset + 1, ps.v[c], 1, n)
        end
        offset += n
    end
    iszero(lag) || _collisional_hybrid_shift!(inner, species, lag)
    # The local collision owner stages in its own workspace; the gathered inner fields stay intact.
    collide_coulomb!(
        species,
        st.grid,
        duration;
        coulomb_log = st.coulomb_log,
        epsilon0 = st.epsilon0,
        weight_to_number = st.weight_to_number,
        u_floor = st.u_floor,
        angle_law = st.angle_law,
        rng = st.rng,
        workspace = st.workspace,
    )
    for ps in species
        _require_finite_particle_velocities(ps, "collisional hybrid Coulomb half")
    end
    synchronous = zero(_CollisionalHybridQ)
    changed = false
    offset = 0
    for ps in species
        n = nparticles(ps)
        ws = _hybrid_particle_workspace(inner, (offset+1):(offset+n))
        energy, updated = _collisional_hybrid_scattered(ps, work, offset, ws.Ep, ws.Bp, lag)
        synchronous += energy
        changed |= updated
        offset += n
    end
    if changed
        _hybrid_integer_moments!(inner, species)
        _carried_ohms_law!(inner)
        _validate_pressure_electric!(inner)
        iszero(lag) && return (synchronous, synchronous)
    end
    carried = zero(_CollisionalHybridQ)
    offset = 0
    for (s, ps) in enumerate(species)
        n = nparticles(ps)
        if changed
            ws = _collisional_hybrid_force!(inner, s, ps, offset)
            carried += _collisional_hybrid_carried!(ps, work, offset, ws.Ep, ws.Bp, lag, direct)
        elseif !direct
            for c = 1:3
                copyto!(ps.v[c], 1, work[c], offset + 1, n)
            end
        end
        offset += n
    end
    return synchronous, carried
end

# Opening half at t^n before the canonical push. The first step acts on the physical synchronous
# velocities before priming.
function _collisional_hybrid_opening!(
    st::CollisionalHybridStepper{D,T},
    h::T,
    direct::Bool,
) where {D,T}
    inner = st.inner
    lag = inner.step[] == 0 ? zero(T) : inner.last_dt[] / 2
    return _collisional_hybrid_half!(st, st.species, h / 2, lag, direct)
end

# Endpoint half at t^{n+1}, called from the canonical source hook after the
# field advance. The predictor E^{n+1} is formed from the uncollided
# half-level velocities; the canonical tail then rebuilds the moments and E
# from the scattered velocities, overwriting every field written here.
function _collisional_hybrid_endpoint!(
    st::CollisionalHybridStepper{D,T},
    species,
    dtT::T,
) where {D,T}
    inner = st.inner
    _hybrid_integer_moments!(inner, species)
    _carried_ohms_law!(inner)
    _recenter_carried_E!(inner, species, dtT)
    _validate_pressure_electric!(inner)
    st.pending_endpoint_work = _collisional_hybrid_half!(st, species, dtT / 2, dtT / 2)
    return nothing
end

# Accepted (initial, endpoint, cumulative) receipts of a completed step. The Lie
# split has none; inactive two-sided logarithms run the plain step with zero work.
function _collisional_hybrid_receipts(st::CollisionalHybridStepper, ::Nothing)
    _hybrid_two_sided(st.split) || return nothing
    zero_work = _zero_collisional_hybrid_work()
    return (zero_work, zero_work, st.cumulative_work)
end

function _collisional_hybrid_receipts(st::CollisionalHybridStepper, initial::_CollisionalHybridWork)
    endpoint = st.pending_endpoint_work
    endpoint === nothing &&
        throw(ArgumentError("two-sided collisional hybrid endpoint half did not run"))
    st.pending_endpoint_work = nothing
    return (initial, endpoint, map(+, st.cumulative_work, initial, endpoint))
end

function step!(
    st::CollisionalHybridStepper{D,T},
    species::AbstractVector,
    dt::Real;
    NB::Integer = 1,
) where {D,T}
    h = _validated_step_dt(T, dt, NB; min_NB = 1, name = "collisional step!")
    iszero(h) &&
        !iszero(dt) &&
        throw(ArgumentError("nonzero collisional dt must not underflow at grid precision"))
    iszero(h) && return st
    _acquire_collisional!(st)
    try
        return _step_collisional!(st, species, h, Int(NB))
    finally
        st.busy[] = false
    end
end

function _step_collisional!(st::CollisionalHybridStepper, species, h, NB)
    st.intervals !== nothing ||
        isequal(h, st.dt) ||
        throw(ArgumentError("collisional step! requires its fixed dt"))
    _validate_collisional_binding(st, species)
    _validate_collisional_boundary(st)
    clock = _validated_step_clock(st.inner.time[], st.inner.step[], h)
    direct = _hybrid_direct_kick(st, clock[2])
    candidate = _collisional_interval_candidate(st.intervals, st.inner, h, clock, direct)
    prior_intervals = _collisional_interval_snapshot(st.intervals)
    _save_collisional_transaction!(st)
    previous_ledger = (st.source_time, st.source_count)
    previous_report = st.thermal_report
    # Both halves draw from the live stream in order; the transaction above
    # restores it, the particles and every field on any failure.
    synchronized = _hybrid_two_sided(st.split) && _collisional_active(st.coulomb_log)
    st.phase = :inflight
    completed = false
    try
        inner = st.inner
        st.pending_endpoint_work = nothing
        initial_work = synchronized ? _collisional_hybrid_opening!(st, h, direct) : nothing
        if _collisional_active(st.coulomb_log) || _electron_ion_active(st.electron_ion)
            _step_hybrid!(inner, st.species, h, NB, st, direct)
        else
            _step_hybrid!(inner, st.species, h, NB, nothing)
        end
        _validate_collisional_populations(st.species, st.grid)
        _validate_collisional_fields(st)
        time, count = inner.time[], inner.step[]
        if candidate !== nothing
            phase = candidate.record
            isequal((time, count, inner.last_dt[]), (phase.closing, phase.step, phase.dt)) || throw(
                ArgumentError("completed hybrid clock differs from its accepted source interval"),
            )
        end
        report = _collisional_thermal_endpoint(st, time, count, h)
        receipts = _collisional_hybrid_receipts(st, initial_work)
        _collisional_publish_interval!(candidate)
        st.source_time, st.source_count = time, count
        st.thermal_report = report
        if receipts !== nothing
            st.last_initial_work, st.last_endpoint_work, st.cumulative_work = receipts
        end
        completed = true
        return st
    finally
        st.pending_endpoint_work = nothing
        if !completed
            _restore_collisional_transaction!(st)
            _collisional_restore_intervals!(st.intervals, prior_intervals)
            st.source_time, st.source_count = previous_ledger
            st.thermal_report = previous_report
        end
        st.phase = :ready
    end
end

_apply_electron_ion!(::Nothing, st, species, h) = nothing
function _apply_electron_ion!(config::_ElectronIonThermalConfig, st, species, h)
    _electron_ion_active(config) || return nothing
    work = st.thermal_work
    work === nothing &&
        throw(ArgumentError("active electron-ion exchange requires thermal work storage"))
    config.policy == 2 && return _prepare_electron_ion_overlap!(
        config,
        work,
        st.inner,
        species,
        h,
        st.epsilon0,
        st.weight_to_number,
        st.rng,
    )
    return _prepare_electron_ion!(
        config,
        work,
        st.inner,
        species,
        h,
        st.epsilon0,
        st.weight_to_number,
        st.rng,
    )
end

function _validate_electron_ion_binding(st::CollisionalHybridStepper)
    config = st.electron_ion
    if config === nothing
        st.thermal_work === nothing && st.thermal_report === nothing ||
            throw(ArgumentError("disabled electron-ion exchange cannot own thermal state"))
        return nothing
    end
    _validate_electron_ion_config(config, st.inner, st.species)
    work = st.thermal_work
    _validate_coulomb_workspace(work.bins, st.species, st.grid, config.logarithm)
    arrays = (work.density, work.number_density, work.pressure)
    for i in eachindex(arrays)
        size(arrays[i]) == st.grid.n ||
            throw(DimensionMismatch("electron-ion scratch dimensions differ from the grid"))
        _validate_coulomb_work_array(arrays[i], st.species, config.logarithm)
        for j = 1:(i-1)
            _require_coulomb_independent(arrays[i], arrays[j])
        end
        for bins in work.bins.populations
            _require_coulomb_work_independent(arrays[i], bins)
        end
    end
    # Reuse the canonical native-resource/storage graph. Scratch must be separate
    # from fields, inner FFT/RK/predictor work, rollback, ion-ion work and RNG.
    _validate_checkpoint_configuration_registered((
        arrays...,
        work.bins,
        config.logarithm,
    )) do remember, backing, owned
        _register_checkpoint_configuration_owned!(remember, backing, owned, (;), st.inner)
        # The exact numbers of the last receipt have types of their own.
        receipt = something(st.thermal_report, (;))
        plain = filter(x -> x isa AbstractArray && isbitstype(eltype(x)), collect(Any, receipt))
        _visit_checkpoint_objects(
            remember,
            (st.transaction, st.workspace, st.rng, st.coulomb_log, plain);
            backing,
        )
    end
    return nothing
end

function _validate_electron_ion_clock(st::CollisionalHybridStepper)
    st.electron_ion === nothing && return nothing
    report = st.thermal_report
    if st.source_count == 0
        report === nothing ||
            throw(ArgumentError("unadvanced electron-ion state cannot carry a report"))
    else
        report === nothing &&
            throw(ArgumentError("advanced electron-ion state requires a stored report"))
        report_keys =
            st.electron_ion.policy == 1 ? _ELECTRON_ION_REPORT_KEYS : _ELECTRON_ION_OVERLAP_KEYS
        _electron_ion_record(report, report_keys)
        report.policy === st.electron_ion.policy &&
            isequal(report.time, st.source_time) &&
            report.step === st.source_count &&
            isequal(report.dt, _collisional_hybrid_completed_dt(st)) ||
            throw(ArgumentError("electron-ion report does not match the source clock"))
    end
    return nothing
end

function _collisional_thermal_endpoint(st::CollisionalHybridStepper, time, count, h)
    config = st.electron_ion
    config === nothing && return nothing
    if _electron_ion_active(config)
        work = st.thermal_work
        work === nothing &&
            throw(ArgumentError("active electron-ion exchange lacks pending storage"))
        report = work.pending
        report !== nothing &&
            isequal(report.time, time) &&
            report.step == count &&
            isequal(report.dt, h) ||
            throw(ArgumentError("electron-ion source did not prepare its completed report"))
        return report
    end
    if config.policy == 2
        return _electron_ion_overlap_empty_report(config, time, count, h)
    end
    return (policy = 1, time = time, step = count, dt = h, cells = NamedTuple[])
end
