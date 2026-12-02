# Field-first Coulomb composition on the canonical EMPIC collection candidate.

const _CollisionalEMPICWork = NTuple{2,Rational{BigInt}}
_zero_collisional_empic_work() = (big(0) // big(1), big(0) // big(1))

"""
    CollisionalEMPICStepper(inner::EMPIC, species::AbstractVector;
        dt, rng, coulomb_log, epsilon0, weight_to_number, u_floor=1e-3,
        collision_velocity_policy=:carried_fast_half, split=:field_then_coulomb)

Field-first CPU composition of electromagnetic PIC and
cell-local nonrelativistic [`collide_coulomb!`](@ref). Supports Float32/64 in
D=1:3 with ordinary Vector particle leaves, all populations mobile, zero
background charge and `neutrality=:require`. The default policy uses fixed
`dt`, `n_sub=1` and no species schedule. Set
`collision_velocity_policy=:integer_endpoint` for a shared integer-time
collision with any fixed `n_sub`, optional dividing species strides and
positive intervals up to `dt`. `weight_to_number` explicitly
converts macro-weights to real-particle counts. The collision `epsilon0` and
`weight_to_number` must resolve to the same positive value: with these stored
weights, the Maxwell charge/current coefficient is `weight_to_number/epsilon0`.
Nearest rounding and gradual
underflow are required; the operation never changes the caller's arithmetic mode.

Call `init!` with physical full-time velocities before stepping. The default
split forms the canonical EMPIC candidate, then scatters at the new
integer-time positions. The endpoint policy applies
opposite Boris maps around the source to translate each row between its own
carried velocity phase and the common collision time.
Use `split=:coulomb_field_coulomb` with the integer-endpoint policy for half
collisions on both sides of the full field map. The first half acts on physical
velocities before initial priming, or in the previous integer frame on later
steps. A half collision leaves positions and charge unchanged. The canonical
drift uses any preceding collision impulse and supplies the actual source
current. The split implies no discrete energy conservation or weak-order
claim. Unequal macro-weights inherit the collision owner's momentum/energy
conservation in expectation.

Particle objects/order/counts, q/m, grid, field and collision configuration are
fixed, except future strides on a dividing schedule. Weights and provenance are
unchanged by evolution. External edits
retain the underlying EMPIC phase and consistent-source responsibilities. A
zero dt validates the completed state and consumes no priming or RNG draws;
all-zero Coulomb logarithms skip collision and all RNG copying. Relativistic,
fixed-population, source-injection and persistent event schedules are outside
this scope.

The inner state is borrowed exclusively. Fields, particles, clocks and RNG stage
until the whole operation succeeds; expected input/arithmetic/sampling errors
publish none of them. Private candidates, FFT buffers and collision scratch may
change on rejection and are reset before reuse. Ordinary writes exclude resource
exhaustion, OS-protected memory, custom setters and concurrent external mutation.
The explicit Xoshiro or MersenneTwister RNG is deeply detached from its caller.
Initialization preserves its current stream. Checkpoints/archives retain full
advanced RNG state and require the same Julia runtime/platform.
"""
mutable struct CollisionalEMPICStepper{D,T,S,R,L,SH,G<:FourierGrid{D,T}}
    const inner::S
    const grid::G
    const species::Vector{_ElectrostaticHostParticle{D,T}}
    const identities::Vector{Tuple{Int,T,T}}
    const c::T
    const shape::SH
    const charge_rtol::T
    const dt::T
    const n_sub::Int
    const collision_velocity_policy::Symbol
    const split::Symbol
    const coulomb_log::L
    const log_binding::L
    const epsilon0::T
    const weight_to_number::T
    const u_floor::T
    const rng::R
    const candidate_rng::R
    const workspace::CoulombCollisionWorkspace{T}
    const busy::Threads.Atomic{Bool}
    phase::Symbol
    source_time::T
    source_count::Int
    last_work::_CollisionalEMPICWork
    last_initial_work::_CollisionalEMPICWork
    cumulative_work::_CollisionalEMPICWork
end

function _validate_collisional_empic_mode()
    _boris_accuracy_mode() || throw(
        ArgumentError("CollisionalEMPICStepper requires nearest rounding and gradual underflow"),
    )
    return nothing
end

function _validate_collisional_empic_model(inner::EMPIC{D,T}, policy) where {D,T}
    T in (Float32, Float64) ||
        throw(ArgumentError("CollisionalEMPICStepper requires Float32 or Float64"))
    work = _empic_collection(inner)
    if policy === :carried_fast_half
        work.schedule === nothing && inner.n_sub == 1 || throw(
            ArgumentError("carried-fast-half collisions require unscheduled EMPIC with n_sub = 1"),
        )
    elseif policy === :integer_endpoint
        work.schedule isa Union{Nothing,_EMPICSpeciesSchedule} || throw(
            ArgumentError("integer-endpoint collisions require synchronous or dividing EMPIC"),
        )
    else
        throw(ArgumentError("unknown collisional EMPIC velocity policy: $policy"))
    end
    !inner.relativistic ||
        throw(ArgumentError("CollisionalEMPICStepper requires nonrelativistic EMPIC"))
    inner.n_sub >= 1 || throw(ArgumentError("collisional EMPIC n_sub must be positive"))
    _particle_stored_zero(inner.n0) ||
        throw(ArgumentError("CollisionalEMPICStepper requires zero background charge"))
    work.neutrality === :require ||
        throw(ArgumentError("CollisionalEMPICStepper requires neutrality = :require"))
    all(work.mobile) ||
        throw(ArgumentError("CollisionalEMPICStepper requires every population mobile"))
    inner.shape isa Union{NGP,CIC,TSC} ||
        throw(ArgumentError("CollisionalEMPICStepper requires NGP, CIC or TSC"))
    _require_finite_positive_real("c", inner.c, T)
    return work
end

function _validate_collisional_empic_population_storage(species, grid::FourierGrid{D,T}) where {D,T}
    _espic_validate_collection_type(species, grid)
    for ps in species
        ps isa _ElectrostaticHostParticle{D,T} || throw(
            ArgumentError("CollisionalEMPICStepper requires ordinary Vector particle storage"),
        )
    end
    return nothing
end

function CollisionalEMPICStepper(
    inner::EMPIC{D,T},
    species::AbstractVector;
    dt::Real,
    rng,
    coulomb_log,
    epsilon0::Real,
    weight_to_number::Real,
    u_floor::Real = 1e-3,
    collision_velocity_policy::Symbol = :carried_fast_half,
    split::Symbol = :field_then_coulomb,
) where {D,T}
    _validate_collisional_empic_mode()
    work = _validate_collisional_empic_model(inner, collision_velocity_policy)
    (
        split === :field_then_coulomb ||
        (split === :coulomb_field_coulomb && collision_velocity_policy === :integer_endpoint)
    ) || throw(ArgumentError("two-sided Coulomb splitting requires integer-endpoint collisions"))
    _validate_collisional_empic_population_storage(species, inner.g)
    _empic_collection_validate_species(inner, species)
    _empic_collection_validate_phase(inner)
    _particle_stored_zero(inner.time[]) &&
        inner.step[] == 0 &&
        _particle_stored_zero(inner.last_dt[]) &&
        _particle_stored_zero(inner.last_sub_dt[]) ||
        throw(ArgumentError("construct collisional EMPIC from an unadvanced inner state"))
    h = _require_resolved_dt("collisional EMPIC dt", _require_finite_positive_real("dt", dt, T))
    fast = _require_resolved_dt("collisional EMPIC dt/n_sub", h / inner.n_sub)
    fast > zero(T) || throw(ArgumentError("collisional EMPIC dt/n_sub must be positive"))
    epsilon = _require_finite_positive_real("epsilon0", epsilon0, T)
    number_scale = _require_finite_positive_real("weight_to_number", weight_to_number, T)
    isequal(epsilon, number_scale) || throw(
        ArgumentError("collisional EMPIC requires equal resolved epsilon0 and weight_to_number"),
    )
    uf = _require_finite_positive_real("u_floor", u_floor, T)
    _validate_coulomb_logs(coulomb_log, length(species), T)
    logs = coulomb_log isa Real ? T(coulomb_log) : Matrix{T}(coulomb_log)
    rng isa Union{Random.Xoshiro,Random.MersenneTwister} ||
        throw(ArgumentError("CollisionalEMPICStepper requires Xoshiro or MersenneTwister"))
    _validate_collisional_rng(rng)
    _validate_checkpoint_configuration((species = species,), inner, (rng,))
    populations = Vector{_ElectrostaticHostParticle{D,T}}(species)
    st = _collisional_empic_publish(
        inner,
        inner.g::FourierGrid{D,T},
        populations::Vector{_ElectrostaticHostParticle{D,T}},
        Tuple{Int,T,T}[(nparticles(ps), ps.q, ps.m) for ps in populations]::Vector{Tuple{Int,T,T}},
        inner.c::T,
        inner.shape::ShapeFunction,
        work.charge_rtol::T,
        h::T,
        inner.n_sub,
        collision_velocity_policy,
        split,
        logs,
        copy(logs)::typeof(logs),
        epsilon::T,
        number_scale::T,
        uf::T,
        deepcopy(rng),
        CoulombCollisionWorkspace(populations, inner.g),
        Threads.Atomic{Bool}(false),
        :uninitialized,
        zero(T),
        0,
    )
    _validate_collisional_empic_binding(st, populations)
    return st
end

function _validate_collisional_empic_rngs(st::CollisionalEMPICStepper)
    _validate_collisional_rng_pair(st.rng, st.candidate_rng, "collisional EMPIC")
    sources = (
        species = st.species,
        identities = st.identities,
        workspace = st.workspace,
        logs = (st.coulomb_log, st.log_binding),
    )
    _validate_checkpoint_configuration(sources, st.inner, (st.rng,))
    _validate_checkpoint_configuration(sources, st.inner, (st.candidate_rng,))
    return nothing
end

function _validate_collisional_empic_binding(
    st::CollisionalEMPICStepper{D,T},
    species;
    values::Bool = true,
) where {D,T}
    _validate_collisional_empic_mode()
    st.phase in (:uninitialized, :ready) ||
        throw(ArgumentError("collisional EMPIC state is in flight or has an invalid phase"))
    _validate_collisional_empic_population_storage(species, st.grid)
    length(species) == length(st.species) ||
        throw(ArgumentError("collisional EMPIC species count is fixed"))
    for a in eachindex(st.species)
        ps = species[a]
        ps === st.species[a] ||
            throw(ArgumentError("collisional EMPIC species identities and order are fixed"))
        nparticles(ps) == st.identities[a][1] ||
            throw(ArgumentError("collisional EMPIC particle counts are fixed"))
        !values ||
            isequal((nparticles(ps), ps.q, ps.m), st.identities[a]) ||
            throw(ArgumentError("collisional EMPIC charges and masses are fixed"))
    end
    st.inner.g === st.grid || throw(ArgumentError("collisional EMPIC grid is fixed"))
    work = _validate_collisional_empic_model(st.inner, st.collision_velocity_policy)
    isequal(st.inner.c, st.c) &&
        isequal(st.inner.shape, st.shape) &&
        isequal(work.charge_rtol, st.charge_rtol) &&
        st.inner.n_sub == st.n_sub ||
        throw(ArgumentError("collisional EMPIC field configuration is fixed"))
    isequal(st.coulomb_log, st.log_binding) ||
        throw(ArgumentError("collisional EMPIC Coulomb logarithms are fixed"))
    _require_resolved_dt("collisional EMPIC dt", _require_finite_positive_real("dt", st.dt, T))
    _require_finite_positive_real("epsilon0", st.epsilon0, T)
    _require_finite_positive_real("weight_to_number", st.weight_to_number, T)
    _require_finite_positive_real("u_floor", st.u_floor, T)
    isequal(st.epsilon0, st.weight_to_number) || throw(
        ArgumentError("collisional EMPIC requires equal resolved epsilon0 and weight_to_number"),
    )
    _validate_coulomb_logs(st.coulomb_log, length(st.species), T)
    charges = if values
        result = _empic_collection_validate_species(st.inner, st.species)
        _validate_local_coulomb_species(st.species, st.grid)
        result
    else
        _empic_collection_validate_storage(st.inner, st.species)
        nothing
    end
    # Mobility is readonly configuration, including on Julia versions whose
    # BitArray dataids do not expose the packed backing array.
    for ps in st.species
        _mightalias_particle_storage(work.mobile.chunks, ps) &&
            throw(ArgumentError("collisional EMPIC particles must not alias mobility storage"))
    end
    if st.coulomb_log isa AbstractArray
        _particle_arrays_mightalias(st.coulomb_log, st.log_binding) &&
            throw(ArgumentError("collisional EMPIC fixed logarithm storage must be independent"))
    end
    _validate_checkpoint_configuration(
        (
            species = st.species,
            identities = st.identities,
            workspace = st.workspace,
            rngs = (st.rng, st.candidate_rng),
        ),
        st.inner,
        (st.coulomb_log, st.log_binding),
    )
    _validate_coulomb_workspace(st.workspace, st.species, st.grid, st.coulomb_log)
    _validate_checkpoint_configuration(
        (
            species = st.species,
            identities = st.identities,
            logs = (st.coulomb_log, st.log_binding),
            rngs = (st.rng, st.candidate_rng),
        ),
        st.inner,
        (st.workspace,),
    )
    _validate_collisional_empic_rngs(st)
    return charges
end

function _collisional_empic_admits_dt(st, h)
    return st.collision_velocity_policy === :carried_fast_half ? isequal(h, st.dt) :
           zero(h) < h <= st.dt
end

function _validate_collisional_empic_history(st, time, count, full, fast)
    valid = if count == 0
        all(_particle_stored_zero, (time, full, fast))
    else
        _collisional_empic_admits_dt(st, full) &&
            isequal(fast, _require_resolved_dt("collisional EMPIC saved dt/n_sub", full / st.n_sub))
    end
    valid || throw(ArgumentError("collisional EMPIC history does not match its timestep policy"))
    return nothing
end

function _validate_collisional_empic_boundary(st::CollisionalEMPICStepper)
    st.phase === :ready || throw(ArgumentError("initialize collisional EMPIC before use"))
    inner = st.inner
    work = _empic_collection(inner)
    work.initialized[] || throw(ArgumentError("collisional EMPIC inner state must be initialized"))
    _empic_collection_bound(work, st.species)
    _empic_collection_validate_phase(inner)
    isequal(st.source_time, inner.time[]) && st.source_count == inner.step[] ||
        throw(ArgumentError("collisional EMPIC source ledger does not match its field clock"))
    _validate_collisional_empic_history(
        st, st.source_time, st.source_count, inner.last_dt[], inner.last_sub_dt[],
    )
    return nothing
end

function _acquire_collisional_empic!(st::CollisionalEMPICStepper)
    Threads.atomic_cas!(st.busy, false, true) &&
        throw(ArgumentError("concurrent or reentrant collisional EMPIC operation"))
    return nothing
end

function init!(st::CollisionalEMPICStepper, species::AbstractVector)
    _acquire_collisional_empic!(st)
    try
        _validate_collisional_empic_binding(st, species)
        last_work = _zero_collisional_empic_work()
        last_initial_work = _zero_collisional_empic_work()
        cumulative_work = _zero_collisional_empic_work()
        # The inner initializer is already a complete staged publication. Only
        # typed assignments follow its first public store; RNG is untouched.
        init_empic!(st.inner, st.species)
        st.source_time = st.inner.time[]
        st.source_count = st.inner.step[]
        st.last_work = last_work
        st.last_initial_work = last_initial_work
        st.cumulative_work = cumulative_work
        st.phase = :ready
        return st
    finally
        st.busy[] = false
    end
end

"""
    set_empic_schedule!(state::CollisionalEMPICStepper; species_stride=nothing)

Change future dividing strides for an integer-endpoint collision owner.
The field substep count and the completed velocity intervals stay fixed.
"""
function set_empic_schedule!(st::CollisionalEMPICStepper; species_stride = nothing)
    _acquire_collisional_empic!(st)
    try
        _validate_collisional_empic_binding(st, st.species)
        st.phase === :ready && _validate_collisional_empic_boundary(st)
        st.collision_velocity_policy === :integer_endpoint &&
            _empic_collection(st.inner).schedule isa _EMPICSpeciesSchedule || throw(
            ArgumentError("changing strides requires dividing EMPIC with integer-endpoint collisions"),
        )
        set_empic_schedule!(st.inner; species_stride = species_stride)
        return st
    finally
        st.busy[] = false
    end
end

function _collisional_empic_scatter!(st, staged, h)
    return collide_coulomb!(
        staged,
        st.grid,
        h;
        coulomb_log = st.coulomb_log,
        epsilon0 = st.epsilon0,
        weight_to_number = st.weight_to_number,
        u_floor = st.u_floor,
        rng = st.candidate_rng,
        workspace = st.workspace,
    )
end

function _collisional_empic_phase_kick(v, E, B, factor, lag)
    next = _boris_kick_checked(v..., E..., B..., factor, lag)
    all(isfinite, next) ||
        throw(ArgumentError("collisional EMPIC velocity phase map exceeds numeric range"))
    return next
end

@inline _collisional_empic_velocity(ps, p) = ntuple(d -> ps.v[d][p], Val(3))

function _collisional_empic_speed2_change(before, after)
    change = big(0) // big(1)
    for (old, new) in zip(before, after)
        old == new && continue
        x, y = _exact_rational(old), _exact_rational(new)
        change += (y - x) * (y + x)
    end
    return change
end

function _collisional_empic_gather_endpoint!(stage, ps, centered)
    _ensure_empic_electron_buffers!(stage, nparticles(ps))
    gather_vector!(stage.Ep, stage.E, ps, stage.g, stage.shape)
    gather_vector!(stage.Bp, centered, ps, stage.g, stage.shape)
    return nothing
end

_collisional_empic_lag(::Nothing, i, fast) = fast / 2
_collisional_empic_lag(schedule::_EMPICSpeciesSchedule, i, fast) =
    schedule.previous_species_dt[i] / 2

function _collisional_empic_endpoint_B(stage, fast)
    # Use private endpoint buffers. Bc and curlE in the field candidate still
    # describe the preceding field interval and publish unchanged.
    centered = map(similar, stage.B)
    curlE = map(similar, stage.curlE)
    _empic_center_magnetic!(centered, curlE, stage.B, stage.E, stage.g, fast)
    all(a -> all(isfinite, a), centered) ||
        throw(ArgumentError("collisional EMPIC endpoint magnetic field exceeds numeric range"))
    return centered
end

function _collisional_empic_at_integer!(
    st::CollisionalEMPICStepper{D,T},
    work,
    h,
    fast,
) where {D,T}
    stage = work.stage
    # The physical state at step zero is already synchronous. The first
    # collision in a two-sided split acts before the canonical priming kick.
    centered = iszero(fast) ? nothing : _collisional_empic_endpoint_B(stage, fast)
    counts = [iszero(ps.q) ? 0 : nparticles(ps) for ps in work.staged]
    before = [Vector{NTuple{3,T}}(undef, count) for count in counts]
    carried = centered === nothing ? before : map(similar, before)
    for (i, ps) in enumerate(work.staged)
        iszero(counts[i]) && continue
        if centered !== nothing
            lag = _collisional_empic_lag(work.schedule, i, fast)
            _collisional_empic_gather_endpoint!(stage, ps, centered)
            for p in eachindex(ps.weight)
                carried[i][p] = _collisional_empic_velocity(ps, p)
            end
            _empic_collection_push_gathered!(stage, ps, lag)
            _require_finite_particle_velocities(ps, "collisional EMPIC synchronized velocities")
        end
        for p in eachindex(ps.weight)
            before[i][p] = _collisional_empic_velocity(ps, p)
        end
    end
    _collisional_empic_scatter!(st, work.staged, h)
    synchronous, stored = _zero_collisional_empic_work()
    for (i, ps) in enumerate(work.staged)
        iszero(counts[i]) && continue
        lag = centered === nothing ? zero(T) : _collisional_empic_lag(work.schedule, i, fast)
        factor = _validated_boris_factor(ps)
        half_mass = _exact_rational(ps.m) / 2
        use_fields = false
        for p in eachindex(ps.weight)
            old = carried[i][p]
            b = _collisional_empic_velocity(ps, p)
            a = before[i][p]
            next = old
            # Unchanged markers keep the exact carried bits. Gather endpoint
            # fields a second time only for populations with a changed marker.
            if !isequal(a, b)
                if centered === nothing
                    next = b
                else
                    if !use_fields
                        _collisional_empic_gather_endpoint!(stage, ps, centered)
                        use_fields = true
                    end
                    E = ntuple(d -> stage.Ep[d][p], Val(3))
                    B = ntuple(d -> stage.Bp[d][p], Val(3))
                    next = _collisional_empic_phase_kick(b, E, B, factor, -lag)
                end
                if !_particle_stored_zero(ps.weight[p])
                    coefficient = half_mass * _exact_rational(ps.weight[p])
                    synchronous += coefficient * _collisional_empic_speed2_change(a, b)
                    if centered !== nothing
                        stored += coefficient * _collisional_empic_speed2_change(old, next)
                    end
                end
            end
            for d in 1:3
                ps.v[d][p] = next[d]
            end
        end
    end
    return (synchronous, centered === nothing ? synchronous : stored)
end

function _collisional_empic_two_sided_start!(st, work, h, fast)
    inner = st.inner
    _empic_collection_prepare_intervals!(work.schedule, work.mobile, inner, h, fast)
    _empic_collection_prepare!(inner, st.species)
    return _collisional_empic_at_integer!(st, work, h / 2, inner.last_sub_dt[])
end

function step!(st::CollisionalEMPICStepper{D,T}, species::AbstractVector, dt::Real) where {D,T}
    h = _require_resolved_dt(
        "collisional EMPIC step!",
        _validated_nonnegative_dt(T, dt; name = "collisional EMPIC step!"),
    )
    _particle_stored_zero(h) &&
        !iszero(dt) &&
        throw(ArgumentError("nonzero collisional EMPIC dt must not underflow at grid precision"))
    _acquire_collisional_empic!(st)
    try
        charges = _validate_collisional_empic_binding(st, species)
        _validate_collisional_empic_boundary(st)
        _empic_collection_require_finite_fields(st.inner)
        _particle_stored_zero(h) && return st
        _collisional_empic_admits_dt(st, h) ||
            throw(ArgumentError("collisional EMPIC step! exceeds or disagrees with its dt policy"))
        fast = _require_resolved_dt("collisional EMPIC step! dt/n_sub", h / st.n_sub)
        fast > zero(T) || throw(ArgumentError("collisional EMPIC dt/n_sub must be positive"))
        next_time, next_step = _validated_step_clock(st.inner.time[], st.inner.step[], fast, st.n_sub)
        endpoint = st.collision_velocity_policy === :integer_endpoint
        two_sided = st.split === :coulomb_field_coulomb
        endpoint && next_time <= st.inner.time[] &&
            throw(ArgumentError("collisional EMPIC endpoint clock must advance"))
        active = endpoint ? _coulomb_active(st.species, st.coulomb_log, T) :
                 _collisional_active(st.coulomb_log)
        active && copy!(st.candidate_rng, st.rng)
        previous_phase = st.phase
        st.phase = :inflight
        completed = false
        try
            work = _empic_collection(st.inner)
            last_work = endpoint ? _zero_collisional_empic_work() : st.last_work
            initial_work = last_work
            if active && two_sided
                initial_work = _collisional_empic_two_sided_start!(st, work, h, fast)
                _empic_collection_evolve_candidate!(
                    st.inner, work, charges, h, fast, next_time, next_step,
                )
            else
                _empic_collection_advance_candidate!(
                    st.inner, st.species, work, charges, h, fast, next_time, next_step,
                )
            end
            cumulative_work = st.cumulative_work
            if active
                if endpoint
                    last_work = _collisional_empic_at_integer!(st, work, two_sided ? h / 2 : h, fast)
                    two_sided && (last_work = map(+, initial_work, last_work))
                    cumulative_work = map(+, cumulative_work, last_work)
                else
                    _collisional_empic_scatter!(st, work.staged, h)
                end
                for ps in work.staged
                    _require_finite_particle_velocities(ps, "collisional EMPIC output")
                end
                _validate_collisional_rng(st.candidate_rng)
            end
            # Physical candidate validation is already complete: Coulomb only
            # changes the staged velocities checked above. The normalized stock
            # RNG copy and ordinary fixed-size publication cannot reject valid
            # preflighted storage; no validation/resize/arithmetic follows.
            active && copy!(st.rng, st.candidate_rng)
            _empic_collection_publish!(st.inner, work; particles = true)
            st.source_time = next_time
            st.source_count = next_step
            st.last_work = last_work
            st.last_initial_work = initial_work
            st.cumulative_work = cumulative_work
            completed = true
            return st
        finally
            st.phase = completed ? :ready : previous_phase
        end
    finally
        st.busy[] = false
    end
end

function electromagnetic_diagnostics(st::CollisionalEMPICStepper, species::AbstractVector)
    _acquire_collisional_empic!(st)
    try
        _validate_collisional_empic_binding(st, species)
        _validate_collisional_empic_boundary(st)
        result = merge(
            electromagnetic_diagnostics(st.inner, st.species),
            (
                split_policy = st.split,
                source_time = st.source_time,
                source_count = st.source_count,
            ),
        )
        st.collision_velocity_policy === :carried_fast_half && return result
        result = merge(
            result,
            (
                collision_velocity_policy = st.collision_velocity_policy,
                last_synchronous_collision_work = deepcopy(st.last_work[1]),
                last_carried_collision_work = deepcopy(st.last_work[2]),
                cumulative_synchronous_collision_work = deepcopy(st.cumulative_work[1]),
                cumulative_carried_collision_work = deepcopy(st.cumulative_work[2]),
            ),
        )
        st.split === :field_then_coulomb && return result
        return merge(
            result,
            (
                last_initial_synchronous_collision_work = deepcopy(st.last_initial_work[1]),
                last_initial_carried_collision_work = deepcopy(st.last_initial_work[2]),
            ),
        )
    finally
        st.busy[] = false
    end
end

# The rng/candidate_rng pair shares field type R; taking the owned RNG as a
# type parameter inside a non-inlined publisher keeps the two values type-
# linked for inference where the caller-side deepcopy union would split.
@noinline function _collisional_empic_publish(
    inner,
    grid,
    populations,
    identities,
    c,
    shape,
    rtol,
    h,
    n_sub,
    collision_velocity_policy,
    split,
    logs,
    logs_copy,
    epsilon,
    number_scale,
    uf,
    owned_rng::R,
    workspace,
    atomic,
    label,
    zero_dt,
    step_count,
) where {R}
    return CollisionalEMPICStepper(
        inner,
        grid,
        populations,
        identities,
        c,
        shape,
        rtol,
        h,
        n_sub,
        collision_velocity_policy,
        split,
        logs,
        logs_copy,
        epsilon,
        number_scale,
        uf,
        owned_rng,
        deepcopy(owned_rng)::R,
        workspace,
        atomic,
        label,
        zero_dt,
        step_count,
        _zero_collisional_empic_work(),
        _zero_collisional_empic_work(),
        _zero_collisional_empic_work(),
    )
end
