# Field-first Coulomb composition on the canonical EMPIC collection candidate.

const _CollisionalEMPICWork = NTuple{2,Rational{BigInt}}
_zero_collisional_empic_work() = (big(0) // big(1), big(0) // big(1))

"""
    CollisionalEMPICStepper(inner::EMPIC, species::AbstractVector;
        dt, rng, coulomb_log, epsilon0, weight_to_number, u_floor=1e-3,
        angle_law=:takizuka_abe, collision_velocity_policy=:carried_fast_half,
        split=:field_then_coulomb)

Field-first CPU composition of electromagnetic PIC and
cell-local nonrelativistic [`collide_coulomb!`](@ref). Supports Float32/64 in
D=1:3 with ordinary Vector particle leaves and `neutrality=:require`.
The default carried-half policy uses fixed `dt` and synchronous populations
with any fixed `n_sub`. It applies one Coulomb map of duration `dt` after
the field substeps, using the new positions and the final fast half-time
velocities. Set
`collision_velocity_policy=:integer_endpoint` for a shared integer-time
collision with any fixed `n_sub`, optional dividing species strides and
positive intervals up to `dt`. Persistent event schedules also use this
policy, with signed maps from the carried velocity centers to the field
endpoint and incoming pending kick deadlines retained. `weight_to_number` explicitly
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
Use `split=:coulomb_field_coulomb` with the integer-endpoint or full-time
policy for half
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
all-zero Coulomb logarithms skip collision and all RNG copying.
Set `collision_velocity_policy=:full_time_endpoint` for nonrelativistic
CIC/TSC/PCS EMPIC with the projected Euler–Heun controller and `Random.Xoshiro`.
The one-sided source acts after the accepted field macro, without a new
field interval. The two-sided split uses the exact represented half of the
requested macro duration at both boundaries. Adaptive field trials reuse the
same scattered opening state.

Each policy accepts a fixed uniform background and immobile charged
populations. Every Coulomb channel touching a fixed population must have
an exactly zero logarithm. Fixed rows take no phase map, impulse or work
receipt. The carried-half and integer-endpoint maps reject changes to
fixed velocity bits before publication.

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
    const mobile_binding::Tuple{Vararg{Bool}}
    const background_binding::T
    const dt::T
    const n_sub::Int
    const collision_velocity_policy::Symbol
    const split::Symbol
    const coulomb_log::L
    const log_binding::L
    const epsilon0::T
    const weight_to_number::T
    const u_floor::T
    const angle_law::Symbol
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
    last_source_rng::Union{Nothing,R}
    last_legacy_weights::Bool

    # Keep both owned streams linked to one concrete RNG type.
    @noinline function CollisionalEMPICStepper(
        inner::S,
        grid::G,
        species::Vector{_ElectrostaticHostParticle{D,T}},
        identities::Vector{Tuple{Int,T,T}},
        c::T,
        shape::SH,
        charge_rtol::T,
        mobile_binding::Tuple{Vararg{Bool}},
        background_binding::T,
        dt::T,
        n_sub::Int,
        collision_velocity_policy::Symbol,
        split::Symbol,
        coulomb_log::L,
        log_binding::L,
        epsilon0::T,
        weight_to_number::T,
        u_floor::T,
        angle_law::Symbol,
        rng::R,
        workspace::CoulombCollisionWorkspace{T},
    ) where {D,T,S,R,L,SH,G<:FourierGrid{D,T}}
        return new{D,T,S,R,L,SH,G}(
            inner,
            grid,
            species,
            identities,
            c,
            shape,
            charge_rtol,
            mobile_binding,
            background_binding,
            dt,
            n_sub,
            collision_velocity_policy,
            split,
            coulomb_log,
            log_binding,
            epsilon0,
            weight_to_number,
            u_floor,
            angle_law,
            rng,
            deepcopy(rng)::R,
            workspace,
            Threads.Atomic{Bool}(false),
            :uninitialized,
            zero(T),
            0,
            _zero_collisional_empic_work(),
            _zero_collisional_empic_work(),
            _zero_collisional_empic_work(),
            nothing,
            false,
        )
    end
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
        work.schedule === nothing ||
            throw(ArgumentError("carried-fast-half collisions require synchronous EMPIC"))
    elseif policy === :integer_endpoint
        work.schedule isa Union{Nothing,_EMPICSpeciesSchedule,_EMPICEventSchedule} || throw(
            ArgumentError(
                "integer-endpoint collisions require synchronous, dividing or persistent-event EMPIC",
            ),
        )
    elseif policy === :full_time_endpoint
        work.schedule isa _EMPICCoupledSchedule &&
            work.schedule.radiation === nothing &&
            inner.shape isa Union{CIC,TSC,PCS} || throw(
            ArgumentError("full-time endpoint collisions require smooth CIC/TSC/PCS coupled EMPIC"),
        )
    else
        throw(ArgumentError("unknown collisional EMPIC velocity policy: $policy"))
    end
    !inner.relativistic ||
        throw(ArgumentError("CollisionalEMPICStepper requires nonrelativistic EMPIC"))
    inner.n_sub >= 1 || throw(ArgumentError("collisional EMPIC n_sub must be positive"))
    work.neutrality === :require ||
        throw(ArgumentError("CollisionalEMPICStepper requires neutrality = :require"))
    inner.shape isa Union{NGP,CIC,TSC,PCS} ||
        throw(ArgumentError("CollisionalEMPICStepper requires NGP, CIC, TSC or PCS"))
    _require_finite_positive_real("c", inner.c, T)
    return work
end

_collisional_empic_matching_mobility(mobile, binding) =
    length(mobile) == length(binding) && all(i -> mobile[i] == binding[i], eachindex(mobile))

function _validate_collisional_empic_fixed_logs(logs, mobile)
    all(mobile) && return nothing
    if logs isa Real
        _particle_stored_zero(logs) || throw(
            ArgumentError(
                "a positive scalar Coulomb logarithm requires all-mobile EMPIC populations. " *
                "Fixed rows require zero incident Coulomb logarithms",
            ),
        )
        return nothing
    end
    for i in eachindex(mobile)
        mobile[i] && continue
        for j in eachindex(mobile)
            _particle_stored_zero(logs[i, j]) && _particle_stored_zero(logs[j, i]) || throw(
                ArgumentError("fixed EMPIC populations require zero incident Coulomb logarithms"),
            )
        end
    end
    return nothing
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
    angle_law::Symbol = :takizuka_abe,
    collision_velocity_policy::Symbol = :carried_fast_half,
    split::Symbol = :field_then_coulomb,
) where {D,T}
    _validate_collisional_empic_mode()
    work = _validate_collisional_empic_model(inner, collision_velocity_policy)
    (
        split === :field_then_coulomb || (
            split === :coulomb_field_coulomb &&
            collision_velocity_policy in (:integer_endpoint, :full_time_endpoint)
        )
    ) || throw(ArgumentError("two-sided Coulomb splitting requires integer or full-time endpoints"))
    _validate_collisional_empic_population_storage(species, inner.g)
    _empic_collection_validate_species(inner, species)
    _empic_collection_validate_phase(inner)
    _particle_stored_zero(inner.time[]) &&
        inner.step[] == 0 &&
        _particle_stored_zero(inner.last_dt[]) &&
        _particle_stored_zero(inner.last_sub_dt[]) ||
        throw(ArgumentError("construct collisional EMPIC from an unadvanced inner state"))
    h = _require_resolved_dt("collisional EMPIC dt", _require_finite_positive_real("dt", dt, T), dt)
    if !(work.schedule isa Union{_EMPICEventSchedule,_EMPICCoupledSchedule})
        fast = _require_resolved_dt("collisional EMPIC dt/n_sub", h / inner.n_sub)
        fast > zero(T) || throw(ArgumentError("collisional EMPIC dt/n_sub must be positive"))
    end
    epsilon = _require_finite_positive_real("epsilon0", epsilon0, T)
    number_scale = _require_finite_positive_real("weight_to_number", weight_to_number, T)
    isequal(epsilon, number_scale) || throw(
        ArgumentError("collisional EMPIC requires equal resolved epsilon0 and weight_to_number"),
    )
    uf = _require_finite_positive_real("u_floor", u_floor, T)
    _coulomb_angle_law(angle_law)
    _validate_coulomb_logs(coulomb_log, length(species), T)
    _validate_collisional_empic_fixed_logs(coulomb_log, work.mobile)
    logs = coulomb_log isa Real ? T(coulomb_log) : Matrix{T}(coulomb_log)
    rng isa Union{Random.Xoshiro,Random.MersenneTwister} ||
        throw(ArgumentError("CollisionalEMPICStepper requires Xoshiro or MersenneTwister"))
    collision_velocity_policy === :full_time_endpoint &&
        !(rng isa Random.Xoshiro) &&
        throw(ArgumentError("full-time endpoint Coulomb requires Random.Xoshiro"))
    _validate_collisional_rng(rng)
    _validate_checkpoint_configuration((species = species,), inner, (rng,))
    populations = Vector{_ElectrostaticHostParticle{D,T}}(species)
    st = CollisionalEMPICStepper(
        inner,
        inner.g::FourierGrid{D,T},
        populations::Vector{_ElectrostaticHostParticle{D,T}},
        Tuple{Int,T,T}[(nparticles(ps), ps.q, ps.m) for ps in populations]::Vector{Tuple{Int,T,T}},
        inner.c::T,
        inner.shape::ShapeFunction,
        work.charge_rtol::T,
        Tuple(work.mobile),
        inner.n0::T,
        h::T,
        inner.n_sub,
        collision_velocity_policy,
        split,
        logs,
        copy(logs)::typeof(logs),
        epsilon::T,
        number_scale::T,
        uf::T,
        angle_law,
        deepcopy(rng),
        CoulombCollisionWorkspace(populations, inner.g),
    )
    _validate_collisional_empic_binding(st, populations)
    if collision_velocity_policy === :full_time_endpoint
        schedule = work.schedule
        schedule isa _EMPICCoupledSchedule ||
            throw(ArgumentError("missing full-time endpoint Coulomb controller"))
        _ec_bind_endpoint_coulomb!(inner, schedule)
    end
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
    prior = st.last_source_rng
    if prior !== nothing
        _validate_collisional_rng_pair(st.rng, prior, "full-time opening Coulomb witness")
        _validate_collisional_rng_pair(st.candidate_rng, prior, "full-time opening Coulomb witness")
        _validate_checkpoint_configuration(sources, st.inner, (prior,))
    end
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
        _collisional_empic_matching_mobility(work.mobile, st.mobile_binding) &&
        st.inner.n0 == st.background_binding &&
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
    _validate_collisional_empic_fixed_logs(st.coulomb_log, st.mobile_binding)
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

_collisional_empic_persistent(st) = _empic_collection(st.inner).schedule isa _EMPICEventSchedule
_collisional_empic_fulltime(st) = st.collision_velocity_policy === :full_time_endpoint
_collisional_empic_fixed_sources(st) =
    !_particle_stored_zero(st.background_binding) || !all(st.mobile_binding)
_collisional_empic_extended_carried(st) =
    st.collision_velocity_policy === :carried_fast_half &&
    (st.n_sub > 1 || _collisional_empic_fixed_sources(st))

function _validate_collisional_empic_history(st, time, count, full, fast, schedule)
    calendar = _collisional_empic_persistent(st) || _collisional_empic_fulltime(st)
    valid = if count == 0
        all(_particle_stored_zero, (time, full, fast))
    elseif calendar
        # Canonical controller validation ties fast to the last actual segment.
        _collisional_empic_admits_dt(st, full) && zero(fast) < fast <= full
    else
        _collisional_empic_admits_dt(st, full) && isequal(
            fast,
            _require_resolved_dt("collisional EMPIC saved dt/n_sub", full / st.n_sub),
        )
    end
    valid || throw(ArgumentError("collisional EMPIC history does not match its timestep policy"))
    # Persistent and full-time calendars sum the requested durations exactly.
    # Their rounded field clocks can differ from this sum.
    if calendar && count > 1
        phase = if schedule isa NamedTuple
            get(schedule, :event_phase, get(schedule, :coupled_phase, nothing))
        elseif schedule isa Union{_EMPICEventSchedule,_EMPICCoupledSchedule}
            schedule.phase
        end
        phase !== nothing &&
            phase.time - _exact_rational(full) <= (count - 1) * _exact_rational(st.dt) ||
            throw(ArgumentError("collisional EMPIC earlier requests exceed the dt cap"))
    end
    if count > 0 && !calendar && (count == 1 || st.collision_velocity_policy === :carried_fast_half)
        intervals = Base.checked_mul(count, st.n_sub)
        isequal(time, _fixed_step_replayed_time(fast, intervals)) ||
            throw(ArgumentError("collisional EMPIC clock differs from its fast-step history"))
    elseif count > 1 && !calendar
        # Every earlier fast interval is bounded by dt/n_sub. Reproduce
        # rounded additions at the bounds, including the final known macro.
        intervals = widemul(count, st.n_sub)
        intervals <= _fixed_clock_bits(time) ||
            throw(ArgumentError("collisional EMPIC clock cannot hold all fast steps"))
        earlier = Int64(intervals - st.n_sub)
        low = _resolved_clock_lower_bound(typeof(time), earlier)
        high = _fixed_step_replayed_time(st.dt / st.n_sub, earlier, zero(time); saturate = true)
        finish(t) = _fixed_step_replayed_time(fast, st.n_sub, t; saturate = true)
        low < time && finish(low) <= time <= finish(high) ||
            throw(ArgumentError("collisional EMPIC clock violates the fast-step bounds"))
        # Rounding the first division and the subsequent additions can skip
        # clocks inside those bounds, even when the latest macro alone fits.
        if count == 2 && st.n_sub > 1
            bounds = (2floatmin(typeof(time)), st.dt / st.n_sub)
            _substep_first_clock(time, st.n_sub, bounds, full) ||
                throw(ArgumentError("collisional EMPIC clock cannot follow its first macro"))
        end
    end
    if count > 0 && _empic_collection(st.inner).schedule isa _EMPICSpeciesSchedule
        for (mobile, h) in zip(st.mobile_binding, schedule.last_species_dt)
            mobile || continue
            _empic_has_dividing_stride(st.n_sub, full, h) || throw(
                ArgumentError("previous collisional EMPIC interval requires a dividing stride"),
            )
        end
    end
    return nothing
end

function _validate_collisional_empic_work(
    st,
    species,
    last_work,
    cumulative_work,
    initial_work,
    count,
)
    receipts =
        initial_work === nothing ? (last_work, cumulative_work) :
        (last_work, cumulative_work, initial_work)
    for work in receipts
        work isa _CollisionalEMPICWork && all(v -> denominator(v) > 0, work) ||
            throw(ArgumentError("collisional EMPIC work must contain two finite exact values"))
        # Even a rational event lag is applied before measuring stored velocities.
        all(v -> ispow2(denominator(v)), work) ||
            throw(ArgumentError("collisional EMPIC work requires power-of-two denominators"))
    end
    # Use the saved charges on restore. Destination values can be stale, and
    # a nonzero logarithm incident only on neutral rows cannot do work.
    if count == 0 || !_coulomb_active(species, st.coulomb_log, typeof(st.dt))
        all(iszero, last_work) &&
            all(iszero, cumulative_work) &&
            (initial_work === nothing || all(iszero, initial_work)) || throw(
            ArgumentError("collisional EMPIC checkpoint cannot have work before a source step"),
        )
    elseif count == 1
        isequal(last_work, cumulative_work) ||
            throw(ArgumentError("collisional EMPIC first-step work must match its cumulative work"))
        initial_work === nothing ||
            isequal(initial_work...) ||
            throw(
                ArgumentError("collisional EMPIC first collision must use the physical time level"),
            )
    end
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
        st,
        st.source_time,
        st.source_count,
        inner.last_dt[],
        inner.last_sub_dt[],
        work.schedule,
    )
    if st.collision_velocity_policy === :integer_endpoint
        initial = st.split === :coulomb_field_coulomb ? st.last_initial_work : nothing
        _validate_collisional_empic_work(
            st,
            st.species,
            st.last_work,
            st.cumulative_work,
            initial,
            st.source_count,
        )
    end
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
        if _collisional_empic_fulltime(st)
            _empic_coupled_init!(st.inner, st.species; endpoint_owner = true)
        else
            init_empic!(st.inner, st.species)
        end
        st.source_time = st.inner.time[]
        st.source_count = st.inner.step[]
        st.last_work = last_work
        st.last_initial_work = last_initial_work
        st.cumulative_work = cumulative_work
        st.last_source_rng = nothing
        st.last_legacy_weights = false
        st.phase = :ready
        return st
    finally
        st.busy[] = false
    end
end

"""
    set_empic_schedule!(state::CollisionalEMPICStepper; species_stride=nothing,
                       species_dt=nothing, species_adaptive=nothing,
                       species_dt_min=nothing, schedule_limits=nothing,
                       event_budget=nothing, error_control=nothing)

Change future dividing strides or persistent proposals at a completed collision
boundary. With a full-time endpoint source, `error_control` updates the future
field controller through its existing proposal policy. The field substep
count, completed intervals and current pending deadlines stay fixed.
"""
function set_empic_schedule!(
    st::CollisionalEMPICStepper;
    species_stride = nothing,
    species_dt = nothing,
    species_adaptive = nothing,
    species_dt_min = nothing,
    schedule_limits = nothing,
    event_budget = nothing,
    error_control = nothing,
)
    _acquire_collisional_empic!(st)
    try
        _validate_collisional_empic_binding(st, st.species)
        st.phase === :ready && _validate_collisional_empic_boundary(st)
        schedule = _empic_collection(st.inner).schedule
        (
            (
                st.collision_velocity_policy === :integer_endpoint &&
                schedule isa Union{_EMPICSpeciesSchedule,_EMPICEventSchedule}
            ) || (_collisional_empic_fulltime(st) && schedule isa _EMPICCoupledSchedule)
        ) || throw(
            ArgumentError(
                "changing proposals requires dividing, persistent-event or full-time endpoint collisions",
            ),
        )
        set_empic_schedule!(
            st.inner;
            species_stride,
            species_dt,
            species_adaptive,
            species_dt_min,
            schedule_limits,
            event_budget,
            error_control,
        )
        return st
    finally
        st.busy[] = false
    end
end

function _collisional_empic_scatter!(st, staged, h; rng = st.candidate_rng)
    return collide_coulomb!(
        staged,
        st.grid,
        h;
        coulomb_log = st.coulomb_log,
        epsilon0 = st.epsilon0,
        weight_to_number = st.weight_to_number,
        u_floor = st.u_floor,
        angle_law = st.angle_law,
        rng,
        workspace = st.workspace,
    )
end

function _collisional_empic_half_duration(duration)
    half = duration / 2
    _stored_positive(half) && 2 * _exact_rational(half) == _exact_rational(duration) || throw(
        ArgumentError("two-sided full-time Coulomb requires an exact represented half interval"),
    )
    return half
end

function _collisional_empic_coupled_candidate!(endpoint, particles, duration)
    if endpoint.active
        st = endpoint.owner
        _collisional_empic_scatter!(st, particles, duration)
        for ps in particles
            _require_finite_particle_velocities(ps, "full-time Coulomb endpoint")
        end
        _validate_collisional_rng(st.candidate_rng)
    end
    return nothing
end

function _collisional_empic_step_fulltime!(st::CollisionalEMPICStepper{D,T}, h) where {D,T}
    if _particle_stored_zero(h)
        _empic_coupled_step!(st.inner, st.species, h; endpoint = (owner = st, active = false))
        return st
    end
    _collisional_empic_admits_dt(st, h) ||
        throw(ArgumentError("collisional EMPIC step! exceeds its dt cap"))
    active = _coulomb_active(st.species, st.coulomb_log, T)
    opening = active ? deepcopy(st.rng) : nothing
    active && copy!(st.candidate_rng, st.rng)
    _empic_coupled_step!(st.inner, st.species, h; endpoint = (owner = st, active = active))
    # All field candidates, source draws, receipts and witnesses are accepted.
    # The remaining writes are fixed-size stock RNG and typed scalar stores.
    active && copy!(st.rng, st.candidate_rng)
    st.last_source_rng = opening
    st.last_legacy_weights = false
    st.source_time = st.inner.time[]
    st.source_count = st.inner.step[]
    return st
end

# Event times can be on either side of the endpoint. Keep the signed lag
# and the unrounded charge-to-mass ratio for the entire population.
_collisional_empic_kick_inputs(ps, lag) = (_validated_boris_factor(ps), lag)
function _collisional_empic_kick_inputs(ps, lag::_EMPICEventQ)
    factor = _boris_exact_factor(_validated_boris_factor(ps))
    return _PreparedRational(factor), _PreparedRational(lag)
end

function _collisional_empic_phase_kick(
    v::NTuple{3,T},
    E::NTuple{3,T},
    B::NTuple{3,T},
    factor,
    lag::T,
) where {T<:Union{Float32,Float64}}
    next = _boris_kick_checked(v..., E..., B..., factor, lag)
    all(isfinite, next) ||
        throw(ArgumentError("collisional EMPIC velocity phase map exceeds numeric range"))
    return next
end

function _collisional_empic_phase_kick(
    v::NTuple{3,T},
    E::NTuple{3,T},
    B::NTuple{3,T},
    factor::_PreparedRational,
    lag::_PreparedRational,
) where {T<:Union{Float32,Float64}}
    # As in the Whitney mover, accept a component only when every value
    # in its enclosure rounds to the same stored number. Fall back as a
    # triple at ties, cancellation, extreme scales or nonstandard modes.
    if _boris_accuracy_mode()
        next = _boris_certified_kick(
            v,
            map(_bounded, E),
            map(_bounded, B),
            factor.bounded,
            lag.bounded,
        )
        next === nothing || return next
    end
    Q = _exact_rational
    exact, _ = _boris_kick_parts(map(Q, v)..., map(Q, E)..., map(Q, B)..., factor.exact, lag.exact)
    next = map(x -> _from_exact(T, x), exact)
    all(isfinite, next) ||
        throw(ArgumentError("collisional EMPIC velocity phase map exceeds numeric range"))
    return next
end

@inline _collisional_empic_velocity(ps, p) = ntuple(d -> ps.v[d][p], Val(3))

function _collisional_empic_gathered_kick(
    stage::EMPIC{D,T},
    v::NTuple{3,T},
    p,
    factor,
    lag,
) where {D,T<:Union{Float32,Float64}}
    E = ntuple(d -> stage.Ep[d][p], Val(3))
    B = ntuple(d -> stage.Bp[d][p], Val(3))
    return _collisional_empic_phase_kick(v, E, B, factor, lag)
end

_collisional_empic_phase_push!(stage, ps, lag) = _empic_collection_push_gathered!(stage, ps, lag)
function _collisional_empic_phase_push!(
    stage::EMPIC{D,T},
    ps::ParticleSet{D,T},
    lag::_EMPICEventQ,
) where {D,T<:Union{Float32,Float64}}
    factor, interval = _collisional_empic_kick_inputs(ps, lag)
    for p in eachindex(ps.weight)
        v = _collisional_empic_gathered_kick(
            stage,
            _collisional_empic_velocity(ps, p),
            p,
            factor,
            interval,
        )
        for d = 1:3
            ps.v[d][p] = v[d]
        end
    end
    return nothing
end

# Add the change of weight * |v|^2 between two stored velocities to an exact sum.
@inline function _add_speed2_change!(total::_ExactTripleSum, weight, before, after)
    for (old, new) in zip(before, after)
        old == new && continue
        _add_product!(total, weight, new, new)
        _add_product!(total, -weight, old, old)
    end
    return nothing
end

function _collisional_empic_gather_endpoint!(
    stage::EMPIC{D,T},
    ps::ParticleSet{D,T},
    centered,
) where {D,T}
    _ensure_empic_electron_buffers!(stage, nparticles(ps))
    gather_vector!(stage.Ep, stage.E, ps, stage.g, stage.shape)
    gather_vector!(stage.Bp, centered, ps, stage.g, stage.shape)
    return nothing
end

_collisional_empic_lag(::Nothing, i, fast) = fast / 2
_collisional_empic_lag(schedule::_EMPICSpeciesSchedule, i, fast) =
    schedule.previous_species_dt[i] / 2
_collisional_empic_lag(phase::_EMPICEventPhase, i, fast) =
    phase.time - (phase.last[i] + phase.next[i]) / 2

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

# Rows with an active charged channel take endpoint phase maps and receipts.
# A fixed row has v = 0 at every time level, so it has no phase to translate.
function _collisional_empic_endpoint_counts(species, logs, mobile, ::Type{T}) where {T}
    return map(eachindex(species)) do i
        ps = species[i]
        (iszero(ps.q) || !mobile[i]) && return 0
        logs isa Real && return nparticles(ps) # The scalar log is already active.
        active = any(eachindex(species)) do j
            !iszero(species[j].q) && !iszero(_coulomb_log_value(logs, i, j, T))
        end
        return active ? nparticles(ps) : 0
    end
end

# Fixed rows deposit charge only. Their staged velocities are copies of the
# owners' stored values and must leave scattering bit-for-bit unchanged.
function _collisional_empic_require_fixed_rows(st::CollisionalEMPICStepper, work)
    for (i, ps) in enumerate(work.staged)
        work.mobile[i] && continue
        owner = st.species[i]
        for d = 1:3, p in eachindex(ps.weight)
            isequal(ps.v[d][p], owner.v[d][p]) ||
                throw(ArgumentError("Coulomb endpoint changed a fixed EMPIC population"))
        end
    end
    return nothing
end

function _collisional_empic_at_integer!(
    st::CollisionalEMPICStepper{D,T},
    work,
    h,
    fast,
    velocity_phase = work.schedule,
) where {D,T}
    stage = work.stage
    # The physical state at step zero is already synchronous. The first
    # collision in a two-sided split acts before the canonical priming kick.
    counts = _collisional_empic_endpoint_counts(work.staged, st.coulomb_log, work.mobile, T)
    lags = map(eachindex(counts)) do i
        iszero(fast) || iszero(counts[i]) ? zero(T) : _collisional_empic_lag(velocity_phase, i, fast)
    end
    centered = any(!iszero, lags) ? _collisional_empic_endpoint_B(stage, fast) : nothing
    before = [Vector{NTuple{3,T}}(undef, count) for count in counts]
    carried = map((values, lag) -> iszero(lag) ? values : similar(values), before, lags)
    for (i, ps) in enumerate(work.staged)
        iszero(counts[i]) && continue
        lag = lags[i]
        if !iszero(lag)
            _collisional_empic_gather_endpoint!(stage, ps, centered)
            for p in eachindex(ps.weight)
                carried[i][p] = _collisional_empic_velocity(ps, p)
            end
            _collisional_empic_phase_push!(stage, ps, lag)
            _require_finite_particle_velocities(ps, "collisional EMPIC synchronized velocities")
        end
        for p in eachindex(ps.weight)
            before[i][p] = _collisional_empic_velocity(ps, p)
        end
    end
    _collisional_empic_scatter!(st, work.staged, h)
    _collisional_empic_require_fixed_rows(st, work)
    synchronous, stored = _zero_collisional_empic_work()
    changes = (_ExactTripleSum(), _ExactTripleSum())
    for (i, ps) in enumerate(work.staged)
        iszero(counts[i]) && continue
        lag = lags[i]
        factor, reverse_lag = _collisional_empic_kick_inputs(ps, -lag)
        foreach(_reset_product_sum!, changes)
        use_fields = false
        for p in eachindex(ps.weight)
            old = carried[i][p]
            b = _collisional_empic_velocity(ps, p)
            a = before[i][p]
            next = old
            # Unchanged markers keep the exact carried bits. Gather endpoint
            # fields a second time only for populations with a changed marker.
            if !isequal(a, b)
                if iszero(lag)
                    next = b
                else
                    if !use_fields
                        _collisional_empic_gather_endpoint!(stage, ps, centered)
                        use_fields = true
                    end
                    next = _collisional_empic_gathered_kick(stage, b, p, factor, reverse_lag)
                end
                if !_particle_stored_zero(ps.weight[p])
                    _add_speed2_change!(changes[1], ps.weight[p], a, b)
                    iszero(lag) || _add_speed2_change!(changes[2], ps.weight[p], old, next)
                end
            end
            for d = 1:3
                ps.v[d][p] = next[d]
            end
        end
        half_mass = _exact_rational(ps.m) / 2
        change = half_mass * _exact_rational(changes[1])
        synchronous += change
        stored += iszero(lag) ? change : half_mass * _exact_rational(changes[2])
    end
    return (synchronous, stored)
end

function _collisional_empic_two_sided_start!(st, work, h, fast)
    inner = st.inner
    _empic_collection_prepare_intervals!(work.schedule, work.mobile, inner, h, fast)
    _empic_collection_prepare!(inner, st.species)
    return _collisional_empic_at_integer!(st, work, h / 2, inner.last_sub_dt[])
end

function _collisional_empic_field_candidate!(st, work, charges, h, initial_collision)
    inner = st.inner
    schedule = work.schedule
    initial_work = _zero_collisional_empic_work()
    if schedule isa _EMPICEventSchedule
        if initial_collision
            _empic_collection_prepare!(inner, st.species)
            initial_work =
                _collisional_empic_at_integer!(st, work, h / 2, inner.last_sub_dt[], schedule.phase)
        end
        _empic_event_advance!(inner, st.species, work, charges, h; prepared = initial_collision)
        return initial_work
    end
    fast = _require_resolved_dt("collisional EMPIC step! dt/n_sub", h / st.n_sub)
    fast > zero(fast) || throw(ArgumentError("collisional EMPIC dt/n_sub must be positive"))
    next_time, next_step = if _collisional_empic_extended_carried(st)
        step = Base.checked_add(inner.step[], 1)
        Base.checked_mul(step, st.n_sub)
        _fixed_step_replayed_time(fast, st.n_sub, inner.time[]), step
    else
        _validated_step_clock(inner.time[], inner.step[], fast, st.n_sub)
    end
    st.collision_velocity_policy === :integer_endpoint &&
        next_time <= inner.time[] &&
        throw(ArgumentError("collisional EMPIC endpoint clock must advance"))
    if initial_collision
        initial_work = _collisional_empic_two_sided_start!(st, work, h, fast)
        _empic_collection_evolve_candidate!(inner, work, charges, h, fast, next_time, next_step)
    else
        _empic_collection_advance_candidate!(
            inner,
            st.species,
            work,
            charges,
            h,
            fast,
            next_time,
            next_step,
        )
    end
    return initial_work
end

function step!(st::CollisionalEMPICStepper{D,T}, species::AbstractVector, dt::Real) where {D,T}
    h = _require_resolved_dt(
        "collisional EMPIC step!",
        _validated_nonnegative_dt(T, dt; name = "collisional EMPIC step!"),
    )
    _particle_stored_zero(h) &&
        !iszero(dt) &&
        throw(ArgumentError("nonzero collisional EMPIC dt must not underflow at grid precision"))
    _require_original_dt("collisional EMPIC step!", h, dt)
    _acquire_collisional_empic!(st)
    try
        charges = _validate_collisional_empic_binding(st, species)
        _validate_collisional_empic_boundary(st)
        _empic_collection_require_finite_fields(st.inner)
        _collisional_empic_fulltime(st) && return _collisional_empic_step_fulltime!(st, h)
        _particle_stored_zero(h) && return st
        _collisional_empic_admits_dt(st, h) ||
            throw(ArgumentError("collisional EMPIC step! exceeds or disagrees with its dt policy"))
        endpoint = st.collision_velocity_policy === :integer_endpoint
        two_sided = st.split === :coulomb_field_coulomb
        extended_carried = _collisional_empic_extended_carried(st)
        active = if endpoint || extended_carried
            _coulomb_active(st.species, st.coulomb_log, T)
        else
            _collisional_active(st.coulomb_log)
        end
        active && copy!(st.candidate_rng, st.rng)
        previous_phase = st.phase
        st.phase = :inflight
        completed = false
        try
            work = _empic_collection(st.inner)
            schedule = work.schedule
            last_work = endpoint ? _zero_collisional_empic_work() : st.last_work
            initial_work =
                _collisional_empic_field_candidate!(st, work, charges, h, active && two_sided)
            cumulative_work = st.cumulative_work
            if active
                if endpoint
                    phase = schedule isa _EMPICEventSchedule ? schedule.candidate : schedule
                    last_work = _collisional_empic_at_integer!(
                        st,
                        work,
                        two_sided ? h / 2 : h,
                        work.stage.last_sub_dt[],
                        phase,
                    )
                    two_sided && (last_work = map(+, initial_work, last_work))
                    cumulative_work = map(+, cumulative_work, last_work)
                    if schedule isa _EMPICEventSchedule
                        # The endpoint impulse changes only the staged velocities.
                        # Its preceding drift current, charge and calendar still
                        # describe the field candidate exactly.
                        for (shadow, staged) in zip(schedule.candidate_shadow.species, work.staged)
                            foreach(copyto!, shadow.v, staged.v)
                        end
                    end
                else
                    _collisional_empic_scatter!(st, work.staged, h)
                end
                for ps in work.staged
                    _require_finite_particle_velocities(ps, "collisional EMPIC output")
                end
                _validate_collisional_rng(st.candidate_rng)
            end
            extended_carried && _collisional_empic_require_fixed_rows(st, work)
            # Physical candidate validation is already complete: Coulomb only
            # changes the staged velocities checked above. The normalized stock
            # RNG copy and ordinary fixed-size publication cannot reject valid
            # preflighted storage; no validation/resize/arithmetic follows.
            active && copy!(st.rng, st.candidate_rng)
            _empic_collection_publish!(st.inner, work; particles = true)
            st.source_time = work.stage.time[]
            st.source_count = work.stage.step[]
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
        clock =
            (_collisional_empic_persistent(st) || _collisional_empic_fulltime(st)) ?
            (collision_public_time = st.source_time,) : (source_time = st.source_time,)
        result = merge(
            electromagnetic_diagnostics(st.inner, st.species),
            (split_policy = st.split,),
            clock,
            (source_count = st.source_count,),
        )
        if _collisional_empic_fulltime(st)
            result = merge(
                result,
                (
                    collision_velocity_policy = :full_time_endpoint,
                    collision_last_duration = st.inner.last_dt[],
                    collision_velocity_time_offset = zero(_EMPICCoupledQ),
                ),
            )
            st.split === :field_then_coulomb && return result
            phase = st.inner.collection.schedule.phase
            opening =
                phase.report === nothing ? _ec_zero_coulomb() :
                phase.report.opening_coulomb.transfer
            full = phase.coulomb === nothing ? _ec_zero_coulomb() : phase.coulomb.last
            closing = (
                energy = full.energy - opening.energy,
                momentum = map(-, full.momentum, opening.momentum),
            )
            return merge(
                result,
                (opening_coulomb = deepcopy(opening), closing_coulomb = deepcopy(closing)),
            )
        end
        if st.collision_velocity_policy === :carried_fast_half
            _collisional_empic_extended_carried(st) || return result
            return merge(
                result,
                (
                    collision_velocity_policy = :carried_fast_half,
                    collision_last_duration = st.inner.last_dt[],
                    collision_velocity_time_offset = -_exact_rational(st.inner.last_sub_dt[]) / 2,
                ),
            )
        end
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
