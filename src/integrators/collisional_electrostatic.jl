# Coulomb composition on the canonical periodic ES collection candidate.
include("collisional_es_accounting.jl")

"""
    CollisionalElectrostaticPIC(inner::ElectrostaticPIC, species::AbstractVector;
        dt, rng, coulomb_log, epsilon0, weight_to_number, u_floor=1e-3,
        angle_law=:takizuka_abe, split=:field_then_coulomb, source_accounting=false)

CPU composition of periodic electrostatic PIC and cell-local
nonrelativistic [`collide_coulomb!`](@ref), for Float32/64 in D=1:3. Uses the
generic all-mobile collection with NGP, CIC, TSC or PCS coupling, Vector particle leaves, zero
background charge and `neutrality=:require`. Both normalization keywords are
required and must resolve to the same positive value: the Poisson source
coefficient is `weight_to_number/epsilon0` in these stored particle units.
Nearest rounding and gradual underflow are required and never changed internally.

Call `init!` with physical full-time velocities. The default fixed-step
`:field_then_coulomb` policy scatters the canonical ES candidate's carried
half-time velocities at new positions. `:coulomb_verlet_coulomb` keeps
full-time velocities and applies equal Coulomb subintervals around a full
electric velocity-Verlet step. It accepts variable positive intervals. Both
policies use `dt` when the duration argument to `step!` is omitted.
Unequal macro-weights inherit conservation in expectation. Symmetric stage
ordering does not certify the weak order of the collision kernel.
Set `source_accounting=true` with the synchronous split to retain exact signed
energy and momentum changes for both collisions and the intervening field map,
a replayable clock and the latest step's opening for checkpoint verification.

Particle identities/order/counts, q/m, field/collision configuration, configured
dt and split policy are fixed. Evolution leaves weights/provenance unchanged.
Zero dt validates without priming or draws. All-zero logs skip collisions and
both RNG copies. The wrapper owns `source_time`, `source_count` and
`source_last_dt`. The inner ES state has no clock and is borrowed exclusively.
In the Lie policy, an extra same-dt bare-inner advance after priming leaves its
phase metadata unchanged.
External edits retain consistent-field and declared velocity-phase obligations.

Fields, particles, phase, clock and advanced RNG publish only after successful
private staging. Expected input/arithmetic/sampling failures preserve public
state; private FFT/particle/collision/RNG scratch may change and resets on reuse.
Ordinary publication excludes resource exhaustion, protected memory, custom
setters and concurrent external mutation. Use independent states/grids/populations
for concurrent calls. The explicit Xoshiro or MersenneTwister is deeply detached;
init preserves its stream, and restart retains its full same-runtime state.
"""
mutable struct CollisionalElectrostaticPIC{D,T,S,R,L,G<:FourierGrid{D,T},P,A}
    const inner::S
    const grid::G
    const species::Vector{_ElectrostaticHostParticle{D,T}}
    const identities::Vector{Tuple{Int,T,T}}
    const charge_rtol::T
    const dt::T
    const split::Val{P}
    const coulomb_log::L
    const log_binding::L
    const epsilon0::T
    const weight_to_number::T
    const u_floor::T
    const angle_law::Symbol
    const rng::R
    const candidate_rng::R
    const workspace::CoulombCollisionWorkspace{T}
    const accounting::A
    const busy::Threads.Atomic{Bool}
    phase::Symbol
    source_time::T
    source_count::Int
    source_last_dt::T
end

_collisional_espic_synchronous(st::CollisionalElectrostaticPIC) =
    st.split isa Val{:coulomb_verlet_coulomb}

function _validate_collisional_espic_mode()
    _boris_accuracy_mode() || throw(
        ArgumentError(
            "CollisionalElectrostaticPIC requires nearest rounding and gradual underflow",
        ),
    )
    return nothing
end

function _validate_collisional_espic_model(inner::ElectrostaticPIC{D,T}) where {D,T}
    T in (Float32, Float64) ||
        throw(ArgumentError("CollisionalElectrostaticPIC requires Float32 or Float64"))
    work = _espic_collection(inner)
    work.coordinates === nothing ||
        throw(ArgumentError("CollisionalElectrostaticPIC requires native particle coordinates"))
    _particle_stored_zero(inner.n0) ||
        throw(ArgumentError("CollisionalElectrostaticPIC requires zero background charge"))
    work.neutrality === :require ||
        throw(ArgumentError("CollisionalElectrostaticPIC requires neutrality = :require"))
    return work
end

function _validate_collisional_espic_population_storage(species, grid::FourierGrid{D,T}) where {D,T}
    _espic_validate_collection_type(species, grid)
    for ps in species
        ps isa _ElectrostaticHostParticle{D,T} || throw(
            ArgumentError("CollisionalElectrostaticPIC requires ordinary Vector particle storage"),
        )
    end
    return nothing
end

function CollisionalElectrostaticPIC(
    inner::ElectrostaticPIC{D,T},
    species::AbstractVector;
    dt::Real,
    rng,
    coulomb_log,
    epsilon0::Real,
    weight_to_number::Real,
    u_floor::Real = 1e-3,
    angle_law::Symbol = :takizuka_abe,
    split::Symbol = :field_then_coulomb,
    source_accounting::Bool = false,
) where {D,T}
    _validate_collisional_espic_mode()
    work = _validate_collisional_espic_model(inner)
    _validate_collisional_espic_population_storage(species, inner.g)
    _espic_validate_species(inner, species)
    !inner.primed[] && _particle_stored_zero(inner.last_dt[]) ||
        throw(ArgumentError("construct collisional ES from an unprimed inner state"))
    h = _require_resolved_dt("collisional ES dt", _require_finite_positive_real("dt", dt, T), dt)
    policy = if split === :field_then_coulomb
        Val(:field_then_coulomb)
    elseif split === :coulomb_verlet_coulomb
        Val(:coulomb_verlet_coulomb)
    else
        throw(ArgumentError("unsupported collisional ES split policy"))
    end
    source_accounting &&
        split !== :coulomb_verlet_coulomb &&
        throw(ArgumentError("collisional ES source accounting requires the synchronous split"))
    epsilon = _require_finite_positive_real("epsilon0", epsilon0, T)
    number_scale = _require_finite_positive_real("weight_to_number", weight_to_number, T)
    isequal(epsilon, number_scale) ||
        throw(ArgumentError("collisional ES requires equal resolved epsilon0 and weight_to_number"))
    uf = _require_finite_positive_real("u_floor", u_floor, T)
    _coulomb_angle_law(angle_law)
    _validate_coulomb_logs(coulomb_log, length(species), T)
    logs = coulomb_log isa Real ? T(coulomb_log) : Matrix{T}(coulomb_log)
    rng isa Union{Random.Xoshiro,Random.MersenneTwister} ||
        throw(ArgumentError("CollisionalElectrostaticPIC requires Xoshiro or MersenneTwister"))
    _validate_collisional_rng(rng)
    accounting = source_accounting ? _ces_accounting(inner.g, rng) : nothing
    _validate_checkpoint_configuration((species = species,), inner, (rng,))
    populations = Vector{_ElectrostaticHostParticle{D,T}}(species)
    st = _collisional_espic_publish(
        inner,
        inner.g::FourierGrid{D,T},
        populations::Vector{_ElectrostaticHostParticle{D,T}},
        Tuple{Int,T,T}[(nparticles(ps), ps.q, ps.m) for ps in populations]::Vector{Tuple{Int,T,T}},
        work.charge_rtol::T,
        h,
        policy,
        logs,
        copy(logs)::typeof(logs),
        epsilon::T,
        number_scale::T,
        uf::T,
        angle_law,
        deepcopy(rng),
        CoulombCollisionWorkspace(populations, inner.g),
        accounting,
        Threads.Atomic{Bool}(false),
        :uninitialized,
        zero(T),
        0,
    )
    _validate_collisional_espic_binding(st, populations)
    return st
end

function _require_collisional_espic_metadata_independent(array, g)
    for metadata in (g.midx..., g.kfull..., g.ik..., g.kvec...)
        _particle_arrays_mightalias(array, metadata) &&
            throw(ArgumentError("collisional ES writes must not alias readonly grid metadata"))
    end
    return nothing
end

function _validate_collisional_espic_role_storage(st::CollisionalElectrostaticPIC)
    inner, g = st.inner, st.grid
    work = _espic_collection(inner)
    writers = (
        inner.E...,
        inner.ne,
        work.E...,
        work.ne,
        work.density,
        inner.Ep...,
        g.cbuf,
        g.tbuf,
        g.abuf,
        g.sbuf,
    )
    for a in eachindex(writers)
        _require_collisional_espic_metadata_independent(writers[a], g)
        for b = 1:(a-1)
            _particle_arrays_mightalias(writers[a], writers[b]) && throw(
                ArgumentError("collisional ES field, gather and FFT storage must be independent"),
            )
        end
    end
    for (a, ps) in enumerate(work.staged)
        _particle_components_mightalias(ps) &&
            throw(ArgumentError("collisional ES candidate components must be independent"))
        for b = 1:(a-1)
            _particle_sets_mightalias(ps, work.staged[b]) &&
                throw(ArgumentError("collisional ES candidate populations must be independent"))
        end
        for array in writers
            _mightalias_particle_storage(array, ps) &&
                throw(ArgumentError("collisional ES candidates must not alias solver storage"))
        end
    end
    # Particles, collision scratch and RNG caches also write during step/restore.
    for populations in (st.species, work.staged), ps in populations
        for array in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            _require_collisional_espic_metadata_independent(array, g)
        end
    end
    for population in st.workspace.populations
        for array in (population.velocity..., _coulomb_index_arrays(population)...)
            _require_collisional_espic_metadata_independent(array, g)
        end
    end
    for rng in (st.rng, st.candidate_rng), array in _collisional_rng_buffers(rng)
        _require_collisional_espic_metadata_independent(array, g)
    end
    return nothing
end

function _validate_collisional_espic_rngs(st::CollisionalElectrostaticPIC)
    _validate_collisional_rng_pair(st.rng, st.candidate_rng, "collisional ES")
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

function _validate_collisional_espic_binding(
    st::CollisionalElectrostaticPIC{D,T},
    species;
    values::Bool = true,
) where {D,T}
    _validate_collisional_espic_mode()
    st.split isa Union{Val{:field_then_coulomb},Val{:coulomb_verlet_coulomb}} ||
        throw(ArgumentError("unsupported collisional ES split policy"))
    st.phase in (:uninitialized, :ready) ||
        throw(ArgumentError("collisional ES state is in flight or has an invalid phase"))
    _validate_collisional_espic_population_storage(species, st.grid)
    length(species) == length(st.species) ||
        throw(ArgumentError("collisional ES species count is fixed"))
    for a in eachindex(st.species)
        ps = species[a]
        ps === st.species[a] ||
            throw(ArgumentError("collisional ES species identities and order are fixed"))
        nparticles(ps) == st.identities[a][1] ||
            throw(ArgumentError("collisional ES particle counts are fixed"))
        !values ||
            isequal((nparticles(ps), ps.q, ps.m), st.identities[a]) ||
            throw(ArgumentError("collisional ES charges and masses are fixed"))
    end
    st.inner.g === st.grid || throw(ArgumentError("collisional ES grid is fixed"))
    work = _validate_collisional_espic_model(st.inner)
    isequal(work.charge_rtol, st.charge_rtol) ||
        throw(ArgumentError("collisional ES field configuration is fixed"))
    isequal(st.coulomb_log, st.log_binding) ||
        throw(ArgumentError("collisional ES Coulomb logarithms are fixed"))
    _require_resolved_dt("collisional ES dt", _require_finite_positive_real("dt", st.dt, T))
    _require_finite_positive_real("epsilon0", st.epsilon0, T)
    _require_finite_positive_real("weight_to_number", st.weight_to_number, T)
    _require_finite_positive_real("u_floor", st.u_floor, T)
    isequal(st.epsilon0, st.weight_to_number) ||
        throw(ArgumentError("collisional ES requires equal resolved epsilon0 and weight_to_number"))
    _validate_coulomb_logs(st.coulomb_log, length(st.species), T)
    if values
        _espic_validate_species(st.inner, st.species)
        _validate_local_coulomb_species(st.species, st.grid)
    else
        _espic_validate_storage(st.inner, st.species)
    end
    _espic_validate_owner_types(work, st.species)
    if st.coulomb_log isa AbstractArray
        _particle_arrays_mightalias(st.coulomb_log, st.log_binding) &&
            throw(ArgumentError("collisional ES fixed logarithm storage must be independent"))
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
    _validate_collisional_espic_rngs(st)
    _validate_collisional_espic_role_storage(st)
    return nothing
end

function _validate_collisional_espic_history(
    st::CollisionalElectrostaticPIC{D,T},
    time,
    count,
    last_dt,
    primed,
    inner_dt,
) where {D,T}
    _validate_checkpoint_clock_state((time = time, step = count), T)
    last_dt isa T && isfinite(last_dt) ||
        throw(ArgumentError("collisional ES previous interval must be finite at grid precision"))
    if count == 0
        _particle_stored_zero(time) && _particle_stored_zero(last_dt) || throw(
            ArgumentError("unstepped collisional ES requires zero clock and timestep history"),
        )
    else
        zero(T) < last_dt <= time ||
            throw(ArgumentError("collisional ES clock must include its previous positive interval"))
        _require_resolved_dt("collisional ES timestep history", last_dt)
    end
    if count == 0 || _collisional_espic_synchronous(st)
        !primed && _particle_stored_zero(inner_dt) || throw(
            ArgumentError("collisional ES synchronous velocities require no leapfrog history"),
        )
        _resolved_step_clock_interval(time, count, last_dt) ||
            throw(ArgumentError("collisional ES last interval cannot reach its source clock"))
    else
        primed && isequal(last_dt, st.dt) && isequal(inner_dt, last_dt) ||
            throw(ArgumentError("collisional ES carried half phase requires its fixed timestep"))
        isequal(time, _fixed_step_replayed_time(st.dt, count)) ||
            throw(ArgumentError("collisional ES source clock differs from its fixed step history"))
    end
    return nothing
end

function _ces_validate_collision_work(active, receipts...)
    active && return nothing
    # The Verlet stage can still do work without any charged collision channel.
    zero_transfer = _ces_zero_work().opening_collision
    for work in receipts
        work === nothing && continue
        work.opening_collision == work.closing_collision == zero_transfer ||
            throw(ArgumentError("inactive collisional ES cannot record collision work"))
    end
    return nothing
end

function _validate_collisional_espic_boundary(st::CollisionalElectrostaticPIC)
    st.phase === :ready || throw(ArgumentError("initialize collisional ES before use"))
    inner = st.inner
    _espic_collection(inner).initialized[] ||
        throw(ArgumentError("collisional ES inner state must be initialized"))
    _espic_require_bound_species(_espic_collection(inner), st.species)
    ledger = st.accounting
    if ledger !== nothing
        initial, latest = ledger.initial, ledger.last
        last_work = latest === nothing ? nothing : latest.work
        initial !== nothing &&
            _dyadic_collision_budget(initial) &&
            _ces_valid_work(ledger.cumulative) &&
            (last_work === nothing || _ces_valid_work(last_work)) ||
            throw(ArgumentError("collisional ES work requires power-of-two denominators"))
        active = _coulomb_active(st.species, st.coulomb_log, typeof(st.dt))
        _ces_validate_collision_work(active, ledger.cumulative, last_work)
    end
    return _validate_collisional_espic_history(
        st,
        st.source_time,
        st.source_count,
        st.source_last_dt,
        inner.primed[],
        inner.last_dt[],
    )
end

function _acquire_collisional_espic!(st::CollisionalElectrostaticPIC)
    Threads.atomic_cas!(st.busy, false, true) &&
        throw(ArgumentError("concurrent or reentrant collisional ES operation"))
    return nothing
end

function init!(st::CollisionalElectrostaticPIC{D,T}, species::AbstractVector) where {D,T}
    _acquire_collisional_espic!(st)
    try
        _validate_collisional_espic_binding(st, species)
        # Canonical init publishes fields before rebinding owners. Reserve all
        # reference capacity first; only compatible ordinary writes then follow.
        sizehint!(_espic_collection(st.inner).owners, length(st.species); shrink = false)
        ledger = st.accounting
        if ledger === nothing
            init_espic!(st.inner, st.species)
        else
            work = _espic_collection(st.inner)
            _espic_collection_fields!(st.inner, st.species)
            initial = _ces_budget(st.species, _ces_field_energy(st.grid, work.E))
            _espic_publish_initialized!(st.inner, work, st.species)
            _ces_accounting_init!(ledger, initial)
        end
        st.source_time = zero(T)
        st.source_count = 0
        st.source_last_dt = zero(T)
        st.phase = :ready
        return st
    finally
        st.busy[] = false
    end
end

function _collisional_espic_scatter_candidate!(st, work, h, rng = st.candidate_rng)
    collide_coulomb!(
        work.staged,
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
    for ps in work.staged
        _require_finite_particle_velocities(ps, "collisional ES output")
    end
    return nothing
end

function _collisional_espic_forward_kick!(ps::ParticleSet, electric, h)
    factor = _validated_boris_factor(ps)
    # The canonical affine kick subtracts the supplied interval. Its
    # negative interval adds the forward impulse, retaining original q/m.
    _espic_prime!(ps, electric, -h, factor, -h * _boris_native_factor(factor), Val(true))
    _require_finite_particle_velocities(ps, "collisional ES electric half kick")
    return nothing
end

function _collisional_espic_forward_kick!(
    inner::ElectrostaticPIC{D,T},
    staged,
    field,
    h::T,
) where {D,T}
    for ps in staged
        _resize_espic_particle_workspaces!(inner, nparticles(ps))
        gather_vector!(inner.Ep, field, ps, inner.g, inner.shape)
        _collisional_espic_forward_kick!(ps, inner.Ep, h)
    end
    return nothing
end

function _collisional_espic_verlet_drift!(species, lengths::NTuple{D,T}, h::T) where {D,T}
    lower = ntuple(_ -> zero(T), Val(D))
    for ps in species
        for d = 1:D, p in eachindex(ps.weight)
            ps.x[d][p] = _coordinate_eval(Val(true), ps.x[d][p], ps.v[d][p], h)
        end
        apply_periodic!(ps, lower, lengths)
    end
    return nothing
end

function _collisional_espic_verlet_candidate!(
    st::CollisionalElectrostaticPIC{D,T},
    work,
    h,
    active,
    species = st.species,
    electric = st.inner.E,
    rng = st.candidate_rng,
) where {D,T}
    inner, grid = st.inner, st.grid
    account = st.accounting !== nothing
    half = h / 2
    _pic_prepare_species_stages!(work.staged, species)
    old_field = account ? _ces_field_energy(grid, electric) : nothing
    before = account ? _ces_budget(work.staged, old_field) : nothing
    active && _collisional_espic_scatter_candidate!(st, work, half, rng)
    after_opening = account && active ? _ces_budget(work.staged, old_field) : before
    _collisional_espic_forward_kick!(inner, work.staged, electric, half)
    _collisional_espic_verlet_drift!(work.staged, grid.L, h)
    _espic_collection_fields!(inner, work.staged)
    _collisional_espic_forward_kick!(inner, work.staged, work.E, half)
    new_field = account ? _ces_field_energy(grid, work.E) : nothing
    before_closing = account ? _ces_budget(work.staged, new_field) : nothing
    active && _collisional_espic_scatter_candidate!(st, work, half, rng)
    account || return nothing
    after = active ? _ces_budget(work.staged, new_field) : before_closing
    transfer = (
        opening_collision = _ces_budget_op(-, after_opening, before),
        verlet = _ces_budget_op(-, before_closing, after_opening),
        closing_collision = _ces_budget_op(-, after, before_closing),
    )
    return (; before, work = transfer)
end

function step!(
    st::CollisionalElectrostaticPIC{D,T},
    species::AbstractVector,
    dt::Real = st.dt,
) where {D,T}
    h = _require_resolved_dt(
        "collisional ES step!",
        _validated_nonnegative_dt(T, dt; name = "collisional ES step!"),
    )
    _particle_stored_zero(h) &&
        !iszero(dt) &&
        throw(ArgumentError("nonzero collisional ES dt must not underflow at grid precision"))
    _require_original_dt("collisional ES step!", h, dt)
    _acquire_collisional_espic!(st)
    try
        _validate_collisional_espic_binding(st, species)
        _validate_collisional_espic_boundary(st)
        all(a -> all(isfinite, a), st.inner.E) ||
            throw(ArgumentError("collisional ES field must be finite"))
        _particle_stored_zero(h) && return st
        synchronous = _collisional_espic_synchronous(st)
        synchronous ||
            isequal(h, st.dt) ||
            throw(ArgumentError("collisional ES step! requires its fixed dt"))
        next_time, next_count = _validated_step_clock(st.source_time, st.source_count, h)
        active = _collisional_active(st.coulomb_log)
        active && copy!(st.candidate_rng, st.rng)
        previous_phase = st.phase
        st.phase = :inflight
        completed = false
        try
            work = _espic_collection(st.inner)
            ledger = st.accounting
            accounting = if ledger !== nothing
                input = _ces_capture_opening(st)
                staged = _collisional_espic_verlet_candidate!(st, work, h, active)
                _ces_accounting_candidate(ledger, input, staged, h)
            elseif synchronous
                _collisional_espic_verlet_candidate!(st, work, h, active)
                nothing
            else
                _espic_collection_advance_candidate!(st.inner, st.species, work, h)
                active && _collisional_espic_scatter_candidate!(st, work, h)
                nothing
            end
            active && _validate_collisional_rng(st.candidate_rng)
            # All candidate arithmetic, dimensions and RNG structure passed.
            # Fixed-size stock copying and typed assignments cannot discover a
            # new expected input error after the first public RNG/physical store.
            active && copy!(st.rng, st.candidate_rng)
            _espic_collection_publish!(
                st.inner,
                st.species,
                work,
                synchronous ? zero(T) : h;
                primed = !synchronous,
            )
            st.source_time = next_time
            st.source_count = next_count
            st.source_last_dt = h
            ledger === nothing || _ces_publish_accounting!(ledger, accounting)
            completed = true
            return st
        finally
            st.phase = completed ? :ready : previous_phase
        end
    finally
        st.busy[] = false
    end
end

function electrostatic_diagnostics(st::CollisionalElectrostaticPIC, species::AbstractVector)
    _acquire_collisional_espic!(st)
    try
        _validate_collisional_espic_binding(st, species)
        _validate_collisional_espic_boundary(st)
        synchronous = _collisional_espic_synchronous(st)
        d = merge(
            electrostatic_diagnostics(st.inner, st.species),
            (
                split_policy = synchronous ? :coulomb_verlet_coulomb : :field_then_coulomb,
                source_time = st.source_time,
                source_count = st.source_count,
            ),
        )
        synchronous && (d = merge(d, (source_last_dt = st.source_last_dt,)))
        ledger = st.accounting
        ledger === nothing && return d
        last = ledger.last === nothing ? nothing : ledger.last.work
        source = deepcopy((; initial = ledger.initial, last, cumulative = ledger.cumulative))
        return merge(d, (source_accounting = source,))
    finally
        st.busy[] = false
    end
end

# The rng/candidate_rng pair shares field type R; taking the owned RNG as a
# type parameter inside a non-inlined publisher keeps the two values type-
# linked for inference where the caller-side deepcopy union would split.
@noinline function _collisional_espic_publish(
    inner,
    grid,
    populations,
    identities,
    rtol,
    h,
    split,
    logs,
    logs_copy,
    epsilon,
    number_scale,
    uf,
    angle_law,
    owned_rng::R,
    workspace,
    accounting,
    atomic,
    label,
    zero_dt,
    step_count,
) where {R}
    return CollisionalElectrostaticPIC(
        inner,
        grid,
        populations,
        identities,
        rtol,
        h,
        split,
        logs,
        logs_copy,
        epsilon,
        number_scale,
        uf,
        angle_law,
        owned_rng,
        deepcopy(owned_rng)::R,
        workspace,
        accounting,
        atomic,
        label,
        zero_dt,
        step_count,
        zero_dt,
    )
end
