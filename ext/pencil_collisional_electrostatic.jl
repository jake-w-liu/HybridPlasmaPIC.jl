# Distinct from the existing ES/EM/hybrid collision families. Within the
# symmetric family, counter steps interleave opening and closing ordinals.
const _PENCIL_CES_SYMMETRIC_STAGES = (family = UInt64(4), opening = UInt64(0), closing = UInt64(1))

const _PencilCESAcceptedWork = @NamedTuple{
    before::HybridPlasmaPIC._CollisionalESBudget,
    after::HybridPlasmaPIC._CollisionalESBudget,
    work::HybridPlasmaPIC._CollisionalESWork,
}

# Actual-pencil ES/Coulomb composition; collision physics stays in coulomb_local.jl.
mutable struct DistributedCollisionalElectrostaticPIC{T,S,P,R,L,G}
    const inner::S
    const g::G
    const species::Vector{P}
    const identities::Vector{Tuple{T,T}}
    const charge_rtol::T
    const dt::T
    const step_policy::Symbol
    const split_policy::Symbol
    const coulomb_log::L
    const log_binding::L
    const epsilon0::T
    const weight_to_number::T
    const u_floor::T
    const rng::R
    const candidate_rng::R
    const collision_seed::Union{Nothing,UInt64}
    const stream_policy::Symbol
    const workspace::HybridPlasmaPIC.CoulombCollisionWorkspace{T}
    const busy::Base.Threads.Atomic{Bool}
    phase::Symbol
    source_time::T
    source_count::Int
    source_elapsed::Rational{BigInt}
    collision_epoch::UInt64
    source_last_dt::T
    last_work::Union{Nothing,_PencilCESAcceptedWork}
end

_pencil_ces_symmetric(st) = st.split_policy === :coulomb_verlet_coulomb

function _pencil_ces_stage_step(step, ordinal)
    return Base.checked_add(Base.checked_mul(UInt64(2), UInt64(step - 1)), ordinal)
end

function _pencil_ces_validate_stage_count(st, count)
    if !iszero(count) && st.stream_policy === _PENCIL_PHILOX_COLLISION_POLICY
        key = _pencil_ces_stage_step(count, _PENCIL_CES_SYMMETRIC_STAGES.closing)
        HybridPlasmaPIC._counter_cell_word("symmetric closing source step", key, 0)
    end
    return nothing
end

function _pencil_ces_validate_work(work, count)
    if iszero(count)
        work === nothing ||
            throw(ArgumentError("unstepped symmetric collisional ES cannot carry work"))
        return nothing
    end
    work isa _PencilCESAcceptedWork ||
        throw(ArgumentError("symmetric collisional ES requires exact accepted work"))
    for budget in (work.before, work.after, values(work.work)...)
        HybridPlasmaPIC._open_hall_finite_scalars((budget.energy, budget.momentum))
    end
    opening_energy = work.before.energy + work.work.opening_collision.energy
    closing_energy = opening_energy + work.work.verlet.energy
    expected =
        HybridPlasmaPIC._ces_budget_op(+, work.before, HybridPlasmaPIC._ces_total_work(work.work))
    all(>=(0), (work.before.energy, opening_energy, closing_energy, work.after.energy)) &&
        work.after == expected ||
        throw(ArgumentError("symmetric collisional ES work does not close its exact budgets"))
    return nothing
end

function _pencil_ces_validate_symmetric_phase(st, time::T, count, interval, elapsed, work) where {T}
    HybridPlasmaPIC._validate_checkpoint_clock_state((time = time, step = count), T)
    interval isa T && isfinite(interval) || throw(
        ArgumentError("symmetric collisional ES last interval must use finite grid precision"),
    )
    if iszero(count)
        iszero(time) && iszero(interval) || throw(
            ArgumentError("unstepped symmetric collisional ES requires zero clock and interval"),
        )
    else
        0 < interval <= time ||
            throw(ArgumentError("symmetric collisional ES clock must include its last interval"))
        HybridPlasmaPIC._require_resolved_dt("symmetric collisional ES history", interval)
    end
    if st.step_policy === :variable
        _pencil_collision_validate_elapsed(st, elapsed, time, count, interval)
    elseif !iszero(count)
        isequal(interval, st.dt) ||
            throw(ArgumentError("symmetric collisional ES last interval differs from fixed dt"))
    end
    _pencil_ces_validate_stage_count(st, count)
    _pencil_ces_validate_work(work, count)
    return nothing
end

function _pencil_ces_roles(st, extra = ())
    inner, g = st.inner, st.g
    writers = Any[
        parent(a) for a in (
            inner.E...,
            inner.rho,
            inner._candidate_E...,
            inner._candidate_rho,
            g.physical,
            g.spectral,
            g.spectral_work...,
            g.staging,
            g.staging_work...,
        )
    ]
    readonly = (
        g.midx...,
        g.kfull...,
        g.ik...,
        g.kvec...,
        inner._layout.by_rank,
        inner._layout.partitions...,
        inner._layout.starts...,
        inner._layout.lookup,
        inner._species_scalars,
        st.identities,
    )
    return _pencil_collision_roles(st, writers, readonly, extra)
end

function _pencil_ces_binding(
    st::DistributedCollisionalElectrostaticPIC{T},
    species;
    values = true,
) where {T}
    inner = st.inner
    _pencil_es_mode(T)
    (!values || st.phase !== :uninitialized || iszero(st.collision_epoch)) ||
        throw(ArgumentError("uninitialized collisional PIC requires a zero collision epoch"))
    st.g === inner.g || throw(ArgumentError("distributed collisional ES grid is fixed"))
    (!values || st.phase in (:uninitialized, :ready)) ||
        throw(ArgumentError("invalid distributed collisional ES phase"))
    st.step_policy in (:fixed, :variable) ||
        throw(ArgumentError("distributed collisional ES step policy differs"))
    st.split_policy in (:field_then_coulomb, :coulomb_verlet_coulomb) &&
        (!_pencil_ces_symmetric(st) || st.collision_seed !== nothing) || throw(
        ArgumentError("symmetric distributed collisional ES requires a global collision seed"),
    )
    _pencil_es_storage(inner)
    _pencil_es_species(inner, species; bound = true, values, factors = values)
    length(species) == length(st.species) == length(st.identities) ||
        throw(ArgumentError("distributed collisional ES ordered species are fixed"))
    for a in eachindex(species)
        species[a] === st.species[a] && isequal(inner._species_scalars[a], st.identities[a]) ||
            throw(ArgumentError("distributed collisional ES owners and q/m are fixed"))
    end
    HybridPlasmaPIC._particle_stored_zero(inner.background_charge) &&
        inner.neutrality === :require &&
        inner.grid_dc === :project &&
        isequal(inner.charge_rtol, st.charge_rtol) || throw(
        ArgumentError(
            "distributed collisional ES requires fixed zero-background neutral/projected ES",
        ),
    )
    HybridPlasmaPIC._require_resolved_dt(
        "distributed collisional ES dt",
        HybridPlasmaPIC._require_finite_positive_real("dt", st.dt, T),
    )
    HybridPlasmaPIC._require_finite_positive_real("epsilon0", st.epsilon0, T)
    HybridPlasmaPIC._require_finite_positive_real("weight_to_number", st.weight_to_number, T)
    HybridPlasmaPIC._require_finite_positive_real("u_floor", st.u_floor, T)
    isequal(st.epsilon0, st.weight_to_number) || throw(
        ArgumentError(
            "distributed collisional ES requires equal resolved epsilon0 and weight_to_number",
        ),
    )
    isequal(st.coulomb_log, st.log_binding) ||
        throw(ArgumentError("distributed collisional ES logs are fixed"))
    HybridPlasmaPIC._validate_coulomb_logs(st.coulomb_log, length(species), T)
    for width in st.g.dx
        HybridPlasmaPIC._require_finite_positive_real("grid cell width", width, T)
    end
    values && HybridPlasmaPIC._validate_local_coulomb_species(species, Val(3), T)
    HybridPlasmaPIC._validate_coulomb_workspace(
        st.workspace,
        species,
        T,
        _pencil_collision_cells(inner),
        st.coulomb_log,
    )
    rng_roots =
        values ? (st.rng, st.candidate_rng) :
        (_pencil_collision_rng_buffers(st.rng), _pencil_collision_rng_buffers(st.candidate_rng))
    _pencil_collision_configuration(
        inner,
        (st.species, st.identities, st.busy, st.workspace, rng_roots),
        (st.coulomb_log, st.log_binding),
    )
    _pencil_collision_configuration(
        inner,
        (st.species, st.identities, st.busy, st.coulomb_log, st.log_binding, rng_roots),
        (st.workspace,),
    )
    _pencil_collision_rngs(st; values)
    _pencil_ces_roles(st)
    return nothing
end

function _pencil_ces_boundary(st)
    inner = st.inner
    st.phase === :ready && inner.initialized[] ||
        throw(ArgumentError("initialize distributed collisional ES before use"))
    _pencil_es_phase(inner)
    if _pencil_ces_symmetric(st)
        iszero(inner.step[]) ||
            throw(ArgumentError("symmetric collisional ES requires an unadvanced field holder"))
        _pencil_ces_validate_symmetric_phase(
            st,
            st.source_time,
            st.source_count,
            st.source_last_dt,
            st.source_elapsed,
            st.last_work,
        )
        _finite_vector_magnitude(inner.E)
        _finite_magnitude(inner.rho)
        return nothing
    end
    isequal(st.source_time, inner.time[]) && st.source_count == inner.step[] || throw(
        ArgumentError("distributed collisional ES source ledger differs from its inner clock"),
    )
    _pencil_collision_validate_count(st, st.source_count)
    if st.step_policy === :variable
        _pencil_collision_validate_elapsed(
            st,
            st.source_elapsed,
            st.source_time,
            st.source_count,
            inner.last_dt[],
        )
    else
        (inner.step[] == 0 || isequal(inner.last_dt[], st.dt)) || throw(
            ArgumentError("distributed collisional ES carried interval differs from fixed dt"),
        )
    end
    _finite_vector_magnitude(inner.E)
    _finite_magnitude(inner.rho)
    return nothing
end

function _pencil_ces_config(st)
    return (
        _pencil_es_bound_config(st.inner; allow_tsc = true),
        st.dt,
        st.step_policy,
        st.split_policy,
        st.coulomb_log,
        st.epsilon0,
        st.weight_to_number,
        st.u_floor,
        _pencil_collision_stream_config(st.rng, st.collision_seed, st.stream_policy),
        HybridPlasmaPIC._collisional_runtime(),
    )
end

function _pencil_ces_agreement(
    st,
    species,
    context;
    ready = true,
    values = true,
    initializing = false,
)
    return _agree_configuration(st.g.fft.comm, context) do
        _pencil_ces_binding(st, species; values)
        ready && _pencil_ces_boundary(st)
        clock = ready ? (st.phase, st.source_time, st.source_count, st.collision_epoch) : ()
        if ready && _pencil_ces_symmetric(st)
            clock = (clock..., st.source_last_dt, st.source_elapsed, st.last_work)
        elseif ready && st.step_policy === :variable
            clock = (clock..., st.inner.last_dt[], st.source_elapsed)
        end
        epoch = initializing ? _pencil_collision_next_epoch(st) : zero(UInt64)
        (_pencil_ces_config(st), clock, epoch)
    end
end

"""
    distributed_collisional_electrostatic_pic(inner, species; dt, rng=nothing, collision_seed=nothing,
        coulomb_log, epsilon0, weight_to_number, u_floor=1e-3, step_policy=:fixed,
        split_policy=:field_then_coulomb,
        collision_stream=:sha256_cell_channel_counter_v1)

Collective 3D actual-pencil ES/Coulomb composition. Use `step_policy=:variable`
to accept positive resolved intervals up to `dt`. Each accepted interval is
the duration of both the field map and its endpoint Coulomb source.
The default requires a fixed interval. The inner
field model may use CIC, TSC or PCS. Positive-weight particles still collide in
their canonical periodic floor cell on the migrated owner. Uses all-mobile
ordinary Vector species, zero background, physical neutrality and explicit
grid DC projection. Required positive resolved epsilon0 and weight_to_number
must be equal. Each rank owns a deeply detached Xoshiro or MersenneTwister; provide the
same algorithm and independently chosen states. Alternatively, supply one
shared `collision_seed` in place of `rng` and stable rank-independent IDs.
Seeded runs can select `collision_stream=:philox4x32_10_cell_channel_counter_v1`.
Set `split_policy=:coulomb_verlet_coulomb` with a global seed to use
integer-time velocities and symmetric collision half steps around velocity
Verlet. This wrapper owns the physical clock and uses the unprimed inner
model for field storage. Both policies borrow the inner model/grid/communicator
exclusively.
See docs/DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md and
docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md.
"""
function HybridPlasmaPIC.distributed_collisional_electrostatic_pic(
    inner::DistributedElectrostaticPIC{T},
    species;
    dt,
    rng = nothing,
    collision_seed = nothing,
    collision_stream = _PENCIL_GLOBAL_COLLISION_POLICY,
    coulomb_log,
    epsilon0,
    weight_to_number,
    u_floor = 1e-3,
    step_policy = :fixed,
    split_policy = :field_then_coulomb,
) where {T}
    context = "Distributed collisional ES construction"
    _pencil_es_agreement(inner, species, context; ready = false, allow_tsc = true)
    parameters = _agree_configuration(inner.g.fft.comm, context) do
        _pencil_pic_phase_values(
            inner.initialized[],
            inner.primed[],
            inner.last_dt[],
            inner.time[],
            inner.step[],
        )
        inner.step[] == 0 ||
            throw(ArgumentError("construct collisional ES before inner stepping"))
        HybridPlasmaPIC._particle_stored_zero(inner.background_charge) &&
            inner.neutrality === :require || throw(
            ArgumentError(
                "distributed collisional ES requires zero background and neutrality=:require",
            ),
        )
        h = HybridPlasmaPIC._require_resolved_dt(
            context,
            HybridPlasmaPIC._require_finite_positive_real("dt", dt, T),
        )
        step_policy isa Symbol && step_policy in (:fixed, :variable) || throw(
            ArgumentError("distributed collisional ES step policy must be :fixed or :variable"),
        )
        ep = HybridPlasmaPIC._require_finite_positive_real("epsilon0", epsilon0, T)
        ns = HybridPlasmaPIC._require_finite_positive_real("weight_to_number", weight_to_number, T)
        isequal(ep, ns) ||
            throw(ArgumentError("epsilon0 and weight_to_number must resolve equally"))
        uf = HybridPlasmaPIC._require_finite_positive_real("u_floor", u_floor, T)
        HybridPlasmaPIC._validate_coulomb_logs(coulomb_log, length(species), T)
        seed = _pencil_collision_resolve_seed(rng, collision_seed)
        split_policy isa Symbol &&
            split_policy in (:field_then_coulomb, :coulomb_verlet_coulomb) ||
            throw(ArgumentError("unknown distributed collisional ES split policy"))
        split_policy === :coulomb_verlet_coulomb &&
            seed === nothing &&
            throw(ArgumentError("symmetric distributed collisional ES requires collision_seed"))
        stream =
            _pencil_collision_stream_policy(collision_stream, seed, inner.g, length(species))
        _pencil_collision_configuration(inner, (species, coulomb_log), (rng,))
        _pencil_collision_configuration(inner, (species, rng), (coulomb_log,))
        logs = coulomb_log isa Real ? T(coulomb_log) : Matrix{T}(coulomb_log)
        return (;
            h,
            ep,
            ns,
            uf,
            logs,
            seed,
            stream,
            step_policy,
            split_policy,
            stream_config = _pencil_collision_stream_config(rng, seed, stream),
            runtime = HybridPlasmaPIC._collisional_runtime(),
        )
    end
    return HybridPlasmaPIC._mpi_collective_stage(
        inner.g.fft.comm,
        context,
        "composition allocation",
    ) do
        (; h, ep, ns, uf, logs, seed, stream, step_policy, split_policy) = parameters
        populations = _PencilParticle{T}[ps for ps in species]
        owned_rng = deepcopy(rng)
        st = DistributedCollisionalElectrostaticPIC(
            inner,
            inner.g,
            populations,
            copy(inner._species_scalars),
            inner.charge_rtol,
            h,
            step_policy,
            split_policy,
            logs,
            copy(logs),
            ep,
            ns,
            uf,
            owned_rng,
            deepcopy(owned_rng),
            seed,
            stream,
            HybridPlasmaPIC._coulomb_workspace(populations, T, _pencil_collision_cells(inner)),
            Base.Threads.Atomic{Bool}(false),
            :uninitialized,
            zero(T),
            0,
            zero(Rational{BigInt}),
            zero(UInt64),
            zero(T),
            nothing,
        )
        _pencil_ces_binding(st, species)
        st
    end
end

function HybridPlasmaPIC.init!(st::DistributedCollisionalElectrostaticPIC{T}, species) where {T}
    context = "Distributed collisional ES initialization"
    return _pencil_collision_operation(st, context) do
        _, _, next_epoch =
            _pencil_ces_agreement(st, species, context; ready = false, initializing = true)
        initial_time, initial_count, initial_elapsed = zero(T), 0, zero(Rational{BigInt})
        HybridPlasmaPIC.init_espic!(st.inner, species)
        st.source_time = initial_time
        st.source_count = initial_count
        st.source_elapsed = initial_elapsed
        st.collision_epoch = next_epoch
        st.source_last_dt = zero(T)
        st.last_work = nothing
        st.phase = :ready
        st
    end
end

function _pencil_ces_collision_candidate!(st, species, half, key, extra)
    T = eltype(st.g.L)
    HybridPlasmaPIC._validate_local_coulomb_species(species, Val(3), T)
    HybridPlasmaPIC._validate_coulomb_workspace(
        st.workspace,
        species,
        T,
        _pencil_collision_cells(st.inner),
        st.coulomb_log,
    )
    _pencil_ces_roles(st, extra)
    active = HybridPlasmaPIC._coulomb_active(species, st.coulomb_log, T)
    _pencil_collision_apply!(st, species, half, key, _PENCIL_CES_SYMMETRIC_STAGES.family, active)
    return active
end

_pencil_ces_local_field_energy(st, electric) =
    HybridPlasmaPIC._ces_field_energy(st.g, map(parent, electric))

function _pencil_ces_verlet_candidate!(st, species, h, next_step, context)
    inner, g = st.inner, st.g
    comm, layout, shape = g.fft.comm, inner._layout, inner.shape
    stages = _PENCIL_CES_SYMMETRIC_STAGES
    half = h / 2
    opening_key = _pencil_ces_stage_step(next_step, stages.opening)
    closing_key = _pencil_ces_stage_step(next_step, stages.closing)
    staged = _pencil_es_stages!(inner, species, context)
    opening_budget, after_opening =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "opening Coulomb half step") do
            field = _pencil_ces_local_field_energy(st, inner.E)
            local_before = HybridPlasmaPIC._ces_budget(staged, field)
            active = _pencil_ces_collision_candidate!(st, staged, half, opening_key, ())
            local_after = active ? HybridPlasmaPIC._ces_budget(staged, field) : local_before
            return local_before, local_after
        end
    opening_field = _pencil_gather(inner.E, staged, g, layout, context; shape)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "opening Verlet kick and drift") do
        for (ps, electric) in zip(staged, opening_field)
            HybridPlasmaPIC._collisional_espic_forward_kick!(ps, electric, half)
        end
        HybridPlasmaPIC._collisional_espic_verlet_drift!(staged, g.L, h)
    end
    prepared = _pencil_migrate(staged, g, layout, context)
    _pencil_es_fields!(inner, prepared, context)
    closing_field = _pencil_gather(inner._candidate_E, prepared, g, layout, context; shape)
    before_closing, after = HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "closing Verlet kick and Coulomb half step",
    ) do
        for (ps, electric) in zip(prepared, closing_field)
            HybridPlasmaPIC._collisional_espic_forward_kick!(ps, electric, half)
        end
        field = _pencil_ces_local_field_energy(st, inner._candidate_E)
        local_before = HybridPlasmaPIC._ces_budget(prepared, field)
        active = _pencil_ces_collision_candidate!(st, prepared, half, closing_key, prepared)
        local_after = active ? HybridPlasmaPIC._ces_budget(prepared, field) : local_before
        return local_before, local_after
    end
    z = zero(Rational{BigInt})
    zero_budget = (energy = z, momentum = (z, z, z))
    combine(a, b) = map((x, y) -> HybridPlasmaPIC._ces_budget_op(+, x, y), a, b)
    opening, scattered, advanced, closing = _pencil_exact_sum(
        comm,
        context,
        "local Verlet and Coulomb budgets",
        "global Verlet and Coulomb budgets",
        ntuple(_ -> zero_budget, Val(4)),
        combine,
    ) do
        opening_budget, after_opening, before_closing, after
    end
    work = (
        opening_collision = HybridPlasmaPIC._ces_budget_op(-, scattered, opening),
        verlet = HybridPlasmaPIC._ces_budget_op(-, advanced, scattered),
        closing_collision = HybridPlasmaPIC._ces_budget_op(-, closing, advanced),
    )
    return prepared, (before = opening, after = closing, work = work)
end

function _pencil_ces_step_symmetric!(st, species, h, next_time, next_step, next_elapsed, context)
    prepared, accepted = _pencil_ces_verlet_candidate!(st, species, h, next_step, context)
    scalars = _pencil_es_final(st.inner, species, prepared, context)
    HybridPlasmaPIC._mpi_collective_stage(
        st.g.fft.comm,
        context,
        "synchronous publication preflight",
    ) do
        _pencil_ces_binding(st, species)
        _pencil_ces_roles(st, prepared)
        _pencil_ces_validate_symmetric_phase(st, next_time, next_step, h, next_elapsed, accepted)
        st.last_work === nothing ||
            accepted.before == st.last_work.after ||
            throw(
                ArgumentError(
                    "symmetric collisional ES opening budget differs from its prior endpoint",
                ),
            )
    end
    _pencil_es_commit!(st.inner, species, prepared, scalars)
    st.source_time = next_time
    st.source_count = next_step
    st.source_elapsed = next_elapsed
    st.source_last_dt = h
    st.last_work = accepted
    return st
end

function HybridPlasmaPIC.step!(st::DistributedCollisionalElectrostaticPIC{T}, species, dt) where {T}
    context = "Distributed collisional ES step"
    return _pencil_collision_operation(st, context) do
        _pencil_ces_agreement(st, species, context)
        h, next_time, next_step, next_elapsed = _agree_configuration(st.g.fft.comm, context) do
            proposed = _pencil_collision_step_clock(st, dt, T, context)
            _pencil_ces_symmetric(st) && _pencil_ces_validate_stage_count(st, proposed[3])
            proposed
        end
        HybridPlasmaPIC._mpi_collective_stage(st.g.fft.comm, context, "current ownership") do
            _pencil_owned_particles(species, st.g, st.inner._layout)
            _pencil_collision_cell_admission(st.inner, species)
        end
        HybridPlasmaPIC._particle_stored_zero(h) && return st
        if _pencil_ces_symmetric(st)
            return _pencil_ces_step_symmetric!(
                st,
                species,
                h,
                next_time,
                next_step,
                next_elapsed,
                context,
            )
        end
        active = HybridPlasmaPIC._mpi_collective_stage(
            st.g.fft.comm,
            context,
            "collision preparation",
        ) do
            active = HybridPlasmaPIC._coulomb_active(species, st.coulomb_log, T)
            _pencil_collision_prepare_rng!(st, active)
            active
        end
        prepared = _pencil_es_advance_candidate!(st.inner, species, h, context; allow_tsc = true)
        HybridPlasmaPIC._mpi_collective_stage(
            st.g.fft.comm,
            context,
            "local collision candidate",
        ) do
            HybridPlasmaPIC._validate_local_coulomb_species(prepared, Val(3), T)
            HybridPlasmaPIC._validate_coulomb_workspace(
                st.workspace,
                prepared,
                T,
                _pencil_collision_cells(st.inner),
                st.coulomb_log,
            )
            _pencil_ces_roles(st, prepared)
            _pencil_collision_apply!(st, prepared, h, next_step, UInt64(1), active)
        end
        scalars = _pencil_es_final(st.inner, species, prepared, context)
        HybridPlasmaPIC._mpi_collective_stage(
            st.g.fft.comm,
            context,
            "complete publication preflight",
        ) do
            _pencil_ces_binding(st, species)
            _pencil_ces_roles(st, prepared)
        end
        _pencil_collision_commit_rng!(st, active)
        _pencil_es_commit!(
            st.inner,
            species,
            prepared,
            scalars;
            dt = h,
            clock = (next_time, next_step),
        )
        st.inner.primed[] = true
        st.source_time = next_time
        st.source_count = next_step
        st.source_elapsed = next_elapsed
        st.phase = :ready
        st
    end
end

function HybridPlasmaPIC.electrostatic_diagnostics(
    st::DistributedCollisionalElectrostaticPIC,
    species,
)
    context = "Distributed collisional ES diagnostics"
    return _pencil_collision_operation(st, context) do
        _pencil_ces_agreement(st, species, context)
        result = merge(
            HybridPlasmaPIC.electrostatic_diagnostics(st.inner, species),
            _pencil_collision_diagnostics(st),
        )
        if _pencil_ces_symmetric(st)
            result = merge(
                result,
                (
                    time = st.source_time,
                    step = st.source_count,
                    split_policy = st.split_policy,
                    velocity_phase = :synchronous_integer,
                    collision_stage_keys = _PENCIL_CES_SYMMETRIC_STAGES,
                    collision_last_duration = st.source_last_dt,
                    last_work = deepcopy(st.last_work),
                ),
            )
        end
        st.step_policy === :fixed && return result
        return merge(
            result,
            (
                exact_source_time = deepcopy(st.source_elapsed),
                collision_last_duration = _pencil_ces_symmetric(st) ? st.source_last_dt :
                                          st.inner.last_dt[],
            ),
        )
    end
end
