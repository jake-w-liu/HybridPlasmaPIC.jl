# Actual-pencil EM/Coulomb composition; collision physics stays in coulomb_local.jl.
const _PENCIL_CEM_ENDPOINT_STAGES = (opening = UInt64(7), closing = UInt64(8))
const _PencilCEMBudget = HybridPlasmaPIC._CollisionalESBudget
const _PencilCEMHalfWork = @NamedTuple{synchronous::_PencilCEMBudget, carried::_PencilCEMBudget}
const _PencilCEMEndpointWork = @NamedTuple{
    opening::_PencilCEMHalfWork,
    closing::_PencilCEMHalfWork,
    previous::_PencilCEMHalfWork,
    cumulative::_PencilCEMHalfWork,
    closing_before::Union{Nothing,_PencilCEMBudget},
}

mutable struct DistributedCollisionalEMPIC{T,S,P,R,L,G}
    const inner::S
    const g::G
    const species::Vector{P}
    const identities::Vector{Tuple{T,T}}
    const mobile_binding::Tuple{Vararg{Bool}}
    const c::T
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
    source_previous_time::T
    collision_epoch::UInt64
    endpoint_work::_PencilCEMEndpointWork
end

_pencil_cem_symmetric(st) = st.split_policy === :coulomb_field_coulomb
_pencil_cem_witnesses_clock(st) = st.inner.n_sub > 1 && st.step_policy === :variable
_pencil_cem_records_work(st) = _pencil_cem_symmetric(st) || st.inner.n_sub > 1

include("pencil_collisional_empic_clock.jl")
include("pencil_collisional_empic_split.jl")

function _pencil_cem_roles(st, extra = ())
    inner, g = st.inner, st.g
    writers = Any[
        parent(a) for a in (
            _pencil_empic_arrays(inner)...,
            inner._source_spectral,
            g.physical,
            g.spectral,
            g.spectral_work...,
            g.staging,
            g.staging_work...,
        )
    ]
    append!(writers, _pencil_empic_midpoints(inner))
    push!(writers, inner._population_counts)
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
        inner.mobile,
        st.identities,
    )
    return _pencil_collision_roles(st, writers, readonly, extra)
end

function _pencil_cem_binding(
    st::DistributedCollisionalEMPIC{T},
    species;
    values = true,
    counts = true,
) where {T}
    inner = st.inner
    _pencil_empic_mode(T)
    (!values || st.phase !== :uninitialized || iszero(st.collision_epoch)) ||
        throw(ArgumentError("uninitialized collisional PIC requires a zero collision epoch"))
    st.g === inner.g || throw(ArgumentError("distributed collisional EMPIC grid is fixed"))
    HybridPlasmaPIC._collisional_empic_matching_mobility(inner.mobile, st.mobile_binding) ||
        throw(ArgumentError("distributed collisional EMPIC mobility is fixed"))
    (!values || st.phase in (:uninitialized, :ready)) ||
        throw(ArgumentError("invalid distributed collisional EMPIC phase"))
    st.step_policy in (:fixed, :variable) ||
        throw(ArgumentError("distributed collisional EMPIC step policy differs"))
    st.split_policy in (:field_then_coulomb, :coulomb_field_coulomb) &&
        (!_pencil_cem_symmetric(st) || st.collision_seed !== nothing) ||
        throw(ArgumentError("distributed collisional EMPIC split policy differs"))
    _pencil_empic_storage(inner)
    _pencil_empic_species(inner, species; bound = true, values, factors = values, counts)
    length(species) == length(st.species) == length(st.identities) ||
        throw(ArgumentError("distributed collisional EMPIC ordered species are fixed"))
    for a in eachindex(species)
        species[a] === st.species[a] && isequal(inner._species_scalars[a], st.identities[a]) ||
            throw(ArgumentError("distributed collisional EMPIC owners and q/m are fixed"))
    end
    HybridPlasmaPIC._particle_stored_zero(inner.background_charge) &&
        inner.neutrality === :require &&
        inner.grid_dc === :project &&
        isequal(inner.c, st.c) &&
        isequal(inner.charge_rtol, st.charge_rtol) || throw(
        ArgumentError(
            "distributed collisional EMPIC requires fixed zero-background neutral/projected EMPIC",
        ),
    )
    HybridPlasmaPIC._require_resolved_dt(
        "distributed collisional EMPIC dt",
        HybridPlasmaPIC._require_finite_positive_real("dt", st.dt, T),
    )
    _pencil_cem_fast_interval(inner, st.dt; exact = st.step_policy === :fixed)
    HybridPlasmaPIC._require_finite_positive_real("epsilon0", st.epsilon0, T)
    HybridPlasmaPIC._require_finite_positive_real("weight_to_number", st.weight_to_number, T)
    HybridPlasmaPIC._require_finite_positive_real("u_floor", st.u_floor, T)
    isequal(st.epsilon0, st.weight_to_number) || throw(
        ArgumentError(
            "distributed collisional EMPIC requires equal resolved epsilon0 and weight_to_number",
        ),
    )
    isequal(st.coulomb_log, st.log_binding) ||
        throw(ArgumentError("distributed collisional EMPIC logs are fixed"))
    HybridPlasmaPIC._validate_coulomb_logs(st.coulomb_log, length(species), T)
    HybridPlasmaPIC._validate_collisional_empic_fixed_logs(st.coulomb_log, st.mobile_binding)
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
    _pencil_cem_roles(st)
    return nothing
end

function _pencil_cem_boundary(st)
    inner = st.inner
    st.phase === :ready && inner.initialized[] ||
        throw(ArgumentError("initialize distributed collisional EMPIC before use"))
    _pencil_empic_phase(inner)
    isequal(st.source_time, inner.time[]) && st.source_count == inner.step[] || throw(
        ArgumentError("distributed collisional EMPIC source ledger differs from its inner clock"),
    )
    _pencil_cem_validate_clock(
        st,
        st.source_time,
        st.source_count,
        inner.last_dt[],
        st.source_elapsed,
        st.source_previous_time,
    )
    _pencil_cem_validate_work(st, st.endpoint_work, st.source_count, inner.last_dt[])
    _pencil_empic_finite_fields(_pencil_empic_physical(inner))
    return nothing
end

function _pencil_cem_config(st)
    config = (
        _pencil_empic_bound_config(st.inner; allow_tsc = true),
        st.dt,
        st.step_policy,
        st.coulomb_log,
        st.epsilon0,
        st.weight_to_number,
        st.u_floor,
        _pencil_collision_stream_config(st.rng, st.collision_seed, st.stream_policy),
        HybridPlasmaPIC._collisional_runtime(),
    )
    _pencil_cem_symmetric(st) || return config
    return (config..., st.split_policy, _PENCIL_CEM_ENDPOINT_STAGES)
end

function _pencil_cem_agreement(
    st,
    species,
    context;
    ready = true,
    values = true,
    initializing = false,
)
    return _agree_configuration(st.g.fft.comm, context) do
        _pencil_cem_binding(st, species; values, counts = ready)
        ready && _pencil_cem_boundary(st)
        clock = ready ? (st.phase, st.source_time, st.source_count, st.collision_epoch) : ()
        if ready && st.step_policy === :variable
            clock = (clock..., st.inner.last_dt[], st.source_elapsed)
        end
        if ready && _pencil_cem_witnesses_clock(st)
            clock = (clock..., st.source_previous_time)
        end
        if ready && _pencil_cem_records_work(st)
            clock = (clock..., st.endpoint_work)
        end
        epoch = initializing ? _pencil_collision_next_epoch(st) : zero(UInt64)
        (_pencil_cem_config(st), clock, epoch)
    end
end

"""
    distributed_collisional_empic(inner, species; dt, rng=nothing, collision_seed=nothing,
        coulomb_log, epsilon0, weight_to_number, u_floor=1e-3, step_policy=:fixed,
        collision_stream=:sha256_cell_channel_counter_v1, split_policy=:field_then_coulomb)

Collective 3D actual-pencil nonrelativistic EMPIC/Coulomb composition.
Use `step_policy=:variable` to accept positive resolved intervals up to
the macro `dt` bound. The default requires a fixed interval. Each positive macro
must tile exactly with the inner model's common substeps, which are strictly
sub-CFL. The inner field model may use CIC, TSC or PCS. Positive-weight particles still
collide in their canonical periodic floor cell on the migrated owner. Uses
ordinary Vector species, zero background, physical neutrality and explicit grid DC
projection. Fixed rows require zero incident Coulomb logarithms in both splits.
The positive resolved epsilon0 and weight_to_number must be equal. Each rank
owns a detached stock RNG or uses the shared `collision_seed` with stable
rank-independent particle IDs. Seeded runs can select
`collision_stream=:philox4x32_10_cell_channel_counter_v1`.
The canonical EM candidate completes
before local scattering at new positions/carried-half velocities; its eleven
fields and preceding drift current remain unchanged. This is a first-order Lie
split. Borrow the inner model, grid and communicator exclusively.
Opt in to `split_policy=:coulomb_field_coulomb` with a global collision seed
to apply half collisions at the opening and closing integer times. The inner
fields and particle velocities retain their native carried phase.
See docs/DISTRIBUTED_COLLISIONAL_EMPIC.md and
docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md for phases and restart.
"""
function HybridPlasmaPIC.distributed_collisional_empic(
    inner::DistributedEMPIC{T},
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
    context = "Distributed collisional EMPIC construction"
    _pencil_empic_agreement(inner, species, context; ready = false, allow_tsc = true)
    parameters = _agree_configuration(inner.g.fft.comm, context) do
        HybridPlasmaPIC._validate_coulomb_logs(coulomb_log, length(species), T)
        HybridPlasmaPIC._validate_collisional_empic_fixed_logs(coulomb_log, inner.mobile)
        _pencil_empic_phase_values(
            inner.initialized[],
            inner.primed[],
            inner.last_dt[],
            inner.time[],
            inner.step[],
            inner._cfl,
            inner.n_sub,
        )
        inner.step[] == 0 ||
            throw(ArgumentError("construct collisional EMPIC before inner stepping"))
        HybridPlasmaPIC._particle_stored_zero(inner.background_charge) &&
            inner.neutrality === :require || throw(
            ArgumentError(
                "distributed collisional EMPIC requires zero background and neutrality=:require",
            ),
        )
        h = HybridPlasmaPIC._require_resolved_dt(
            context,
            HybridPlasmaPIC._require_finite_positive_real("dt", dt, T),
        )
        step_policy isa Symbol && step_policy in (:fixed, :variable) || throw(
            ArgumentError("distributed collisional EMPIC step policy must be :fixed or :variable"),
        )
        _pencil_cem_fast_interval(inner, h; exact = step_policy === :fixed)
        ep = HybridPlasmaPIC._require_finite_positive_real("epsilon0", epsilon0, T)
        ns = HybridPlasmaPIC._require_finite_positive_real("weight_to_number", weight_to_number, T)
        isequal(ep, ns) ||
            throw(ArgumentError("epsilon0 and weight_to_number must resolve equally"))
        uf = HybridPlasmaPIC._require_finite_positive_real("u_floor", u_floor, T)
        seed = _pencil_collision_resolve_seed(rng, collision_seed)
        split_policy isa Symbol &&
            split_policy in (:field_then_coulomb, :coulomb_field_coulomb) ||
            throw(ArgumentError("distributed collisional EMPIC split policy differs"))
        split_policy === :coulomb_field_coulomb &&
            seed === nothing &&
            throw(ArgumentError("integer-endpoint collisional EMPIC requires collision_seed"))
        if split_policy === :coulomb_field_coulomb && step_policy === :fixed
            HybridPlasmaPIC._collisional_empic_half_duration(h)
        end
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
        st = DistributedCollisionalEMPIC(
            inner,
            inner.g,
            populations,
            copy(inner._species_scalars),
            Tuple(inner.mobile),
            inner.c,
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
            zero(T),
            zero(UInt64),
            _pencil_cem_zero_endpoint_work(),
        )
        _pencil_cem_binding(st, species; counts = false)
        st
    end
end

function HybridPlasmaPIC.init!(st::DistributedCollisionalEMPIC{T}, species) where {T}
    context = "Distributed collisional EMPIC initialization"
    return _pencil_collision_operation(st, context) do
        _, _, next_epoch =
            _pencil_cem_agreement(st, species, context; ready = false, initializing = true)
        initial_time, initial_count, initial_elapsed = zero(T), 0, zero(Rational{BigInt})
        work = _pencil_cem_zero_endpoint_work()
        HybridPlasmaPIC.init_empic!(st.inner, species)
        st.source_time = initial_time
        st.source_count = initial_count
        st.source_elapsed = initial_elapsed
        st.source_previous_time = initial_time
        st.collision_epoch = next_epoch
        st.endpoint_work = work
        st.phase = :ready
        st
    end
end

function HybridPlasmaPIC.step!(st::DistributedCollisionalEMPIC{T}, species, dt) where {T}
    context = "Distributed collisional EMPIC step"
    return _pencil_collision_operation(st, context) do
        _pencil_cem_agreement(st, species, context)
        h, fast, next_time, next_step, next_elapsed =
            _agree_configuration(st.g.fft.comm, context) do
                _pencil_cem_step_clock(st, dt, context)
            end
        HybridPlasmaPIC._mpi_collective_stage(st.g.fft.comm, context, "current ownership") do
            _pencil_owned_particles(species, st.g, st.inner._layout)
            _pencil_collision_cell_admission(st.inner, species)
        end
        HybridPlasmaPIC._particle_stored_zero(h) && return st
        active, half = HybridPlasmaPIC._mpi_collective_stage(
            st.g.fft.comm,
            context,
            "collision preparation",
        ) do
            enabled = HybridPlasmaPIC._coulomb_active(species, st.coulomb_log, T)
            duration =
                _pencil_cem_symmetric(st) ?
                HybridPlasmaPIC._collisional_empic_half_duration(h) : zero(T)
            _pencil_collision_prepare_rng!(st, enabled)
            enabled, duration
        end
        _pencil_pic_charges(st.inner, species, context)
        symmetric = _pencil_cem_symmetric(st)
        records_work = _pencil_cem_records_work(st)
        opening, first_work = if symmetric && active
            staged = _pencil_empic_stages!(st.inner, species, context)
            HybridPlasmaPIC._mpi_collective_stage(
                st.g.fft.comm,
                context,
                "opening collision storage",
            ) do
                _pencil_cem_collision_storage(st, staged)
            end
            work = _pencil_cem_half!(
                st,
                staged,
                half,
                _pencil_empic_last_sub_dt(st.inner),
                next_step,
                _PENCIL_CEM_ENDPOINT_STAGES.opening,
                context,
            )
            staged, work
        else
            nothing, records_work ? _pencil_cem_zero_half_work() : nothing
        end
        prepared = _pencil_empic_advance_candidate!(
            st.inner,
            species,
            h,
            next_time,
            next_step,
            context;
            allow_tsc = true,
            opening,
        )
        closing_before, carried_work = HybridPlasmaPIC._mpi_collective_stage(
            st.g.fft.comm,
            context,
            "local collision candidate",
        ) do
            _pencil_cem_collision_storage(st, prepared)
            if symmetric
                active || _pencil_collision_cell_admission(st.inner, prepared)
                return _pencil_cem_particle_budget(prepared), nothing
            end
            before = records_work ? _pencil_cem_particle_budget(prepared) : nothing
            _pencil_collision_apply!(st, prepared, h, next_step, UInt64(2), active)
            before === nothing && return nothing, nothing
            carried = if active
                after = _pencil_cem_particle_budget(prepared)
                HybridPlasmaPIC._ces_budget_op(-, after, before)
            else
                _pencil_cem_zero_budget()
            end
            return before, (synchronous = _pencil_cem_zero_budget(), carried = carried)
        end
        endpoint_work = if records_work
            last_work = if !symmetric
                carried_work
            elseif active
                _pencil_cem_half!(
                    st,
                    prepared,
                    half,
                    fast,
                    next_step,
                    _PENCIL_CEM_ENDPOINT_STAGES.closing,
                    context,
                )
            else
                _pencil_cem_zero_half_work()
            end
            _pencil_cem_reduce_work(
                st,
                first_work,
                last_work,
                closing_before,
                h,
                next_step,
                context,
            )
        else
            nothing
        end
        binding = _pencil_empic_final(st.inner, species, prepared, context)
        HybridPlasmaPIC._mpi_collective_stage(
            st.g.fft.comm,
            context,
            "complete publication preflight",
        ) do
            _pencil_cem_binding(st, species)
            _pencil_cem_roles(st, prepared)
        end
        _pencil_collision_commit_rng!(st, active)
        _pencil_empic_commit!(
            st.inner,
            species,
            prepared,
            binding;
            dt = h,
            clock = (next_time, next_step),
        )
        _pencil_cem_witnesses_clock(st) && (st.source_previous_time = st.source_time)
        st.source_time = next_time
        st.source_count = next_step
        st.source_elapsed = next_elapsed
        endpoint_work === nothing || (st.endpoint_work = endpoint_work)
        st.phase = :ready
        st
    end
end

function HybridPlasmaPIC.electromagnetic_diagnostics(st::DistributedCollisionalEMPIC, species)
    context = "Distributed collisional EMPIC diagnostics"
    return _pencil_collision_operation(st, context) do
        _pencil_cem_agreement(st, species, context)
        result = merge(
            HybridPlasmaPIC.electromagnetic_diagnostics(st.inner, species),
            _pencil_collision_diagnostics(st),
        )
        if _pencil_cem_symmetric(st)
            work = st.endpoint_work
            result = merge(
                result,
                (
                    split_policy = st.split_policy,
                    collision_velocity_policy = :integer_endpoint,
                    collision_last_duration = st.inner.last_dt[],
                    collision_stage_keys = _PENCIL_CEM_ENDPOINT_STAGES,
                    collision_work = deepcopy((
                        opening = work.opening,
                        closing = work.closing,
                        cumulative = work.cumulative,
                    )),
                ),
            )
        end
        if st.inner.n_sub > 1
            exact_time = if st.step_policy === :fixed
                st.source_count * HybridPlasmaPIC._exact_rational(st.dt)
            else
                deepcopy(st.source_elapsed)
            end
            result = merge(
                result,
                (exact_source_time = exact_time, collision_last_duration = st.inner.last_dt[]),
            )
            if !_pencil_cem_symmetric(st)
                work = st.endpoint_work
                result = merge(
                    result,
                    (
                        collision_velocity_policy = :carried_fast_half,
                        collision_work = deepcopy((
                            closing = work.closing.carried,
                            cumulative = work.cumulative.carried,
                        ),),
                    ),
                )
            end
            return result
        end
        st.step_policy === :fixed && return result
        return merge(
            result,
            (
                exact_source_time = deepcopy(st.source_elapsed),
                collision_last_duration = st.inner.last_dt[],
            ),
        )
    end
end
