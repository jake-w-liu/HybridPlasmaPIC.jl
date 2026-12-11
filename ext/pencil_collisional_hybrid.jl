# Periodic hybrid with a portable global-cell Coulomb stream.
# The stream domain reserves solver 1 for ES and 2 for EMPIC.
const _PENCIL_HYBRID_COLLISION_FAMILY = UInt64(3)

mutable struct DistributedCollisionalHybrid{T,I,G,S,W,L}
    const inner::I
    const g::G
    const species::Vector{S}
    const identities::Vector{Tuple{T,T}}
    const dt::T
    const step_policy::Symbol
    const coulomb_log::L
    const log_binding::L
    const epsilon0::T
    const weight_to_number::T
    const u_floor::T
    const rng::Nothing
    const candidate_rng::Nothing
    const collision_seed::UInt64
    const stream_policy::Symbol
    const workspace::W
    const busy::Base.Threads.Atomic{Bool}
    phase::Symbol
    source_time::T
    source_count::Int
    source_time_before::T
    collision_epoch::UInt64
end

_pencil_collision_seed_algorithm(st::DistributedCollisionalHybrid) = st.stream_policy

function _pencil_chy_validate_source_count(st, count)
    if st.stream_policy === _PENCIL_PHILOX_COLLISION_POLICY
        HybridPlasmaPIC._counter_cell_word("source step", count, 0)
    end
    return nothing
end

# Ion–ion scattering changes only the carried ion velocities, after the field
# and pressure subcycles and the antenna source. It reads no electron pressure,
# current or antenna state, so every closure, resistivity, conductivity and
# antenna that the native pencil hybrid admits composes unchanged.
function _pencil_chy_physics(inner, ::Type{T}) where {T}
    _pencil_hybrid_physics(inner.physics, T)
    return nothing
end

function _pencil_chy_roles(st, extra = ())
    inner, g = st.inner, st.g
    writers = Any[
        parent(a) for a in (
            _pencil_hybrid_arrays(inner)...,
            g.physical,
            g.spectral,
            g.spectral_work...,
            g.staging,
            g.staging_work...,
        )
    ]
    append!(writers, _pencil_hybrid_particle_work(inner))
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
        st.identities,
        _pencil_pressure_metadata(inner._pressure)...,
        _pencil_antenna_metadata(inner._antenna)...,
    )
    return _pencil_collision_roles(st, writers, readonly, extra)
end

function _pencil_chy_binding(
    st::DistributedCollisionalHybrid{T},
    species;
    values = true,
    counts = true,
) where {T}
    inner = st.inner
    st.step_policy in (:fixed, :variable) ||
        throw(ArgumentError("distributed collisional hybrid step policy differs"))
    _pencil_hybrid_mode(T)
    _pencil_chy_physics(inner, T)
    _pencil_hybrid_storage(inner)
    _pencil_hybrid_species(inner, species; bound = true, values, factors = values, counts)
    length(st.species) == length(species) == length(st.identities) ||
        throw(ArgumentError("distributed collisional hybrid ordered species are fixed"))
    for a in eachindex(species)
        species[a] === st.species[a] && isequal(inner._species_scalars[a], st.identities[a]) ||
            throw(ArgumentError("distributed collisional hybrid owners and q/m are fixed"))
    end
    isequal(st.coulomb_log, st.log_binding) ||
        throw(ArgumentError("distributed collisional hybrid logs are fixed"))
    HybridPlasmaPIC._validate_coulomb_logs(st.coulomb_log, length(species), T)
    values && HybridPlasmaPIC._validate_local_coulomb_species(species, Val(3), T)
    HybridPlasmaPIC._validate_coulomb_workspace(
        st.workspace,
        species,
        T,
        _pencil_collision_cells(inner),
        st.coulomb_log,
    )
    _pencil_collision_configuration(
        inner,
        (st.species, st.identities, st.busy, st.workspace),
        (st.coulomb_log, st.log_binding),
    )
    return _pencil_chy_roles(st)
end

function _pencil_chy_boundary(st)
    inner = st.inner
    st.phase === :ready && inner.initialized[] ||
        throw(ArgumentError("initialize distributed collisional hybrid before use"))
    _pencil_hybrid_phase(inner)
    isequal(st.source_time, inner.time[]) && st.source_count == inner.step[] ||
        throw(ArgumentError("distributed collisional hybrid source phase differs from its clock"))
    _pencil_chy_validate_source_count(st, st.source_count)
    if st.step_policy === :variable
        _pencil_chy_interval_history(
            st,
            st.source_time_before,
            st.source_time,
            st.source_count,
            inner.last_dt[],
        )
        _pencil_chy_antenna_opening(st.source_time_before, _pencil_antenna_history(inner._antenna))
    else
        (iszero(inner.step[]) || isequal(inner.last_dt[], st.dt)) ||
            throw(ArgumentError("distributed collisional hybrid interval differs from fixed dt"))
    end
    return nothing
end

function _pencil_chy_antenna_opening(opening, antenna_phase)
    antenna_phase === nothing && return nothing
    isequal(opening, antenna_phase.time_before) ||
        throw(ArgumentError("distributed hybrid collision and antenna opening times differ"))
    return nothing
end

function _pencil_chy_interval_history(
    st::DistributedCollisionalHybrid{T},
    opening,
    time,
    count,
    interval,
) where {T}
    opening isa T && isfinite(opening) && opening >= zero(T) ||
        throw(ArgumentError("distributed collisional hybrid opening time is invalid"))
    if count == 0
        isequal(opening, zero(T)) ||
            throw(ArgumentError("unstepped collisional hybrid must have zero opening time"))
        return nothing
    end
    0 < interval <= st.dt &&
        (count == 1 ? isequal(opening, zero(T)) : opening > zero(T)) ||
        throw(ArgumentError("distributed collisional hybrid interval or opening is invalid"))
    # The antenna and bare field step use the same sequential represented clock.
    closing, _ = HybridPlasmaPIC._validated_step_clock(opening, count - 1, interval)
    isequal(closing, time) && opening < closing ||
        throw(ArgumentError("distributed collisional hybrid interval differs from its clock"))
    return nothing
end

function _pencil_chy_config(st)
    config = (
        policy = :global_cell_endpoint_coulomb_carried_half_v1,
        cell_policy = :canonical_owned_floor_v1,
        order_policy = :positive_weight_id_order_v1,
        stream_policy = st.stream_policy,
        collision_seed = st.collision_seed,
        dt = st.dt,
        coulomb_log = copy(st.coulomb_log),
        epsilon0 = st.epsilon0,
        weight_to_number = st.weight_to_number,
        u_floor = st.u_floor,
        runtime = HybridPlasmaPIC._collisional_runtime(),
    )
    st.step_policy === :fixed && return config
    return merge(config, (step_policy = :variable, clock_policy = :sequential_latest_opening_v1))
end

function _pencil_chy_agreement(st, species, context; ready = true, values = true)
    return _agree_configuration(st.g.fft.comm, context) do
        _pencil_chy_binding(st, species; values, counts = ready)
        if ready
            _pencil_chy_boundary(st)
            phase = _pencil_chy_checkpoint_phase(st)
        elseif values
            st.phase in (:uninitialized, :ready) &&
                (st.phase === :ready || iszero(st.collision_epoch)) ||
                throw(ArgumentError("invalid distributed collisional hybrid initialization phase"))
            phase = _pencil_collision_next_epoch(st)
        else
            phase = nothing
        end
        return _pencil_chy_config(st), phase
    end
end

"""
    distributed_collisional_hybrid(inner, species; dt, collision_seed,
        coulomb_log, epsilon0, weight_to_number, u_floor=1e-3, step_policy=:fixed,
        collision_stream=:sha256_cell_channel_counter_v1)

Collective periodic 3D CIC or TSC pencil hybrid with ion–ion Coulomb scattering.
Use `step_policy=:variable` for resolved positive intervals up to `dt`.
The default uses the same positive interval on each step. The inner model may
use any closure, resistivity, conductivity and antenna that `distributed_hybrid`
admits. Construct before
advancing the native pencil hybrid. Scattering uses each completed drift's
integer positions and carried half-step velocities, after the magnetic and
pressure subcycles and the antenna source. Endpoint moments, Ohm fields and
the carried ion force are rebuilt after scattering. The global-cell stream is
keyed by seed, epoch, accepted source count, cell and species channel.
Set `collision_stream=:philox4x32_10_cell_channel_counter_v1` to use the
device-portable generator on the host. It admits up to `typemax(UInt32)`
global cells and accepted steps per epoch and 65535 species.
Positive-weight markers must have distinct IDs within each species and
collision cell. Borrow the inner model, grid and communicator exclusively.
Call `init!(model, species)` and `step!(model, species, dt; NB=1)`. See
`docs/DISTRIBUTED_COLLISIONAL_HYBRID.md` for the splitting and checkpoint policy.
"""
function HybridPlasmaPIC.distributed_collisional_hybrid(
    inner::DistributedHybrid{T},
    species;
    dt,
    collision_seed,
    coulomb_log,
    epsilon0,
    weight_to_number,
    u_floor = 1e-3,
    step_policy = :fixed,
    collision_stream = _PENCIL_GLOBAL_COLLISION_POLICY,
) where {T}
    context = "Distributed collisional hybrid construction"
    comm = inner.g.fft.comm
    _pencil_hybrid_agreement(inner, species, context; ready = false)
    h, ep, ns, uf, logs, seed, _, policy, stream = _agree_configuration(comm, context) do
        _pencil_chy_physics(inner, T)
        _pencil_hybrid_phase(inner)
        iszero(inner.step[]) || throw(
            ArgumentError("construct collisional hybrid before advancing the inner model"),
        )
        h = HybridPlasmaPIC._require_resolved_dt(
            context,
            HybridPlasmaPIC._require_finite_positive_real("dt", dt, T),
        )
        step_policy isa Symbol && step_policy in (:fixed, :variable) ||
            throw(ArgumentError("distributed collisional hybrid step policy must be :fixed or :variable"))
        collision_stream isa Symbol &&
            collision_stream in (_PENCIL_GLOBAL_COLLISION_POLICY, _PENCIL_PHILOX_COLLISION_POLICY) ||
            throw(ArgumentError("invalid distributed collisional hybrid stream policy"))
        if collision_stream === _PENCIL_PHILOX_COLLISION_POLICY
            cells = prod(BigInt, inner.g.n)
            HybridPlasmaPIC._counter_cell_word("global cell count", cells, 1)
            length(species) <= HybridPlasmaPIC._COUNTER_CELL_MAX_SPECIES ||
                throw(ArgumentError("Philox collisional hybrid supports at most 65535 species"))
        end
        ep = HybridPlasmaPIC._require_finite_positive_real("epsilon0", epsilon0, T)
        ns = HybridPlasmaPIC._require_finite_positive_real("weight_to_number", weight_to_number, T)
        isequal(ep, ns) ||
            throw(ArgumentError("epsilon0 and weight_to_number must resolve equally"))
        uf = HybridPlasmaPIC._require_finite_positive_real("u_floor", u_floor, T)
        HybridPlasmaPIC._validate_coulomb_logs(coulomb_log, length(species), T)
        seed = _pencil_collision_resolve_seed(nothing, collision_seed)
        _pencil_collision_configuration(inner, (species,), (coulomb_log,))
        logs = coulomb_log isa Real ? T(coulomb_log) : Matrix{T}(coulomb_log)
        runtime = HybridPlasmaPIC._collisional_runtime()
        return h, ep, ns, uf, logs, seed, runtime, step_policy, collision_stream
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "composition allocation") do
        populations = copy(inner.owners)
        st = DistributedCollisionalHybrid(
            inner,
            inner.g,
            populations,
            copy(inner._species_scalars),
            h,
            policy,
            logs,
            copy(logs),
            ep,
            ns,
            uf,
            nothing,
            nothing,
            seed,
            stream,
            HybridPlasmaPIC._coulomb_workspace(populations, T, _pencil_collision_cells(inner)),
            Base.Threads.Atomic{Bool}(false),
            :uninitialized,
            zero(T),
            0,
            zero(T),
            zero(UInt64),
        )
        _pencil_chy_binding(st, species; counts = false)
        return st
    end
end

function _pencil_hybrid_initial_particles!(st::DistributedCollisionalHybrid, prepared, context)
    return HybridPlasmaPIC._mpi_collective_stage(
        st.g.fft.comm,
        context,
        "migrated collision-cell ownership",
    ) do
        _pencil_chy_roles(st, prepared)
        _pencil_collision_cell_admission(st.inner, prepared)
    end
end

function HybridPlasmaPIC.init!(st::DistributedCollisionalHybrid{T}, species) where {T}
    context = "Distributed collisional hybrid initialization"
    return _pencil_collision_operation(st, context) do
        _, next_epoch = _pencil_chy_agreement(st, species, context; ready = false)
        _pencil_hybrid_init!(st.inner, species, st)
        st.source_time = zero(T)
        st.source_count = 0
        st.source_time_before = zero(T)
        st.collision_epoch = next_epoch
        st.phase = :ready
        return st
    end
end

function _pencil_hybrid_endpoint_particles!(
    st::DistributedCollisionalHybrid{T},
    staged,
    h,
    step,
    context,
) where {T}
    inner, g = st.inner, st.g
    prepared = _pencil_migrate(staged, g, inner._layout, context)
    HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "endpoint Coulomb candidate") do
        HybridPlasmaPIC._validate_local_coulomb_species(prepared, Val(3), T)
        HybridPlasmaPIC._validate_coulomb_workspace(
            st.workspace,
            prepared,
            T,
            _pencil_collision_cells(inner),
            st.coulomb_log,
        )
        _pencil_chy_roles(st, prepared)
        _pencil_collision_apply!(st, prepared, h, step, _PENCIL_HYBRID_COLLISION_FAMILY, true)
        for (ps, row) in zip(prepared, inner._vpred), a in row
            resize!(a, length(ps.weight))
        end
        nothing
    end
    return prepared
end

_pencil_hybrid_publishable_particles(::DistributedCollisionalHybrid, model, prepared, context) =
    prepared

function HybridPlasmaPIC.step!(st::DistributedCollisionalHybrid{T}, species, dt; NB = 1) where {T}
    context = "Distributed collisional hybrid step"
    return _pencil_collision_operation(st, context) do
        _pencil_chy_agreement(st, species, context)
        h, active = _agree_configuration(st.g.fft.comm, context) do
            h = _pencil_collision_step_interval(st, dt, T, context)
            if st.stream_policy === _PENCIL_PHILOX_COLLISION_POLICY && !iszero(h)
                _pencil_chy_validate_source_count(st, Base.checked_add(st.source_count, 1))
            end
            active = HybridPlasmaPIC._coulomb_active(species, st.coulomb_log, T)
            return h, active
        end
        HybridPlasmaPIC._mpi_collective_stage(st.g.fft.comm, context, "opening collision cells") do
            _pencil_collision_cell_admission(st.inner, species)
        end
        inner = st.inner
        _pencil_hybrid_step!(inner, species, h, NB, active ? st : nothing)
        if st.step_policy === :variable && !iszero(h)
            st.source_time_before = st.source_time
        end
        st.source_time = inner.time[]
        st.source_count = inner.step[]
        return st
    end
end

function HybridPlasmaPIC.hybrid_diagnostics(st::DistributedCollisionalHybrid, species)
    context = "Distributed collisional hybrid diagnostics"
    return _pencil_collision_operation(st, context) do
        _pencil_chy_agreement(st, species, context)
        report = merge(
            HybridPlasmaPIC.hybrid_diagnostics(st.inner, species),
            _pencil_collision_diagnostics(st),
        )
        st.step_policy === :fixed && return report
        return merge(
            report,
            (
                collision_time_before = st.source_time_before,
                collision_last_duration = st.inner.last_dt[],
            ),
        )
    end
end

function _pencil_chy_checkpoint_phase(st::DistributedCollisionalHybrid)
    phase = (
        phase = st.phase,
        source_time = st.source_time,
        source_count = st.source_count,
        collision_epoch = st.collision_epoch,
    )
    st.step_policy === :fixed && return phase
    return merge(phase, (source_time_before = st.source_time_before,))
end

function _pencil_chy_validate_checkpoint_phase(
    st::DistributedCollisionalHybrid{T},
    record,
) where {T}
    source = record.collision_source
    fields = (:phase, :source_time, :source_count, :collision_epoch)
    st.step_policy === :variable && (fields = (fields..., :source_time_before))
    _pencil_hybrid_checkpoint_keys(source, fields)
    if st.step_policy === :variable
        _pencil_chy_antenna_opening(source.source_time_before, get(record, :antenna_source, nothing))
    end
    phase = (
        initialized = record.initialized,
        primed = record.primed,
        last_dt = record.last_dt,
        time = record.time,
        step = record.step,
    )
    return _pencil_collision_checkpoint_common(merge(phase, source), st, (;), T)
end

function _pencil_collision_checkpoint_clock(st::DistributedCollisionalHybrid, record)
    _pencil_chy_validate_source_count(st, record.source_count)
    st.step_policy === :fixed && return _pencil_collision_checkpoint_fixed_clock(st, record)
    return _pencil_chy_interval_history(
        st,
        record.source_time_before,
        record.source_time,
        record.source_count,
        record.last_dt,
    )
end

function _pencil_chy_publish_checkpoint_phase!(
    st::DistributedCollisionalHybrid{T},
    source,
) where {T}
    st.source_time = source.source_time::T
    st.source_count = source.source_count::Int
    if st.step_policy === :variable
        st.source_time_before = source.source_time_before::T
    end
    st.collision_epoch = source.collision_epoch::UInt64
    st.phase = source.phase::Symbol
    return nothing
end

function HybridPlasmaPIC.save_mpi_checkpoint(dir, st::DistributedCollisionalHybrid)
    context = "Distributed collisional hybrid checkpoint save"
    return _pencil_collision_operation(st, context) do
        _pencil_chy_agreement(st, st.species, context)
        HybridPlasmaPIC._mpi_collective_stage(st.g.fft.comm, context, "save collision cells") do
            _pencil_collision_cell_admission(st.inner, st.species)
        end
        return _pencil_hybrid_save_checkpoint(dir, st.inner, st)
    end
end

function HybridPlasmaPIC.load_mpi_checkpoint!(
    st::DistributedCollisionalHybrid,
    dir;
    repartition = false,
)
    context = "Distributed collisional hybrid checkpoint restore"
    return _pencil_collision_operation(st, context) do
        _pencil_chy_agreement(st, st.species, context; ready = false, values = false)
        _pencil_hybrid_load_checkpoint!(st.inner, dir, st; repartition)
        return st
    end
end
