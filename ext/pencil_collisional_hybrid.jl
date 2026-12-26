# Periodic hybrid with a portable global-cell Coulomb stream.
# Domains 1–4 belong to carried ES, EM, carried hybrid and two-sided ES.
# Distinct domains keep the full accepted-step range for both Philox halves.
const _PENCIL_HYBRID_COLLISION_FAMILY = UInt64(3)
const _PENCIL_CHY_STAGES = (opening = UInt64(5), closing = UInt64(6))
const _PencilCHYReceipts = NTuple{3,HybridPlasmaPIC._CollisionalHybridWork}
_pencil_chy_zero_work() = ntuple(_ -> HybridPlasmaPIC._zero_collisional_hybrid_work(), Val(3))
_pencil_chy_synchronized(st) = HybridPlasmaPIC._hybrid_two_sided(st.split)

mutable struct DistributedCollisionalHybrid{T,I,G,S,W,L}
    const inner::I
    const g::G
    const species::Vector{S}
    const identities::Vector{Tuple{T,T}}
    const dt::T
    const step_policy::Symbol
    const split::Symbol
    const coulomb_log::L
    const log_binding::L
    const epsilon0::T
    const weight_to_number::T
    const u_floor::T
    const angle_law::Symbol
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
    collision_work::_PencilCHYReceipts
end

function _pencil_chy_boundary(st)
    inner = st.inner
    st.phase === :ready ||
        throw(ArgumentError("initialize distributed collisional hybrid before use"))
    isequal(st.source_time, inner.time[]) && st.source_count == inner.step[] ||
        throw(ArgumentError("distributed collisional hybrid source phase differs from its clock"))
    if st.step_policy === :variable
        _pencil_chy_antenna_opening(st.source_time_before, _pencil_antenna_history(inner._antenna))
    end
    _pencil_chy_synchronized(st) &&
        HybridPlasmaPIC._validate_collisional_hybrid_work(st, st.collision_work, st.source_count)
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
    0 < interval <= st.dt && (count == 1 ? isequal(opening, zero(T)) : opening > zero(T)) ||
        throw(ArgumentError("distributed collisional hybrid interval or opening is invalid"))
    # The antenna and bare field step use the same sequential represented clock.
    closing, _ = HybridPlasmaPIC._validated_step_clock(opening, count - 1, interval)
    isequal(closing, time) && opening < closing ||
        throw(ArgumentError("distributed collisional hybrid interval differs from its clock"))
    if count > 1
        # The first addition to zero is exact. Each later rounding error
        # is at most half the spacing at the latest opening. A finite
        # closing time above it guarantees that nextfloat(opening) is finite.
        Q = HybridPlasmaPIC._exact_rational
        earlier = count - 1
        before = Q(opening)
        error = (earlier - 1) * (Q(nextfloat(opening)) - before) / 2
        earlier * Q(2floatmin(T)) - error <= before <= earlier * Q(st.dt) + error ||
            throw(ArgumentError("distributed hybrid collision opening is outside interval bounds"))
    end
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
        angle_law = st.angle_law,
        runtime = HybridPlasmaPIC._collisional_runtime(),
    )
    if _pencil_chy_synchronized(st)
        config = merge(
            config,
            (
                policy = st.split === :coulomb_boris_coulomb ?
                         :global_cell_coulomb_boris_coulomb_v1 :
                         :global_cell_coulomb_field_coulomb_synchronized_v2,
                collision_stage_keys = _PENCIL_CHY_STAGES,
            ),
        )
    end
    st.step_policy === :fixed && return config
    return merge(config, (step_policy = :variable, clock_policy = :sequential_latest_opening_v1))
end

function _pencil_chy_agreement(st, species, context; ready = true, initializing = false)
    # A restore replaces the particles, charges and masses, so it checks none of them.
    checked = ready || initializing
    checked && _pencil_hybrid_agreement(st.inner, species, context; ready)
    agreed = _agree_configuration(st.g.fft.comm, context) do
        _pencil_collision_binding(st, species; factors = checked)
        ready && _pencil_chy_boundary(st)
        clock = ready ? _pencil_chy_checkpoint_phase(st) : nothing
        epoch = initializing ? _pencil_collision_next_epoch(st) : zero(UInt64)
        (_pencil_chy_config(st), clock, epoch)
    end
    # Check the shared history after agreeing on both clocks and the last interval.
    if ready
        _pencil_collision_validate_count(st, st.source_count)
        if st.step_policy === :variable
            _pencil_chy_interval_history(
                st,
                st.source_time_before,
                st.source_time,
                st.source_count,
                st.inner.last_dt[],
            )
        else
            _pencil_collision_fixed_clock(st, st.source_time, st.source_count, st.inner.last_dt[])
        end
    end
    return agreed
end

"""
    distributed_collisional_hybrid(inner, species; dt, collision_seed,
        coulomb_log, epsilon0, weight_to_number, u_floor=1e-3, angle_law=:takizuka_abe,
        step_policy=:fixed, split=:field_then_coulomb, collision_stream=nothing)

Collective periodic 3D CIC, TSC or PCS pencil hybrid with ion–ion Coulomb scattering.
Use `step_policy=:variable` for resolved positive intervals up to `dt`.
The default uses the same positive interval on each step. The inner model may
use any closure, resistivity, conductivity and antenna that `distributed_hybrid`
admits. Construct before
advancing the native pencil hybrid. By default scattering uses each completed drift's
integer positions and carried half-step velocities, after the magnetic and
pressure subcycles and the antenna source. Endpoint moments, Ohm fields and
the carried ion force are rebuilt after scattering.
Use `split=:coulomb_field_coulomb` to scatter for half the requested duration
at each integer boundary with a frozen Boris phase map. Work in both the
synchronous and carried phases is reported by `hybrid_diagnostics`.
With `split=:coulomb_boris_coulomb` the opening scatter instead feeds a
single forward Boris half kick, including on the first step. Each policy
requires its own matching checkpoint configuration.
The global-cell stream is
keyed by seed, epoch, accepted source count, cell and species channel.
The draws come from `:philox4x32_10_cell_channel_counter_v1`, which admits up
to `typemax(UInt32)` global cells and accepted steps per epoch and 65535
species. `collision_stream=:sha256_cell_channel_counter_v1` has no such limits
but is slower.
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
    angle_law = :takizuka_abe,
    step_policy = :fixed,
    split = :field_then_coulomb,
    collision_stream = nothing,
) where {T}
    context = "Distributed collisional hybrid construction"
    comm = inner.g.fft.comm
    _pencil_hybrid_agreement(inner, species, context; ready = false)
    parameters = _agree_configuration(comm, context) do
        iszero(inner.step[]) || throw(
            ArgumentError("construct collisional hybrid before advancing the inner model"),
        )
        h = HybridPlasmaPIC._require_resolved_dt(
            context,
            HybridPlasmaPIC._require_finite_positive_real("dt", dt, T),
        )
        step_policy isa Symbol && step_policy in (:fixed, :variable) || throw(
            ArgumentError("distributed collisional hybrid step policy must be :fixed or :variable"),
        )
        (split === :field_then_coulomb || HybridPlasmaPIC._hybrid_two_sided(split)) || throw(
            ArgumentError("distributed collisional hybrid requires a supported Coulomb split"),
        )
        ep = HybridPlasmaPIC._require_finite_positive_real("epsilon0", epsilon0, T)
        ns = HybridPlasmaPIC._require_finite_positive_real("weight_to_number", weight_to_number, T)
        isequal(ep, ns) ||
            throw(ArgumentError("epsilon0 and weight_to_number must resolve equally"))
        uf = HybridPlasmaPIC._require_finite_positive_real("u_floor", u_floor, T)
        law = HybridPlasmaPIC._coulomb_angle_law(angle_law)
        HybridPlasmaPIC._validate_coulomb_logs(coulomb_log, length(species), T)
        seed = _pencil_collision_resolve_seed(nothing, collision_seed)
        stream =
            _pencil_collision_stream_policy(collision_stream, seed, inner.g, length(species))
        logs = coulomb_log isa Real ? T(coulomb_log) : Matrix{T}(coulomb_log)
        return (;
            h,
            ep,
            ns,
            uf,
            law,
            logs,
            seed,
            stream,
            step_policy,
            split,
            runtime = HybridPlasmaPIC._collisional_runtime(),
        )
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "composition allocation") do
        (; h, ep, ns, uf, law, logs, seed, stream) = parameters
        populations = copy(inner.owners)
        DistributedCollisionalHybrid(
            inner,
            inner.g,
            populations,
            copy(inner._species_scalars),
            h,
            step_policy,
            split,
            logs,
            copy(logs),
            ep,
            ns,
            uf,
            law,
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
            _pencil_chy_zero_work(),
        )
    end
end

function HybridPlasmaPIC.init!(st::DistributedCollisionalHybrid{T}, species) where {T}
    context = "Distributed collisional hybrid initialization"
    return _pencil_collision_operation(st, context) do
        _, _, next_epoch =
            _pencil_chy_agreement(st, species, context; ready = false, initializing = true)
        _pencil_hybrid_init!(st.inner, species, context)
        st.collision_work = _pencil_chy_zero_work()
        st.source_time = zero(T)
        st.source_count = 0
        st.source_time_before = zero(T)
        st.collision_epoch = next_epoch
        st.phase = :ready
        return st
    end
end

include("pencil_collisional_hybrid_split.jl")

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
        if !_pencil_chy_synchronized(st)
            _pencil_collision_apply!(st, prepared, h, step, _PENCIL_HYBRID_COLLISION_FAMILY, true)
        end
        for (ps, row) in zip(prepared, inner._vpred), a in row
            resize!(a, length(ps.weight))
        end
        nothing
    end
    _pencil_chy_synchronized(st) || return prepared, nothing
    # The endpoint half needs a predictor from unscattered ions. The ordinary
    # field-step tail then refreshes the same fields from the scattered ions.
    _pencil_hybrid_integer_fields!(inner, prepared, h, context)
    work = _pencil_chy_half!(st, prepared, h / 2, h / 2, step, _PENCIL_CHY_STAGES.closing, context)
    return prepared, work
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
                _pencil_collision_validate_count(st, Base.checked_add(st.source_count, 1))
            end
            active = HybridPlasmaPIC._coulomb_active(species, st.coulomb_log, T)
            return h, active
        end
        inner = st.inner
        _pencil_hybrid_step!(inner, species, h, NB, active ? st : nothing, context)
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
        if _pencil_chy_synchronized(st)
            report = merge(
                report,
                (split_policy = st.split, collision_work = _pencil_chy_work_report(st)),
            )
        end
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
    if _pencil_chy_synchronized(st)
        phase = merge(phase, (collision_work = st.collision_work,))
    end
    st.step_policy === :fixed && return phase
    return merge(phase, (source_time_before = st.source_time_before,))
end

function _pencil_chy_validate_checkpoint_phase(
    st::DistributedCollisionalHybrid{T},
    record,
) where {T}
    source = record.collision_source
    fields = (:phase, :source_time, :source_count, :collision_epoch)
    _pencil_chy_synchronized(st) && (fields = (fields..., :collision_work))
    st.step_policy === :variable && (fields = (fields..., :source_time_before))
    _pencil_checkpoint_keys(source, fields, _PENCIL_HYBRID_POLICY.label)
    if st.step_policy === :variable
        _pencil_chy_antenna_opening(
            source.source_time_before,
            get(record, :antenna_source, nothing),
        )
    end
    phase = (
        initialized = record.initialized,
        primed = record.primed,
        last_dt = record.last_dt,
        time = record.time,
        step = record.step,
    )
    _pencil_collision_checkpoint_common(merge(phase, source), st, (;), T)
    if _pencil_chy_synchronized(st)
        source.collision_work isa _PencilCHYReceipts ||
            throw(ArgumentError("distributed collisional hybrid requires exact split work"))
        HybridPlasmaPIC._validate_collisional_hybrid_work(
            st,
            source.collision_work,
            source.source_count,
        )
    end
    return nothing
end

function _pencil_collision_checkpoint_clock(st::DistributedCollisionalHybrid, record)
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
    _pencil_chy_synchronized(st) && (st.collision_work = source.collision_work::_PencilCHYReceipts)
    st.phase = source.phase::Symbol
    return nothing
end

function HybridPlasmaPIC.save_mpi_checkpoint(dir, st::DistributedCollisionalHybrid)
    context = "Distributed collisional hybrid checkpoint save"
    return _pencil_collision_operation(st, context) do
        _pencil_chy_agreement(st, st.species, context)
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
        _pencil_chy_agreement(st, st.species, context; ready = false)
        _pencil_hybrid_load_checkpoint!(st.inner, dir, st; repartition)
        return st
    end
end
