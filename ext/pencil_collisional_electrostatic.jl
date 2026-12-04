# Actual-pencil ES/Coulomb composition; collision physics stays in coulomb_local.jl.
mutable struct DistributedCollisionalElectrostaticPIC{T,S,P,R,L,G}
    const inner::S
    const g::G
    const species::Vector{P}
    const identities::Vector{Tuple{T,T}}
    const charge_rtol::T
    const dt::T
    const step_policy::Symbol
    const coulomb_log::L
    const log_binding::L
    const epsilon0::T
    const weight_to_number::T
    const u_floor::T
    const rng::R
    const candidate_rng::R
    const collision_seed::Union{Nothing,UInt64}
    const workspace::HybridPlasmaPIC.CoulombCollisionWorkspace{T}
    const busy::Base.Threads.Atomic{Bool}
    phase::Symbol
    source_time::T
    source_count::Int
    source_elapsed::Rational{BigInt}
    collision_epoch::UInt64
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

function _pencil_ces_validate_elapsed(
    st::DistributedCollisionalElectrostaticPIC{T},
    elapsed,
    time,
    count,
    interval,
) where {T}
    Q = HybridPlasmaPIC._exact_rational
    elapsed isa Rational{BigInt} &&
        0 < denominator(elapsed) <= denominator(Q(nextfloat(zero(T)))) &&
        ispow2(denominator(elapsed)) &&
        isequal(time, HybridPlasmaPIC._from_exact(T, elapsed)) ||
        throw(ArgumentError("distributed collisional ES exact time differs from its public clock"))
    if iszero(count)
        iszero(elapsed) ||
            throw(ArgumentError("unstepped distributed collisional ES requires zero exact time"))
        return nothing
    end
    minimum = 2 * floatmin(T)
    minimum <= interval <= st.dt ||
        throw(ArgumentError("distributed collisional ES last interval is outside its resolved cap"))
    before = elapsed - Q(interval)
    (count - 1) * Q(minimum) <= before <= (count - 1) * Q(st.dt) &&
        HybridPlasmaPIC._from_exact(T, before) < time ||
        throw(ArgumentError("distributed collisional ES last exact interval or source count differs"))
    return nothing
end

function _pencil_ces_next_clock(st::DistributedCollisionalElectrostaticPIC{T}, h::T) where {T}
    if st.step_policy === :fixed
        isequal(h, st.dt) || throw(ArgumentError("distributed collisional ES uses its fixed dt"))
        time, count = HybridPlasmaPIC._validated_step_clock(st.source_time, st.source_count, h)
        return time, count, st.source_elapsed
    end
    0 < h <= st.dt || throw(ArgumentError("distributed collisional ES interval exceeds its dt cap"))
    elapsed = st.source_elapsed + HybridPlasmaPIC._exact_rational(h)
    time = HybridPlasmaPIC._from_exact(T, elapsed)
    isfinite(time) || throw(ArgumentError("distributed collisional ES time is not representable"))
    return time, Base.checked_add(st.source_count, 1), elapsed
end

function _pencil_ces_boundary(st)
    inner = st.inner
    st.phase === :ready && inner.initialized[] ||
        throw(ArgumentError("initialize distributed collisional ES before use"))
    _pencil_es_phase(inner)
    isequal(st.source_time, inner.time[]) && st.source_count == inner.step[] || throw(
        ArgumentError("distributed collisional ES source ledger differs from its inner clock"),
    )
    if st.step_policy === :variable
        _pencil_ces_validate_elapsed(
            st,
            st.source_elapsed,
            st.source_time,
            st.source_count,
            inner.last_dt[],
        )
    else
        (inner.step[] == 0 || isequal(inner.last_dt[], st.dt)) ||
            throw(ArgumentError("distributed collisional ES carried interval differs from fixed dt"))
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
        st.coulomb_log,
        st.epsilon0,
        st.weight_to_number,
        st.u_floor,
        _pencil_collision_stream_config(st.rng, st.collision_seed),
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
        if ready && st.step_policy === :variable
            clock = (clock..., st.inner.last_dt[], st.source_elapsed)
        end
        epoch = initializing ? _pencil_collision_next_epoch(st) : zero(UInt64)
        (_pencil_ces_config(st), clock, epoch)
    end
end

"""
    distributed_collisional_electrostatic_pic(inner, species; dt, rng=nothing, collision_seed=nothing,
        coulomb_log, epsilon0, weight_to_number, u_floor=1e-3, step_policy=:fixed)

Collective 3D actual-pencil ES/Coulomb composition. Use `step_policy=:variable`
to accept positive resolved intervals up to `dt`. Each accepted interval is
the duration of both the field map and its endpoint Coulomb source.
The default requires a fixed interval. The inner
field model may use CIC or TSC. Positive-weight particles still collide in
their canonical periodic floor cell on the migrated owner. Uses all-mobile
ordinary Vector species, zero background, physical neutrality and explicit
grid DC projection. Required positive resolved epsilon0 and weight_to_number
must be equal. Each rank owns a deeply detached Xoshiro or MersenneTwister; provide the
same algorithm and independently chosen states. Alternatively, supply one
shared `collision_seed` in place of `rng` and stable rank-independent IDs.
Both policies borrow the inner model/grid/communicator exclusively.
See docs/DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md and
docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md.
"""
function HybridPlasmaPIC.distributed_collisional_electrostatic_pic(
    inner::DistributedElectrostaticPIC{T},
    species;
    dt,
    rng = nothing,
    collision_seed = nothing,
    coulomb_log,
    epsilon0,
    weight_to_number,
    u_floor = 1e-3,
    step_policy = :fixed,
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
        step_policy isa Symbol && step_policy in (:fixed, :variable) ||
            throw(ArgumentError("distributed collisional ES step policy must be :fixed or :variable"))
        ep = HybridPlasmaPIC._require_finite_positive_real("epsilon0", epsilon0, T)
        ns = HybridPlasmaPIC._require_finite_positive_real("weight_to_number", weight_to_number, T)
        isequal(ep, ns) ||
            throw(ArgumentError("epsilon0 and weight_to_number must resolve equally"))
        uf = HybridPlasmaPIC._require_finite_positive_real("u_floor", u_floor, T)
        HybridPlasmaPIC._validate_coulomb_logs(coulomb_log, length(species), T)
        seed = _pencil_collision_resolve_seed(rng, collision_seed)
        _pencil_collision_configuration(inner, (species, coulomb_log), (rng,))
        _pencil_collision_configuration(inner, (species, rng), (coulomb_log,))
        logs = coulomb_log isa Real ? T(coulomb_log) : Matrix{T}(coulomb_log)
        stream = _pencil_collision_stream_config(rng, seed)
        (h, ep, ns, uf, logs, seed, stream, HybridPlasmaPIC._collisional_runtime(), step_policy)
    end
    return HybridPlasmaPIC._mpi_collective_stage(
        inner.g.fft.comm,
        context,
        "composition allocation",
    ) do
        h, ep, ns, uf, logs, seed = parameters[1:6]
        populations = _PencilParticle{T}[ps for ps in species]
        owned_rng = deepcopy(rng)
        st = DistributedCollisionalElectrostaticPIC(
            inner,
            inner.g,
            populations,
            copy(inner._species_scalars),
            inner.charge_rtol,
            h,
            parameters[9]::Symbol,
            logs,
            copy(logs),
            ep,
            ns,
            uf,
            owned_rng,
            deepcopy(owned_rng),
            seed,
            HybridPlasmaPIC._coulomb_workspace(populations, T, _pencil_collision_cells(inner)),
            Base.Threads.Atomic{Bool}(false),
            :uninitialized,
            zero(T),
            0,
            zero(Rational{BigInt}),
            zero(UInt64),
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
        st.phase = :ready
        st
    end
end

function HybridPlasmaPIC.step!(st::DistributedCollisionalElectrostaticPIC{T}, species, dt) where {T}
    context = "Distributed collisional ES step"
    return _pencil_collision_operation(st, context) do
        _pencil_ces_agreement(st, species, context)
        h, next_time, next_step, next_elapsed = _agree_configuration(st.g.fft.comm, context) do
            dt isa Real || throw(ArgumentError("distributed collisional ES dt must be real"))
            duration = HybridPlasmaPIC._require_resolved_dt(
                context,
                HybridPlasmaPIC._validated_nonnegative_dt(T, dt; name = context),
            )
            HybridPlasmaPIC._particle_stored_zero(duration) &&
                !iszero(dt) &&
                throw(
                    ArgumentError(
                        "nonzero distributed collisional ES dt must not underflow at grid precision",
                    ),
                )
            if HybridPlasmaPIC._particle_stored_zero(duration)
                return duration, st.source_time, st.source_count, st.source_elapsed
            end
            time, count, elapsed = _pencil_ces_next_clock(st, duration)
            time > st.source_time ||
                throw(ArgumentError("distributed collisional ES time must advance"))
            return duration, time, count, elapsed
        end
        HybridPlasmaPIC._mpi_collective_stage(st.g.fft.comm, context, "current ownership") do
            _pencil_owned_particles(species, st.g, st.inner._layout)
            _pencil_collision_cell_admission(st.inner, species)
        end
        HybridPlasmaPIC._particle_stored_zero(h) && return st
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
