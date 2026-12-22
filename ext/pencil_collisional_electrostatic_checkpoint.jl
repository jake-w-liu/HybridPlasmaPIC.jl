# Each checksummed generation owns complete physical state and collision replay metadata.
const _PENCIL_CES_POLICY = (
    manifest = "pencil_collisional_electrostatic_manifest.ser",
    prefix = "_pencil_collisional_electrostatic_",
    tag = :pencil_collisional_electrostatic_manifest,
    label = "Pencil collisional electrostatic",
)
const _PENCIL_CES_PHASE = (_PENCIL_ES_CHECKPOINT_PHASE..., :phase, :source_time, :source_count)

function _pencil_ces_checkpoint_config(st, nranks)
    config = _pencil_collision_checkpoint_config(
        st,
        _pencil_es_checkpoint_config(st.inner, nranks),
        :distributed_collisional_espic,
    )
    _pencil_ces_symmetric(st) || return config
    return merge(
        config,
        (
            schema = config.schema + 16,
            split_policy = :coulomb_verlet_coulomb_v1,
            collision_position_policy = :opening_and_closing_integer,
            collision_velocity_policy = :synchronous_integer,
            collision_stage_keys = _PENCIL_CES_SYMMETRIC_STAGES,
        ),
    )
end

function _pencil_collision_extra_phase(st::DistributedCollisionalElectrostaticPIC)
    _pencil_ces_symmetric(st) || return (;)
    return (source_last_dt = st.source_last_dt, last_work = st.last_work)
end

function _pencil_collision_checkpoint_source_phase(
    st::DistributedCollisionalElectrostaticPIC,
    record,
)
    _pencil_ces_symmetric(st) || return _pencil_collision_checkpoint_matching_clock(st, record)
    iszero(record.step) ||
        throw(ArgumentError("symmetric collisional ES checkpoint needs an unadvanced field holder"))
    elapsed = _pencil_collision_checkpoint_elapsed(st, record)
    _pencil_ces_validate_symmetric_phase(
        st,
        record.source_time,
        record.source_count,
        record.source_last_dt,
        elapsed,
        record.last_work,
    )
    if st.step_policy === :fixed
        replayed = HybridPlasmaPIC._fixed_step_replayed_time(st.dt, record.source_count)
        isequal(replayed, record.source_time) || throw(
            ArgumentError("symmetric collisional ES checkpoint clock differs from its step count"),
        )
    end
    return nothing
end

# The energy and momentum of the state must be those of the last accepted work.
function _pencil_ces_require_endpoint(st, species, electric, accepted, context)
    accepted === nothing && return nothing
    z = zero(Rational{BigInt})
    actual = _pencil_exact_sum(
        st.g.fft.comm,
        context,
        "local symmetric endpoint budget",
        "global symmetric endpoint budget",
        (energy = z, momentum = (z, z, z)),
        (a, b) -> HybridPlasmaPIC._ces_budget_op(+, a, b),
    ) do
        HybridPlasmaPIC._ces_budget(species, _pencil_ces_local_field_energy(st, electric))
    end
    actual == accepted.after || throw(
        ArgumentError("symmetric collisional ES endpoint differs from its exact work receipt"),
    )
    return nothing
end

function _pencil_collision_check_endpoint(
    st::DistributedCollisionalElectrostaticPIC,
    clock,
    particles,
    context,
)
    _pencil_ces_symmetric(st) || return nothing
    electric = st.inner._candidate_E
    return _pencil_ces_require_endpoint(st, particles, electric, clock.last_work, context)
end

function _pencil_collision_restore_extra!(st::DistributedCollisionalElectrostaticPIC, clock)
    _pencil_ces_symmetric(st) || return nothing
    st.source_last_dt = clock.source_last_dt
    st.last_work = clock.last_work
    return nothing
end

function _pencil_ces_checkpoint_agreement(
    st,
    dir,
    nranks,
    context;
    repartition = false,
    rng_redistribution = nothing,
)
    return _agree_configuration(st.g.fft.comm, context) do
        _pencil_es_mode(eltype(st.g.L))
        _pencil_checkpoint_check_options(dir, repartition)
        policy = _pencil_collision_redistribution_policy(st, repartition, rng_redistribution)
        (String(dir), _pencil_ces_checkpoint_config(st, nranks), repartition, policy)
    end
end

function _pencil_ces_manifest(path, st, nranks; repartition = false)
    policy = _PENCIL_CES_POLICY
    record = _pencil_checkpoint_manifest(path, policy)
    configuration = _pencil_ces_checkpoint_config(st, nranks)
    phases = _pencil_collision_phase_fields(st, _PENCIL_CES_PHASE)
    required = (keys(configuration)..., phases..., _PENCIL_CHECKPOINT_FILES...)
    _pencil_checkpoint_keys(record, required, policy.label)
    if repartition
        configuration =
            _pencil_collision_repartition_config(st, configuration, record, policy.label)
    end
    _pencil_collision_checkpoint_common(record, st, configuration, eltype(st.g.L))
    return _pencil_checkpoint_saved_files(record, configuration.inner_config.nranks, policy)
end

"""
    save_mpi_checkpoint(dir, st::DistributedCollisionalElectrostaticPIC)

Collectively publish one checksummed generation containing complete E/rho,
ordered rank-owned particles and the completed clock and velocity phase.
The generation records the stock rank RNG or the global collision seed and
epoch. The nested physical record binds the chosen CIC, TSC or PCS shape.
The variable policy binds the exact elapsed source time. The symmetric
split binds the latest outer interval, both collision stage keys and the
exact accepted work. Use an initialized boundary and matching configuration.
Shared filesystem/exclusive access and trusted Serialization are required. Earlier
failures preserve the prior manifest; superseded cleanup can report a usable new
checkpoint. Use a new directory when publishing after a changed-layout restore.
Cross-runtime stream migration and crash durability remain outside this format.
"""
function HybridPlasmaPIC.save_mpi_checkpoint(dir, st::DistributedCollisionalElectrostaticPIC)
    context = "Pencil collisional electrostatic checkpoint"
    return _pencil_collision_operation(st, context) do
        comm = st.g.fft.comm
        rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
        raw_dir, common, _, _ = _pencil_ces_checkpoint_agreement(st, dir, nranks, context)
        _pencil_ces_agreement(st, st.species, context)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "save ownership") do
            _pencil_owned_particles(st.species, st.g, st.inner._layout)
        end
        _pencil_pic_charges(st.inner, st.species, context)
        _pencil_ces_require_endpoint(st, st.species, st.inner.E, st.last_work, context)
        state, phase =
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "complete snapshot preparation") do
                clock = _pencil_collision_checkpoint_phase(st)
                record = merge(
                    common,
                    clock,
                    (rank = rank, inner = _pencil_es_checkpoint_snapshot(st.inner, rank, nranks)),
                    _pencil_collision_rank_rng_payload(st),
                )
                record, clock
            end
        return _pencil_checkpoint_publish(
            path -> _pencil_ces_manifest(path, st, nranks),
            _ -> state,
            (generation, rank_files, rank_sha256) ->
                merge(common, phase, (; generation, rank_files, rank_sha256)),
            raw_dir,
            _PENCIL_CES_POLICY,
            comm,
        )
    end
end

"""
    load_mpi_checkpoint!(st::DistributedCollisionalElectrostaticPIC, dir;
        repartition=false, rng_redistribution=nothing)

Collectively restore one complete matching-layout physical and collision generation.
Destination physical, clock, phase and old RNG values may be stale; valid fixed
configuration and stock writable storage are required. Incoming physical fields
restore verbatim without migration/Poisson; counts may change via prepared leaves.
All validation and collective gates precede stock copies and ordinary
physical publication. No independent inner restore or RNG sidecar is published.

Set `repartition=true` to resume on a different supported rank count or
pencil layout. Fields and particles are remapped directly and the saved
source clock (and global epoch) are retained. A global `collision_seed`
needs no further option. A stock rank RNG additionally requires
`rng_redistribution=:sha256_destination_rank_reseed_v1`: identical ordered
ownership resumes each saved rank stream bitwise, while a changed layout
seeds each destination rank from SHA-256 of the generation name, every
saved rank checksum and the source/destination rank counts and rank. Those
fresh streams repeat for the same checkpoint bytes, destination layout and
Julia runtime, but collision outcomes continue statistically, not bitwise.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(
    st::DistributedCollisionalElectrostaticPIC,
    dir;
    repartition = false,
    rng_redistribution = nothing,
)
    context = "Pencil collisional electrostatic checkpoint"
    return _pencil_collision_operation(st, context) do
        comm = st.g.fft.comm
        nranks = Int(MPI.Comm_size(comm))
        options = (; repartition, rng_redistribution)
        raw_dir, config = _pencil_ces_checkpoint_agreement(st, dir, nranks, context; options...)
        _pencil_ces_agreement(st, st.species, context; ready = false)
        manifest, location = _pencil_checkpoint_open(raw_dir, _PENCIL_CES_POLICY, comm) do path
            _pencil_ces_manifest(path, st, nranks; repartition)
        end
        saved = HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank restore") do
            _pencil_collision_read_ranks(
                st,
                manifest,
                location,
                config,
                _pencil_collision_phase_fields(st, _PENCIL_CES_PHASE),
                _PENCIL_ES_CHECKPOINT_PHASE,
                _PENCIL_CES_POLICY,
                _pencil_es_read_ranks,
            )
        end
        (; particles) = saved.inner
        _pencil_pic_charges(st.inner, particles, context)
        _pencil_collision_check_endpoint(st, manifest, particles, context)
        return _pencil_collision_publish_prepared!(
            _pencil_es_restore_prepared!,
            st,
            saved,
            manifest,
        )
    end
end
