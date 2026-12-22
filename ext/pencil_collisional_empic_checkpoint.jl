# Each checksummed generation owns complete physical state and collision replay metadata.
const _PENCIL_CEM_POLICY = (
    manifest = "pencil_collisional_empic_manifest.ser",
    prefix = "_pencil_collisional_empic_",
    tag = :pencil_collisional_empic_manifest,
    label = "Pencil collisional electromagnetic",
)
const _PENCIL_CEM_PHASE = (_PENCIL_EMPIC_CHECKPOINT_PHASE..., :phase, :source_time, :source_count)

function _pencil_cem_checkpoint_config(st, nranks)
    config = _pencil_collision_checkpoint_config(
        st,
        _pencil_empic_checkpoint_config(st.inner, nranks),
        :distributed_collisional_empic,
    )
    if !all(st.mobile_binding)
        config = merge(
            config,
            (schema = config.schema + 32, fixed_collision_policy = :zero_incident_logs_v1),
        )
    end
    if _pencil_cem_symmetric(st)
        config = merge(
            config,
            (
                schema = config.schema + 16,
                split_policy = :coulomb_field_coulomb_v1,
                collision_position_policy = :opening_and_closing_integer,
                collision_velocity_policy = :integer_endpoint,
                collision_stage_keys = _PENCIL_CEM_ENDPOINT_STAGES,
            ),
        )
    end
    st.inner.n_sub == 1 && return config
    return merge(
        config,
        (
            schema = config.schema + 64,
            clock_policy = _pencil_cem_witnesses_clock(st) ?
                           :native_fast_clock_exact_source_elapsed_v1 : :native_fixed_fast_clock_v1,
            macro_duration_policy = :exact_represented_common_fast_tiling_v1,
            collision_velocity_policy = _pencil_cem_symmetric(st) ? :integer_endpoint :
                                        :carried_fast_half,
        ),
    )
end

function _pencil_collision_extra_phase(st::DistributedCollisionalEMPIC)
    phase =
        _pencil_cem_witnesses_clock(st) ? (source_previous_time = st.source_previous_time,) : (;)
    _pencil_cem_records_work(st) || return phase
    return merge(phase, (endpoint_work = deepcopy(st.endpoint_work),))
end

_pencil_collision_checkpoint_field_phase(st::DistributedCollisionalEMPIC, record) =
    _pencil_empic_phase_values(
        record.initialized,
        record.primed,
        record.last_dt,
        record.time,
        record.step,
        st.inner._cfl,
        st.inner.n_sub,
    )

function _pencil_collision_checkpoint_source_phase(st::DistributedCollisionalEMPIC, record)
    isequal(record.source_time, record.time) && record.source_count == record.step ||
        throw(ArgumentError("collisional EMPIC checkpoint source ledger differs"))
    _pencil_cem_validate_clock(
        st,
        record.source_time,
        record.source_count,
        record.last_dt,
        get(record, :source_elapsed, zero(Rational{BigInt})),
        get(record, :source_previous_time, zero(record.time)),
    )
    _pencil_cem_records_work(st) || return nothing
    return _pencil_cem_validate_work(st, record.endpoint_work, record.source_count, record.last_dt)
end

function _pencil_cem_require_work_endpoint(st, species, work, context)
    before = work.closing_before
    before === nothing && return nothing
    actual = _pencil_exact_sum(
        st.g.fft.comm,
        context,
        "local carried EMPIC endpoint budget",
        "global carried EMPIC endpoint budget",
        _pencil_cem_zero_budget(),
        _pencil_cem_budget_add,
    ) do
        _pencil_cem_particle_budget(species)
    end
    actual == _pencil_cem_budget_add(before, work.closing.carried) || throw(
        ArgumentError("collisional EMPIC work differs from the stored carried particle endpoint"),
    )
    return nothing
end

function _pencil_collision_check_endpoint(
    st::DistributedCollisionalEMPIC,
    clock,
    particles,
    context,
)
    _pencil_cem_records_work(st) || return nothing
    return _pencil_cem_require_work_endpoint(st, particles, clock.endpoint_work, context)
end

function _pencil_collision_restore_extra!(st::DistributedCollisionalEMPIC, clock)
    _pencil_cem_witnesses_clock(st) && (st.source_previous_time = clock.source_previous_time)
    _pencil_cem_records_work(st) && (st.endpoint_work = clock.endpoint_work)
    return nothing
end

function _pencil_cem_checkpoint_agreement(
    st,
    dir,
    nranks,
    context;
    repartition = false,
    rng_redistribution = nothing,
)
    return _agree_configuration(st.g.fft.comm, context) do
        _pencil_empic_mode(eltype(st.g.L))
        _pencil_checkpoint_check_options(dir, repartition)
        policy = _pencil_collision_redistribution_policy(st, repartition, rng_redistribution)
        (String(dir), _pencil_cem_checkpoint_config(st, nranks), repartition, policy)
    end
end

function _pencil_cem_manifest(path, st, nranks; repartition = false)
    policy = _PENCIL_CEM_POLICY
    record = _pencil_checkpoint_manifest(path, policy)
    configuration = _pencil_cem_checkpoint_config(st, nranks)
    phases = _pencil_collision_phase_fields(st, _PENCIL_CEM_PHASE)
    required = (keys(configuration)..., phases..., _PENCIL_CHECKPOINT_FILES...)
    _pencil_checkpoint_keys(record, required, policy.label)
    if repartition
        configuration = _pencil_collision_repartition_config(st, configuration, record, policy.label)
    end
    _pencil_collision_checkpoint_common(record, st, configuration, eltype(st.g.L))
    return _pencil_checkpoint_saved_files(record, configuration.inner_config.nranks, policy)
end

"""
    save_mpi_checkpoint(dir, st::DistributedCollisionalEMPIC)

Collectively publish one checksummed generation containing complete E/B/J/rho endpoints,
ordered rank-owned particles and the completed clock and half phase. The
generation also records the stock rank RNG or the global collision seed and
epoch. The nested physical record binds the chosen CIC, TSC or PCS shape.
Variable stepping additionally retains the exact elapsed source time and
actual last interval. Use an initialized boundary and matching configuration.
Shared filesystem/exclusive access and trusted Serialization are required. Earlier
failures preserve the prior manifest; superseded cleanup can report a usable new
checkpoint. Use a new directory when publishing after a changed-layout restore.
Cross-runtime stream migration and crash durability remain outside this format.
"""
function HybridPlasmaPIC.save_mpi_checkpoint(dir, st::DistributedCollisionalEMPIC)
    context = "Pencil collisional electromagnetic checkpoint"
    return _pencil_collision_operation(st, context) do
        comm = st.g.fft.comm
        rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
        raw_dir, common, _, _ = _pencil_cem_checkpoint_agreement(st, dir, nranks, context)
        _pencil_cem_agreement(st, st.species, context)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "save ownership") do
            _pencil_owned_particles(st.species, st.g, st.inner._layout)
        end
        _pencil_pic_charges(st.inner, st.species, context)
        _pencil_cem_records_work(st) &&
            _pencil_cem_require_work_endpoint(st, st.species, st.endpoint_work, context)
        state, phase =
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "complete snapshot preparation") do
                clock = _pencil_collision_checkpoint_phase(st)
                record = merge(
                    common,
                    clock,
                    (
                        rank = rank,
                        inner = _pencil_empic_checkpoint_snapshot(st.inner, rank, nranks),
                    ),
                    _pencil_collision_rank_rng_payload(st),
                )
                record, clock
            end
        return _pencil_checkpoint_publish(
            path -> _pencil_cem_manifest(path, st, nranks),
            _ -> state,
            (generation, rank_files, rank_sha256) ->
                merge(common, phase, (; generation, rank_files, rank_sha256)),
            raw_dir,
            _PENCIL_CEM_POLICY,
            comm,
        )
    end
end

"""
    load_mpi_checkpoint!(st::DistributedCollisionalEMPIC, dir;
        repartition=false, rng_redistribution=nothing)

Collectively restore one complete matching-layout physical and collision generation.
Destination physical, clock, phase and old RNG values may be stale; valid fixed
configuration and stock writable storage are required. Incoming physical fields
restore verbatim without migration, current redeposition or Maxwell; counts may change via prepared leaves.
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
    st::DistributedCollisionalEMPIC,
    dir;
    repartition = false,
    rng_redistribution = nothing,
)
    context = "Pencil collisional electromagnetic checkpoint"
    return _pencil_collision_operation(st, context) do
        comm = st.g.fft.comm
        nranks = Int(MPI.Comm_size(comm))
        options = (; repartition, rng_redistribution)
        raw_dir, config =
            _pencil_cem_checkpoint_agreement(st, dir, nranks, context; options...)
        _pencil_cem_agreement(st, st.species, context; ready = false)
        manifest, location = _pencil_checkpoint_open(raw_dir, _PENCIL_CEM_POLICY, comm) do path
            _pencil_cem_manifest(path, st, nranks; repartition)
        end
        saved = HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank restore") do
            _pencil_collision_read_ranks(
                st,
                manifest,
                location,
                config,
                _pencil_collision_phase_fields(st, _PENCIL_CEM_PHASE),
                _PENCIL_EMPIC_CHECKPOINT_PHASE,
                _PENCIL_CEM_POLICY,
                _pencil_empic_read_ranks,
            )
        end
        (; particles) = saved.inner
        _pencil_pic_charges(st.inner, particles, context)
        _pencil_collision_check_endpoint(st, manifest, particles, context)
        return _pencil_collision_publish_prepared!(
            _pencil_empic_restore_prepared!,
            st,
            saved,
            manifest,
        )
    end
end
