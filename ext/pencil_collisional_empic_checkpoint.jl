# Each checksummed generation owns complete physical state and collision replay metadata.
const _PENCIL_CEM_MANIFEST = "pencil_collisional_empic_manifest.ser"
const _PENCIL_CEM_GENERATION = "_pencil_collisional_empic_"
const _PENCIL_CEM_POLICY = (
    prefix = _PENCIL_CEM_GENERATION,
    tag = :pencil_collisional_empic_manifest,
    label = "Pencil collisional electromagnetic",
)
const _PENCIL_CEM_PHASE = (_PENCIL_EMPIC_CHECKPOINT_PHASE..., :phase, :source_time, :source_count)

function _pencil_cem_checkpoint_config(st, nranks)
    config = _pencil_collision_checkpoint_config(
        st,
        _pencil_empic_checkpoint_config(st.inner, nranks; allow_tsc = true),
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

function _pencil_collision_prepare_extra(st::DistributedCollisionalEMPIC, phase, inner, context)
    extra =
        _pencil_cem_witnesses_clock(st) ? (source_previous_time = phase.source_previous_time,) : (;)
    _pencil_cem_records_work(st) || return extra
    _pencil_cem_require_work_endpoint(st, inner.particles, phase.endpoint_work, context)
    return HybridPlasmaPIC._mpi_collective_stage(
        st.g.fft.comm,
        context,
        "detached EMPIC work ledger",
    ) do
        merge(extra, (endpoint_work = deepcopy(phase.endpoint_work),))
    end
end

function _pencil_collision_restore_extra!(st::DistributedCollisionalEMPIC, saved)
    _pencil_cem_witnesses_clock(st) && (st.source_previous_time = saved.source_previous_time)
    _pencil_cem_records_work(st) && (st.endpoint_work = saved.endpoint_work)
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
        dir isa AbstractString && !isempty(dir) ||
            throw(ArgumentError("checkpoint directory must be a nonempty string"))
        repartition isa Bool || throw(ArgumentError("checkpoint repartition must be Bool"))
        policy = _pencil_collision_redistribution_policy(st, repartition, rng_redistribution)
        (String(dir), _pencil_cem_checkpoint_config(st, nranks), repartition, policy)
    end
end

function _pencil_cem_manifest(path, st, nranks; repartition = false)
    envelope = HybridPlasmaPIC.Serialization.deserialize(path)
    _pencil_empic_checkpoint_keys(envelope, (:schema, :model, :payload, :sha256))
    envelope.schema === 1 && envelope.model === _PENCIL_CEM_POLICY.tag ||
        throw(ArgumentError("unsupported Pencil collisional EMPIC manifest envelope"))
    envelope.payload isa Vector{UInt8} ||
        throw(ArgumentError("checkpoint payload must be serialized bytes"))
    digest = _pencil_checkpoint_digest(envelope.sha256, _PENCIL_CEM_POLICY.label)
    bytes2hex(HybridPlasmaPIC.SHA.sha256(envelope.payload)) == digest ||
        throw(ArgumentError("Pencil collisional EMPIC manifest checksum mismatch"))
    record = HybridPlasmaPIC._deserialize_mpi_payload(NamedTuple, envelope.payload)
    configuration = _pencil_cem_checkpoint_config(st, nranks)
    _pencil_empic_checkpoint_keys(
        record,
        (
            keys(configuration)...,
            _pencil_collision_phase_fields(st, _PENCIL_CEM_PHASE)...,
            :generation,
            :rank_files,
            :rank_sha256,
        ),
    )
    if repartition
        configuration = _pencil_collision_repartition_config(
            st,
            configuration,
            record,
            _PENCIL_CEM_POLICY.label,
        )
    end
    _pencil_collision_checkpoint_common(record, st, configuration, eltype(st.g.L))
    source_ranks = configuration.inner_config.nranks
    record.generation isa String || throw(ArgumentError("checkpoint generation must be a String"))
    _pencil_checkpoint_generation_name(
        record.generation,
        _PENCIL_CEM_GENERATION,
        _PENCIL_CEM_POLICY.label,
    )
    files = ntuple(r -> HybridPlasmaPIC._mpi_checkpoint_rank_filename(r), source_ranks)
    record.rank_files isa Tuple && isequal(record.rank_files, files) ||
        throw(ArgumentError("Pencil collisional EMPIC requires canonical ordered rank filenames"))
    record.rank_sha256 isa Tuple && length(record.rank_sha256) == source_ranks ||
        throw(ArgumentError("Pencil collisional EMPIC requires one rank checksum per rank"))
    for digest in record.rank_sha256
        _pencil_checkpoint_digest(digest, _PENCIL_CEM_POLICY.label)
    end
    return record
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
            _pencil_collision_cell_admission(st.inner, st.species)
        end
        _pencil_pic_charges(st.inner, st.species, context)
        _pencil_cem_records_work(st) &&
            _pencil_cem_require_work_endpoint(st, st.species, st.endpoint_work, context)
        state, phase =
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "complete snapshot preparation") do
                phase = _pencil_collision_checkpoint_phase(st)
                state = merge(
                    common,
                    phase,
                    (
                        rank = rank,
                        inner = _pencil_empic_checkpoint_snapshot(st.inner, rank, nranks),
                    ),
                    _pencil_collision_rank_rng_payload(st),
                )
                state, phase
            end
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "directory setup") do
            rank == 0 && mkpath(raw_dir)
        end
        directory = first(_agree_configuration(comm, context) do
            (realpath(raw_dir),)
        end)
        manifest_path = joinpath(directory, _PENCIL_CEM_MANIFEST)
        previous, owned_generation =
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation setup") do
                if rank == 0
                    old =
                        ispath(manifest_path) ? _pencil_cem_manifest(manifest_path, st, nranks) :
                        nothing
                    if old !== nothing
                        location = _pencil_checkpoint_generation_path(
                            directory,
                            old.generation,
                            _PENCIL_CEM_GENERATION,
                            _PENCIL_CEM_POLICY.label,
                        )
                        for r = 1:nranks
                            _pencil_checkpoint_file_digest(
                                joinpath(location, old.rank_files[r]),
                                _PENCIL_CEM_POLICY.label,
                            ) == old.rank_sha256[r] || throw(
                                ArgumentError(
                                    "superseded Pencil collisional EMPIC rank checksum mismatch",
                                ),
                            )
                        end
                    end
                    old,
                    basename(
                        mktempdir(directory; prefix = _PENCIL_CEM_GENERATION, cleanup = false),
                    )
                else
                    nothing, ""
                end
            end
        _pencil_pic_write_prepared(
            directory,
            manifest_path,
            previous,
            owned_generation,
            state,
            common,
            phase,
            _PENCIL_CEM_POLICY,
            comm,
            rank,
            nranks,
            context,
        )
    end
end

function _pencil_cem_prepare_rank(state, manifest, st, rank, nranks)
    config = _pencil_cem_checkpoint_config(st, nranks)
    phases = _pencil_collision_phase_fields(st, _PENCIL_CEM_PHASE)
    _pencil_collision_rank_envelope(state, manifest, st, rank, config, phases)
    _pencil_empic_checkpoint_keys(
        state.inner,
        (
            keys(config.inner_config)...,
            _PENCIL_EMPIC_CHECKPOINT_PHASE...,
            :rank,
            keys(_pencil_empic_checkpoint_layout(st.inner))...,
            :fields,
            :species,
        ),
    )
    for name in _PENCIL_EMPIC_CHECKPOINT_PHASE
        isequal(getproperty(state.inner, name), getproperty(state, name)) ||
            throw(ArgumentError("Pencil collisional EMPIC nested physical phase differs"))
    end
    rng = _pencil_collision_checkpoint_rng(st, state)
    _pencil_collision_incoming_configuration(st, state.inner, state.coulomb_log, rng)
    inner = _pencil_empic_prepare_rank_state(state.inner, state.inner, st.inner, rank, nranks)
    _pencil_collision_cell_admission(st.inner, inner.particles)
    _pencil_cem_roles(st, inner.particles)
    return (
        inner = inner,
        rng = rng,
        collision_epoch = st.collision_seed === nothing ? zero(UInt64) : state.collision_epoch,
        source_time = state.source_time,
        source_count = state.source_count,
    )
end

"""
    load_mpi_checkpoint!(st::DistributedCollisionalEMPIC, dir;
        repartition=false, rng_redistribution=nothing)

Collectively restore one complete matching-layout physical and collision generation.
Destination physical, clock, phase and old RNG values may be stale; valid fixed
configuration and stock writable storage are required. Incoming physical fields
restore verbatim without migration, current redeposition or Maxwell; counts may change via prepared leaves.
All validation/detachment and collective gates precede stock copies and ordinary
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
        rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
        options = (; repartition, rng_redistribution)
        raw_dir, config, repartition, _ =
            _pencil_cem_checkpoint_agreement(st, dir, nranks, context; options...)
        _pencil_cem_agreement(st, st.species, context; ready = false, values = false)
        directory = first(_agree_configuration(comm, context) do
            (realpath(raw_dir),)
        end)
        manifest = first(
            _agree_configuration(comm, context) do
                record = _pencil_cem_manifest(
                    joinpath(directory, _PENCIL_CEM_MANIFEST),
                    st,
                    nranks;
                    repartition,
                )
                _pencil_checkpoint_generation_path(
                    directory,
                    record.generation,
                    _PENCIL_CEM_GENERATION,
                    _PENCIL_CEM_POLICY.label,
                )
                (record,)
            end,
        )
        saved = HybridPlasmaPIC._mpi_collective_stage(
            comm,
            context,
            "complete rank restore preparation",
        ) do
            location = _pencil_checkpoint_generation_path(
                directory,
                manifest.generation,
                _PENCIL_CEM_GENERATION,
                _PENCIL_CEM_POLICY.label,
            )
            if repartition
                source = merge(config, (inner_config = manifest.inner_config,))
                phases = _pencil_collision_phase_fields(st, _PENCIL_CEM_PHASE)
                return _pencil_collision_repartition(
                    st,
                    manifest,
                    location,
                    source,
                    phases,
                    _PENCIL_EMPIC_CHECKPOINT_PHASE,
                    _PENCIL_CEM_POLICY,
                    _pencil_empic_repartition_rank,
                    _pencil_cem_roles,
                )
            end
            path = joinpath(location, manifest.rank_files[rank+1])
            state = _pencil_checkpoint_rank_state(
                path,
                manifest.rank_sha256[rank+1],
                _PENCIL_CEM_POLICY.label,
            )
            _pencil_cem_prepare_rank(state, manifest, st, rank, nranks)
            detached = deepcopy(state)
            _pencil_cem_prepare_rank(detached, manifest, st, rank, nranks)
        end
        _pencil_pic_charges(st.inner, saved.inner.particles, context)
        repartition &&
            _pencil_collision_check_repartition_moments(comm, saved.moment_delta, context)
        elapsed = _pencil_collision_checkpoint_elapsed(st, manifest)
        extra = _pencil_collision_prepare_extra(st, manifest, saved.inner, context)
        return _pencil_collision_publish_prepared!(
            _pencil_empic_restore_prepared!,
            st,
            merge(saved, extra),
            elapsed,
        )
    end
end
