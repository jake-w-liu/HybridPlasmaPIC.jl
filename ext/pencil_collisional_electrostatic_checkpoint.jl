# Each checksummed generation owns complete physical state and collision replay metadata.
const _PENCIL_CES_MANIFEST = "pencil_collisional_electrostatic_manifest.ser"
const _PENCIL_CES_GENERATION = "_pencil_collisional_electrostatic_"
const _PENCIL_CES_POLICY = (
    prefix = _PENCIL_CES_GENERATION,
    tag = :pencil_collisional_electrostatic_manifest,
    label = "Pencil collisional electrostatic",
)
const _PENCIL_CES_PHASE = (_PENCIL_ES_CHECKPOINT_PHASE..., :phase, :source_time, :source_count)

function _pencil_ces_checkpoint_config(st, nranks)
    fixed = _pencil_collision_checkpoint_config(
        st,
        _pencil_es_checkpoint_config(st.inner, nranks; allow_tsc = true),
        :distributed_collisional_espic,
    )
    st.step_policy === :fixed && return fixed
    return merge(
        fixed,
        (
            schema = fixed.schema + 2,
            step_policy = :variable,
            clock_policy = :exact_accumulated_intervals_v1,
        ),
    )
end

function _pencil_ces_checkpoint_phase(st)
    phase = _pencil_collision_checkpoint_phase(st)
    st.step_policy === :fixed && return phase
    return merge(phase, (source_elapsed = deepcopy(st.source_elapsed),))
end

function _pencil_ces_phase_fields(st)
    fields = _pencil_collision_phase_fields(st, _PENCIL_CES_PHASE)
    return st.step_policy === :fixed ? fields : (fields..., :source_elapsed)
end

function _pencil_collision_checkpoint_clock(st::DistributedCollisionalElectrostaticPIC, record)
    st.step_policy === :fixed && return _pencil_collision_checkpoint_fixed_clock(st, record)
    return _pencil_ces_validate_elapsed(
        st,
        record.source_elapsed,
        record.source_time,
        record.source_count,
        record.last_dt,
    )
end

function _pencil_ces_checkpoint_agreement(st, dir, nranks, context; repartition = false)
    return _agree_configuration(st.g.fft.comm, context) do
        _pencil_es_mode(eltype(st.g.L))
        dir isa AbstractString && !isempty(dir) ||
            throw(ArgumentError("checkpoint directory must be a nonempty string"))
        repartition isa Bool || throw(ArgumentError("checkpoint repartition must be Bool"))
        (!repartition || st.collision_seed !== nothing) || throw(
            ArgumentError("collisional repartition requires the global collision_seed policy"),
        )
        (String(dir), _pencil_ces_checkpoint_config(st, nranks), repartition)
    end
end

function _pencil_ces_manifest(path, st, nranks; repartition = false)
    envelope = HybridPlasmaPIC.Serialization.deserialize(path)
    _pencil_es_checkpoint_keys(envelope, (:schema, :model, :payload, :sha256))
    envelope.schema === 1 && envelope.model === _PENCIL_CES_POLICY.tag ||
        throw(ArgumentError("unsupported Pencil collisional ES manifest envelope"))
    envelope.payload isa Vector{UInt8} ||
        throw(ArgumentError("checkpoint payload must be serialized bytes"))
    digest = _pencil_checkpoint_digest(envelope.sha256, _PENCIL_CES_POLICY.label)
    bytes2hex(HybridPlasmaPIC.SHA.sha256(envelope.payload)) == digest ||
        throw(ArgumentError("Pencil collisional ES manifest checksum mismatch"))
    record = HybridPlasmaPIC._deserialize_mpi_payload(NamedTuple, envelope.payload)
    configuration = _pencil_ces_checkpoint_config(st, nranks)
    _pencil_es_checkpoint_keys(
        record,
        (
            keys(configuration)...,
            _pencil_ces_phase_fields(st)...,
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
            _PENCIL_CES_POLICY.label,
        )
    end
    _pencil_collision_checkpoint_common(record, st, configuration, eltype(st.g.L))
    source_ranks = configuration.inner_config.nranks
    record.generation isa String || throw(ArgumentError("checkpoint generation must be a String"))
    _pencil_checkpoint_generation_name(
        record.generation,
        _PENCIL_CES_GENERATION,
        _PENCIL_CES_POLICY.label,
    )
    files = ntuple(r -> HybridPlasmaPIC._mpi_checkpoint_rank_filename(r), source_ranks)
    record.rank_files isa Tuple && isequal(record.rank_files, files) ||
        throw(ArgumentError("Pencil collisional ES requires canonical ordered rank filenames"))
    record.rank_sha256 isa Tuple && length(record.rank_sha256) == source_ranks ||
        throw(ArgumentError("Pencil collisional ES requires one rank checksum per rank"))
    for digest in record.rank_sha256
        _pencil_checkpoint_digest(digest, _PENCIL_CES_POLICY.label)
    end
    return record
end

"""
    save_mpi_checkpoint(dir, st::DistributedCollisionalElectrostaticPIC)

Collectively publish one checksummed generation containing complete E/rho,
ordered rank-owned particles and the completed clock and half phase. The
generation also records the stock rank RNG or the global collision seed and
epoch. The nested physical record binds the chosen CIC or TSC shape.
The variable policy also binds the exact elapsed source time and the
latest carried interval. Use an initialized boundary and matching configuration.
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
        raw_dir, common, _ = _pencil_ces_checkpoint_agreement(st, dir, nranks, context)
        _pencil_ces_agreement(st, st.species, context)
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "save ownership") do
            _pencil_owned_particles(st.species, st.g, st.inner._layout)
            _pencil_collision_cell_admission(st.inner, st.species)
        end
        _pencil_pic_charges(st.inner, st.species, context)
        state, phase =
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "complete snapshot preparation") do
                phase = _pencil_ces_checkpoint_phase(st)
                state = merge(
                    common,
                    phase,
                    (rank = rank, inner = _pencil_es_checkpoint_snapshot(st.inner, rank, nranks)),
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
        manifest_path = joinpath(directory, _PENCIL_CES_MANIFEST)
        previous, owned_generation =
            HybridPlasmaPIC._mpi_collective_stage(comm, context, "generation setup") do
                if rank == 0
                    old =
                        ispath(manifest_path) ? _pencil_ces_manifest(manifest_path, st, nranks) :
                        nothing
                    if old !== nothing
                        location = _pencil_checkpoint_generation_path(
                            directory,
                            old.generation,
                            _PENCIL_CES_GENERATION,
                            _PENCIL_CES_POLICY.label,
                        )
                        for r = 1:nranks
                            _pencil_checkpoint_file_digest(
                                joinpath(location, old.rank_files[r]),
                                _PENCIL_CES_POLICY.label,
                            ) == old.rank_sha256[r] || throw(
                                ArgumentError(
                                    "superseded Pencil collisional ES rank checksum mismatch",
                                ),
                            )
                        end
                    end
                    old,
                    basename(
                        mktempdir(directory; prefix = _PENCIL_CES_GENERATION, cleanup = false),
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
            _PENCIL_CES_POLICY,
            comm,
            rank,
            nranks,
            context,
        )
    end
end

function _pencil_ces_prepare_rank(state, manifest, st, rank, nranks)
    config = _pencil_ces_checkpoint_config(st, nranks)
    phases = _pencil_ces_phase_fields(st)
    _pencil_collision_rank_envelope(state, manifest, st, rank, config, phases)
    _pencil_es_checkpoint_keys(
        state.inner,
        (
            keys(config.inner_config)...,
            _PENCIL_ES_CHECKPOINT_PHASE...,
            :rank,
            keys(_pencil_es_checkpoint_layout(st.inner))...,
            :fields,
            :species,
        ),
    )
    for name in _PENCIL_ES_CHECKPOINT_PHASE
        isequal(getproperty(state.inner, name), getproperty(state, name)) ||
            throw(ArgumentError("Pencil collisional ES nested physical phase differs"))
    end
    rng = _pencil_collision_checkpoint_rng(st, state)
    _pencil_collision_incoming_configuration(st, state.inner, state.coulomb_log, rng)
    inner = _pencil_es_prepare_rank_state(state.inner, state.inner, st.inner, rank, nranks)
    _pencil_collision_cell_admission(st.inner, inner.particles)
    _pencil_ces_roles(st, inner.particles)
    return (
        inner = inner,
        rng = rng,
        collision_epoch = st.collision_seed === nothing ? zero(UInt64) : state.collision_epoch,
        source_time = state.source_time,
        source_count = state.source_count,
    )
end

"""
    load_mpi_checkpoint!(st::DistributedCollisionalElectrostaticPIC, dir; repartition=false)

Collectively restore one complete matching-layout physical and collision generation.
Destination physical, clock, phase and old RNG values may be stale; valid fixed
configuration and stock writable storage are required. Incoming physical fields
restore verbatim without migration/Poisson; counts may change via prepared leaves.
All validation/detachment and collective gates precede stock copies and ordinary
physical publication. No independent inner restore or RNG sidecar is published.

Set `repartition=true` with the matching global `collision_seed` to resume
on a different supported rank count or pencil layout. Fields and particles
are remapped directly and the saved source clock and epoch are retained.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(
    st::DistributedCollisionalElectrostaticPIC,
    dir;
    repartition = false,
)
    context = "Pencil collisional electrostatic checkpoint"
    return _pencil_collision_operation(st, context) do
        comm = st.g.fft.comm
        rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
        raw_dir, config, repartition =
            _pencil_ces_checkpoint_agreement(st, dir, nranks, context; repartition)
        _pencil_ces_agreement(st, st.species, context; ready = false, values = false)
        directory = first(_agree_configuration(comm, context) do
            (realpath(raw_dir),)
        end)
        manifest = first(
            _agree_configuration(comm, context) do
                record = _pencil_ces_manifest(
                    joinpath(directory, _PENCIL_CES_MANIFEST),
                    st,
                    nranks;
                    repartition,
                )
                _pencil_checkpoint_generation_path(
                    directory,
                    record.generation,
                    _PENCIL_CES_GENERATION,
                    _PENCIL_CES_POLICY.label,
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
                _PENCIL_CES_GENERATION,
                _PENCIL_CES_POLICY.label,
            )
            if repartition
                source = merge(config, (inner_config = manifest.inner_config,))
                phases = _pencil_ces_phase_fields(st)
                return _pencil_collision_repartition(
                    st,
                    manifest,
                    location,
                    source,
                    phases,
                    _PENCIL_ES_CHECKPOINT_PHASE,
                    _PENCIL_CES_POLICY,
                    _pencil_es_repartition_rank,
                    _pencil_ces_roles,
                )
            end
            path = joinpath(location, manifest.rank_files[rank+1])
            state = _pencil_checkpoint_rank_state(
                path,
                manifest.rank_sha256[rank+1],
                _PENCIL_CES_POLICY.label,
            )
            _pencil_ces_prepare_rank(state, manifest, st, rank, nranks)
            detached = deepcopy(state)
            _pencil_ces_prepare_rank(detached, manifest, st, rank, nranks)
        end
        _pencil_pic_charges(st.inner, saved.inner.particles, context)
        repartition &&
            _pencil_collision_check_repartition_moments(comm, saved.moment_delta, context)
        elapsed =
            st.step_policy === :variable ? deepcopy(manifest.source_elapsed) : zero(Rational{BigInt})
        # Every fixed stock buffer size and ordinary replacement is prepared;
        # no validation, allocation, resize, normalization or arithmetic follows.
        _pencil_collision_restore_rng!(st, saved.rng)
        _pencil_es_restore_prepared!(st.inner, saved.inner)
        st.source_time = saved.source_time
        st.source_count = saved.source_count
        st.source_elapsed = elapsed
        st.collision_epoch = saved.collision_epoch
        st.phase = :ready
        st
    end
end
