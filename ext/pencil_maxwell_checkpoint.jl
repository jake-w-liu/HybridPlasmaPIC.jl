const _PENCIL_MAXWELL_POLICY = (
    manifest = "pencil_maxwell_manifest.ser",
    prefix = "_pencil_maxwell_",
    tag = :pencil_maxwell_manifest,
    label = "Pencil Maxwell",
)
const _PENCIL_MAXWELL_CHECKPOINT_PHASE = (:time, :step)

function _pencil_maxwell_checkpoint_config(model::DistributedMaxwellVacuum{T}, nranks) where {T}
    return (
        schema = 2,
        model = :distributed_maxwell_vacuum,
        integrator_policy = :synchronized_spectral_kdk_exact_affine_v1,
        derivative_policy = :represented_odd_nyquist_zero_curl_v1,
        layout_policy = :matching_physical_pencil_v1,
        T = T,
        n = model.g.n,
        L = model.g.L,
        dx = model.g.dx,
        c = model.c,
        nranks = nranks,
        owned_ranges = Tuple(_pencil_particle_layout(model.g).by_rank),
    )
end

function _pencil_maxwell_checkpoint_agreement(
    model::DistributedMaxwellVacuum{T},
    dir,
    nranks;
    repartition = false,
) where {T}
    return _agree_configuration(model.g.fft.comm, "Pencil Maxwell checkpoint") do
        _distributed_maxwell_mode(T)
        _pencil_checkpoint_check_options(dir, repartition)
        String(dir), _pencil_maxwell_checkpoint_config(model, nranks), repartition
    end
end

function _pencil_maxwell_checkpoint_clock(record, ::Type{T}) where {T}
    record.time isa T && isfinite(record.time) && record.time >= zero(T) ||
        throw(ArgumentError("Pencil Maxwell checkpoint time must be finite, nonnegative and $T"))
    record.step isa Int && record.step >= 0 ||
        throw(ArgumentError("Pencil Maxwell checkpoint step must be a nonnegative Int"))
    return nothing
end

function _pencil_maxwell_manifest(
    path,
    model::DistributedMaxwellVacuum{T},
    nranks;
    repartition = false,
) where {T}
    return _pencil_checkpoint_model_manifest(
        record -> _pencil_maxwell_checkpoint_clock(record, T),
        path,
        _pencil_maxwell_checkpoint_config(model, nranks),
        _PENCIL_MAXWELL_CHECKPOINT_PHASE,
        model.g.n,
        _PENCIL_MAXWELL_POLICY;
        repartition,
    )
end

"""
    save_mpi_checkpoint(dir, model::DistributedMaxwellVacuum) -> manifest_path

Collectively checkpoint the periodic physical-pencil Maxwell state. Each rank
writes only its six owned-cell arrays. The manifest records the configuration,
the phase, the pencils of all ranks, the canonical rank files and their SHA-256
digests; its serialized payload is checksummed before atomic publication. No
plan, communicator or scratch is serialized. Every rank file closes before the
manifest replaces the prior checkpoint. Pre-publication failure preserves the
old manifest; superseded cleanup failure reports the new checkpoint already usable.

The directory is shared and has exclusive save/load access. Generation symlinks
and noncanonical rank names reject; cleanup never removes unknown files or recurses.
Path resolution retains symlink/`..` semantics. MPI/fatal resource exclusions,
trusted Julia Serialization files and no crash-durability guarantee apply.
"""
function HybridPlasmaPIC.save_mpi_checkpoint(dir, model::DistributedMaxwellVacuum)
    comm = model.g.fft.comm
    rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    context = "Pencil Maxwell checkpoint"
    raw_dir, configuration, _ = _pencil_maxwell_checkpoint_agreement(model, dir, nranks)
    _distributed_maxwell_state_agreement(model, context)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "save preflight") do
        _distributed_maxwell_finite_fields(model.fields)
    end
    common = merge(configuration, (time = model.time[], step = model.step[]))
    return _pencil_checkpoint_publish(
        path -> _pencil_maxwell_manifest(path, model, nranks),
        _ -> merge(
            common,
            (; rank),
            _pencil_checkpoint_layout(first(model.fields.E)),
            (; fields = map(components -> map(parent, components), model.fields)),
        ),
        (generation, rank_files, rank_sha256) ->
            merge(common, (; generation, rank_files, rank_sha256)),
        raw_dir,
        _PENCIL_MAXWELL_POLICY,
        comm,
    )
end

function _pencil_maxwell_read_fields!(
    model::DistributedMaxwellVacuum{T},
    manifest,
    location,
) where {T}
    (; label) = _PENCIL_MAXWELL_POLICY
    phases = _PENCIL_MAXWELL_CHECKPOINT_PHASE
    configuration = merge(
        _pencil_maxwell_checkpoint_config(model, manifest.nranks),
        (; manifest.owned_ranges),
    )
    function check(state, rank, layout, owned)
        fields = (keys(configuration)..., keys(layout)..., :fields)
        _pencil_checkpoint_rank_header(state, manifest, rank, fields, phases, label)
        _pencil_checkpoint_matches(state, configuration, label)
        return _pencil_checkpoint_rank_fields(state, model.fields, layout, T, label)
    end
    return _pencil_checkpoint_read_ranks!(
        check,
        fields -> (fields.E..., fields.B...),
        (model._candidate.E..., model._candidate.B...),
        manifest,
        location,
        label,
    )
end

"""
    load_mpi_checkpoint!(model::DistributedMaxwellVacuum, dir; repartition=false) -> model

Collectively restore a checkpoint of [`save_mpi_checkpoint`](@ref). The verified
manifest must match the configuration of the model. Each rank checks the digests
of the files that it reads and decodes their fields into private storage. After
all ranks succeed, the six fields and the clock are replaced. Stale destination
values are replaceable; physical arrays and clock Ref identities persist.

By default the number of ranks and their pencils must match. With
`repartition=true`, each rank copies the intersections of its pencil with the
saved ones, so both can differ. The global grid and vacuum wave speed must
match. All ranks must agree on the mode. Plans and scratch retain the destination
layout. The shared-filesystem, exclusive-access, schema, and MPI/fatal-resource
limits of save apply.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(
    model::DistributedMaxwellVacuum,
    dir;
    repartition = false,
)
    comm = model.g.fft.comm
    nranks = Int(MPI.Comm_size(comm))
    raw_dir, _ = _pencil_maxwell_checkpoint_agreement(model, dir, nranks; repartition)
    manifest, location = _pencil_checkpoint_open(raw_dir, _PENCIL_MAXWELL_POLICY, comm) do path
        _pencil_maxwell_manifest(path, model, nranks; repartition)
    end
    context = "Pencil Maxwell checkpoint"
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank restore preparation") do
        _pencil_maxwell_read_fields!(model, manifest, location)
    end
    return _distributed_maxwell_publish!(model, manifest.time, manifest.step)
end
