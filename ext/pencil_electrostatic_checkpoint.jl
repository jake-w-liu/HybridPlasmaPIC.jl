const _PENCIL_ES_POLICY = (
    manifest = "pencil_electrostatic_manifest.ser",
    prefix = "_pencil_electrostatic_",
    tag = :pencil_electrostatic_manifest,
    label = "Pencil electrostatic",
)
const _PENCIL_ES_CHECKPOINT_PHASE = (:initialized, :primed, :last_dt, :time, :step)

function _pencil_es_checkpoint_config(model::DistributedElectrostaticPIC, nranks)
    schema, integrator, charge = if model.shape isa HybridPlasmaPIC.PCS
        (3, :shared_pcs_leapfrog_v1, :exact_original_pcs_route_round_once_v1)
    elseif model.shape isa HybridPlasmaPIC.TSC
        (2, :shared_tsc_leapfrog_v1, :exact_original_tsc_route_round_once_v1)
    else
        (1, :shared_cic_leapfrog_v1, :exact_original_cic_route_round_once_v1)
    end
    return merge(
        (
            schema = schema,
            model = :distributed_electrostatic_pic,
            integrator_policy = integrator,
            charge_policy = charge,
            derivative_policy = :represented_odd_nyquist_zero_poisson_v1,
            layout_policy = :matching_physical_pencil_cic_anchor_v1,
        ),
        _pencil_es_bound_config(model),
        (nranks = nranks,),
    )
end

function _pencil_es_checkpoint_agreement(
    model::DistributedElectrostaticPIC{T},
    dir,
    nranks;
    repartition = false,
) where {T}
    return _agree_configuration(model.g.fft.comm, "Pencil electrostatic checkpoint") do
        _pencil_es_mode(T)
        _pencil_checkpoint_check_options(dir, repartition)
        String(dir), _pencil_es_checkpoint_config(model, nranks), repartition
    end
end

function _pencil_es_checkpoint_clock(record, ::Type{T}) where {T}
    _pencil_checkpoint_clock(record, T, _PENCIL_ES_POLICY.label)
    return _pencil_pic_phase_values(
        record.initialized,
        record.primed,
        record.last_dt,
        record.time,
        record.step,
    )
end

function _pencil_es_manifest(
    path,
    model::DistributedElectrostaticPIC{T},
    nranks;
    repartition = false,
) where {T}
    return _pencil_checkpoint_model_manifest(
        record -> _pencil_es_checkpoint_clock(record, T),
        path,
        _pencil_es_checkpoint_config(model, nranks),
        _PENCIL_ES_CHECKPOINT_PHASE,
        model.g.n,
        _PENCIL_ES_POLICY;
        repartition,
    )
end

function _pencil_es_checkpoint_snapshot(model, rank, nranks)
    merge(
        _pencil_es_checkpoint_config(model, nranks),
        (
            initialized = model.initialized[],
            primed = model.primed[],
            last_dt = model.last_dt[],
            time = model.time[],
            step = model.step[],
            rank = rank,
        ),
        _pencil_checkpoint_layout(model.rho),
        (
            fields = (E = map(parent, model.E), rho = parent(model.rho)),
            species = map(HybridPlasmaPIC._checkpoint_particle_state, model.owners),
        ),
    )
end

"""
    save_mpi_checkpoint(dir, model::DistributedElectrostaticPIC) -> manifest_path

Collectively checkpoint an initialized matching-layout periodic ES collection.
Each rank writes its owned E/rho and ordered local particle records.
Configuration, actual ownership and common leapfrog/clock phase are explicit;
derived charge ledgers follow from the saved physical state, not extra scratch.
Plans, communicators, lookup/ghost/staged storage are omitted. Each rank file
closes before the checksummed manifest atomically publishes a unique generation.

An existing checkpoint directory must match the current cached bound q/m and
configuration. After a scalar-rebinding refresh, use another directory. Earlier
generation/configuration/read/write failures preserve the prior manifest;
superseded cleanup failure reports the new checkpoint already usable. Shared
filesystem, exclusive access, trusted Serialization, MPI/fatal-resource and
no-crash-durability limits match the physical-pencil Maxwell checkpoint.
"""
function HybridPlasmaPIC.save_mpi_checkpoint(dir, model::DistributedElectrostaticPIC)
    comm = model.g.fft.comm
    rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    context = "Pencil electrostatic checkpoint"
    raw_dir, common, _ = _pencil_es_checkpoint_agreement(model, dir, nranks)
    _pencil_es_agreement(model, model.owners, context)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "save particle ownership") do
        _pencil_owned_particles(model.owners, model.g, model._layout)
    end
    _pencil_pic_charges(model, model.owners, context)
    state = HybridPlasmaPIC._mpi_collective_stage(comm, context, "snapshot preparation") do
        _pencil_es_checkpoint_snapshot(model, rank, nranks)
    end
    phase = NamedTuple{_PENCIL_ES_CHECKPOINT_PHASE}(state)
    return _pencil_checkpoint_publish(
        path -> _pencil_es_manifest(path, model, nranks),
        _ -> state,
        (generation, rank_files, rank_sha256) ->
            merge(common, phase, (; generation, rank_files, rank_sha256)),
        raw_dir,
        _PENCIL_ES_POLICY,
        comm,
    )
end

function _pencil_es_read_ranks(
    model::DistributedElectrostaticPIC{T},
    manifest,
    location;
    options...,
) where {T}
    (; label) = _PENCIL_ES_POLICY
    phases = _PENCIL_ES_CHECKPOINT_PHASE
    live = (E = model.E, rho = model.rho)
    configuration = merge(
        _pencil_es_checkpoint_config(model, manifest.nranks),
        (; manifest.owned_ranges),
    )
    function check(state, rank, layout, owned)
        fields = (keys(configuration)..., keys(layout)..., :fields, :species)
        _pencil_checkpoint_rank_header(state, manifest, rank, fields, phases, label)
        _pencil_checkpoint_matches(state, configuration, label)
        _pencil_checkpoint_rank_fields(state, live, layout, T, label)
        return _pencil_checkpoint_rank_species(state, model, owned, label)
    end
    particles = _pencil_checkpoint_read_model!(
        check,
        fields -> (fields.E..., fields.rho),
        (model._candidate_E..., model._candidate_rho),
        model,
        manifest,
        location,
        label;
        options...,
    )
    return (; particles, clock = manifest)
end

"""
    load_mpi_checkpoint!(model::DistributedElectrostaticPIC, dir; repartition=false) -> model

Collectively restore cached model policy/q/m and, by default, matching rank
count and pencil ownership/permutation. Destination physical values and clock/phase
may be stale; valid ordinary storage/configuration is required. Source checksum,
typed phase, particles, fields, ownership and original physical neutrality pass
on all ranks before publication. Local counts may change through fully prepared
same-type leaves; ParticleSet owners, field arrays and phase Ref identities persist.
E/rho restore verbatim, without migration or a Poisson solve. Derived lookup/ghost
and particle/FFT scratch is omitted and reused by later normal staging.

With `repartition=true`, allow different rank counts or physical-pencil layouts
of the same global grid. Every destination reads the saved files intersecting its
owned cells and restores their raw field samples and owned particles without a
field solve. All ranks must agree on this option. Same-layout loads use the
original rank-local path by default.

No current-phase agreement, public resizing or late validation occurs on restore.
Shared-filesystem/exclusive-access, trusted-Serialization and MPI/fatal-resource
exclusions match save.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(
    model::DistributedElectrostaticPIC,
    dir;
    repartition = false,
)
    comm = model.g.fft.comm
    nranks = Int(MPI.Comm_size(comm))
    context = "Pencil electrostatic checkpoint"
    raw_dir, _ = _pencil_es_checkpoint_agreement(model, dir, nranks; repartition)
    manifest, location = _pencil_checkpoint_open(raw_dir, _PENCIL_ES_POLICY, comm) do path
        _pencil_es_manifest(path, model, nranks; repartition)
    end
    saved = HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank restore preparation") do
        _pencil_es_read_ranks(model, manifest, location)
    end
    # This collective checks source values only. Destination clocks/phase and
    # particle values are still replaceable, and no field reconstruction occurs.
    _pencil_pic_charges(model, saved.particles, context)
    return _pencil_es_restore_prepared!(model, saved)
end

# The candidate fields and the particles are complete on every rank, so nothing here can fail.
function _pencil_es_restore_prepared!(model, saved)
    _pencil_restore_particles!(model, saved)
    return _pencil_es_publish_fields!(model)
end
