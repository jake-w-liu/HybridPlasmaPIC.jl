const _PENCIL_EMPIC_POLICY = (
    manifest = "pencil_empic_manifest.ser",
    prefix = "_pencil_empic_",
    tag = :pencil_empic_manifest,
    label = "Pencil electromagnetic",
)
const _PENCIL_EMPIC_CHECKPOINT_PHASE = (:initialized, :primed, :last_dt, :time, :step)

function _pencil_empic_checkpoint_config(model::DistributedEMPIC, nranks)
    relativistic = model.relativistic
    pcs = model.shape isa HybridPlasmaPIC.PCS
    base_schema, current, charge = if pcs
        (5, :midpoint_pcs_continuity_dc_raw_other_null_zero_v1, :exact_original_pcs_route_round_once_v1)
    elseif model.shape isa HybridPlasmaPIC.TSC
        (3, :midpoint_tsc_continuity_dc_raw_other_null_zero_v1, :exact_original_tsc_route_round_once_v1)
    else
        (
            relativistic ? 2 : 1,
            :midpoint_cic_continuity_dc_raw_other_null_zero_v1,
            :exact_original_cic_route_round_once_v1,
        )
    end
    # Fixed rows bind their mobile base and the complete mobility mask.
    fixed = !all(model.mobile)
    fixed_rows = if fixed
        (base_schema = base_schema, fixed_population_policy = :stored_zero_velocity_charge_only_v1)
    else
        (;)
    end
    subcycled = model.n_sub > 1
    schema = (fixed ? (pcs ? 6 : 4) : base_schema) + (subcycled ? 16 : 0)
    integrator_policy = if subcycled
        relativistic ? :canonical_relativistic_boris_carried_b_common_subcycles_v1 :
        :canonical_boris_carried_b_common_subcycles_v1
    else
        relativistic ? :canonical_relativistic_boris_carried_b_single_rate_v1 :
        :canonical_boris_carried_b_single_rate_v1
    end
    field_phase =
        subcycled ? :integer_e_x_initial_full_then_carried_fast_b_v_v1 :
        :integer_e_x_initial_full_then_carried_b_v_v1
    return merge(
        (
            schema = schema,
            model = :distributed_empic,
            integrator_policy = integrator_policy,
            current_policy = current,
            charge_policy = charge,
            derivative_policy = :represented_odd_nyquist_zero_v1,
            layout_policy = :matching_physical_pencil_cic_anchor_v1,
            field_phase = field_phase,
            shape = _pencil_shape_tag(model.shape),
            mobility = fixed ? :fixed_rows_charge_only_v1 : :all_mobile,
            relativistic = relativistic,
            n_sub = model.n_sub,
        ),
        fixed_rows,
        _pencil_empic_bound_config(model),
        (nranks = nranks,),
    )
end

function _pencil_empic_checkpoint_agreement(
    model::DistributedEMPIC{T},
    dir,
    nranks;
    repartition = false,
) where {T}
    return _agree_configuration(model.g.fft.comm, "Pencil electromagnetic checkpoint") do
        _pencil_empic_mode(T)
        _pencil_checkpoint_check_options(dir, repartition)
        String(dir), _pencil_empic_checkpoint_config(model, nranks), repartition
    end
end

function _pencil_empic_checkpoint_clock(record, model::DistributedEMPIC{T}) where {T}
    _pencil_checkpoint_clock(record, T, _PENCIL_EMPIC_POLICY.label)
    return _pencil_empic_phase_values(
        record.initialized,
        record.primed,
        record.last_dt,
        record.time,
        record.step,
        model._cfl,
        model.n_sub,
    )
end

function _pencil_empic_manifest(path, model, nranks; repartition = false)
    return _pencil_checkpoint_model_manifest(
        record -> _pencil_empic_checkpoint_clock(record, model),
        path,
        _pencil_empic_checkpoint_config(model, nranks),
        _PENCIL_EMPIC_CHECKPOINT_PHASE,
        model.g.n,
        _PENCIL_EMPIC_POLICY;
        repartition,
    )
end

function _pencil_empic_checkpoint_snapshot(model, rank, nranks)
    merge(
        _pencil_empic_checkpoint_config(model, nranks),
        (
            initialized = model.initialized[],
            primed = model.primed[],
            last_dt = model.last_dt[],
            time = model.time[],
            step = model.step[],
            rank = rank,
        ),
        _pencil_checkpoint_layout(model.rho_np1),
        (
            fields = (
                E = map(parent, model.E),
                B = map(parent, model.B),
                J = map(parent, model.J),
                rho_n = parent(model.rho_n),
                rho_np1 = parent(model.rho_np1),
            ),
            species = map(HybridPlasmaPIC._checkpoint_particle_state, model.owners),
        ),
    )
end

"""
    save_mpi_checkpoint(dir, model::DistributedEMPIC) -> manifest_path

Collectively save an initialized matching-layout EM PIC macro boundary.
Each rank writes E/B/J/rho_n/rho_np1 and complete ordered local particles.
Exact cached configuration, actual layout and sole magnetic/velocity timestep
history persist. Initial current is stored zero with identical density endpoints;
advanced J retains the last corrected midpoint current. No field reconstruction,
count-cache array, plans, communicator or particle/FFT scratch is serialized.

An existing directory must match current cached q/m/c and policy. All canonical
rank files close before the checksummed manifest atomically publishes a unique
generation. Earlier failures preserve its previous manifest; superseded cleanup
failure reports the new checkpoint usable. Shared/exclusive-access, trusted
Serialization, MPI/fatal-resource and no-crash-durability limits match ES save.
"""
function HybridPlasmaPIC.save_mpi_checkpoint(dir, model::DistributedEMPIC)
    comm = model.g.fft.comm
    rank, nranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    context = "Pencil electromagnetic checkpoint"
    raw_dir, common, _ = _pencil_empic_checkpoint_agreement(model, dir, nranks)
    _pencil_empic_agreement(model, model.owners, context)
    HybridPlasmaPIC._mpi_collective_stage(comm, context, "save particle ownership") do
        _pencil_owned_particles(model.owners, model.g, model._layout)
    end
    _pencil_pic_charges(model, model.owners, context)
    state = HybridPlasmaPIC._mpi_collective_stage(comm, context, "snapshot preparation") do
        _pencil_empic_checkpoint_snapshot(model, rank, nranks)
    end
    phase = NamedTuple{_PENCIL_EMPIC_CHECKPOINT_PHASE}(state)
    return _pencil_checkpoint_publish(
        path -> _pencil_empic_manifest(path, model, nranks),
        _ -> state,
        (generation, rank_files, rank_sha256) ->
            merge(common, phase, (; generation, rank_files, rank_sha256)),
        raw_dir,
        _PENCIL_EMPIC_POLICY,
        comm,
    )
end

function _pencil_empic_read_ranks(
    model::DistributedEMPIC{T},
    manifest,
    location;
    options...,
) where {T}
    (; label) = _PENCIL_EMPIC_POLICY
    phases = _PENCIL_EMPIC_CHECKPOINT_PHASE
    configuration = merge(
        _pencil_empic_checkpoint_config(model, manifest.nranks),
        (; manifest.owned_ranges),
    )
    function check(state, rank, layout, owned)
        fields = (keys(configuration)..., keys(layout)..., :fields, :species)
        _pencil_checkpoint_rank_header(state, manifest, rank, fields, phases, label)
        _pencil_checkpoint_matches(state, configuration, label)
        _pencil_checkpoint_rank_fields(state, _pencil_empic_physical(model), layout, T, label)
        (; J, rho_n, rho_np1) = state.fields
        _pencil_empic_phase_fields(J, rho_n, rho_np1, manifest.step)
        populations = _pencil_checkpoint_rank_species(state, model, owned, label)
        _pencil_empic_populations(model, populations)
        return populations
    end
    particles = _pencil_checkpoint_read_model!(
        check,
        _pencil_empic_field_arrays,
        _pencil_empic_field_arrays(model._candidate),
        model,
        manifest,
        location,
        label;
        options...,
    )
    return (; particles, clock = manifest)
end

"""
    load_mpi_checkpoint!(model::DistributedEMPIC, dir; repartition=false) -> model

Collectively restore cached configuration and, by default, matching rank count
and physical pencil layout.
Old physical values, q/m, phase/clocks, local counts and count-cache entries may
be stale; representation and immutable policy must remain valid. Source checksums,
phase/current history, finite independent fields/particles and ownership validate,
and every same-P leaf plus derived count/scalar row prepares on all ranks before
source physical neutrality and publication. Counts may change, including zero.

Publish saved q/m/leaves and all eleven physical fields verbatim, then prepared
cache rows and typed phase/clock Refs. Owner/field/Ref/cache Vector identities
persist. Derived scratch is omitted. Field samples, including both density
endpoints and current, are copied directly from the saved boundary.

With `repartition=true`, allow a different rank count or physical pencil layout
of the same global grid. Each destination reads the saved files intersecting its
owned box and redistributes their fields and marker records before publication.
All ranks must agree on the mode. The shared-filesystem, exclusive-access and
trusted-Serialization/MPI/fatal-resource premises match save.
"""
function HybridPlasmaPIC.load_mpi_checkpoint!(model::DistributedEMPIC, dir; repartition = false)
    comm = model.g.fft.comm
    nranks = Int(MPI.Comm_size(comm))
    context = "Pencil electromagnetic checkpoint"
    raw_dir, _ = _pencil_empic_checkpoint_agreement(model, dir, nranks; repartition)
    manifest, location = _pencil_checkpoint_open(raw_dir, _PENCIL_EMPIC_POLICY, comm) do path
        _pencil_empic_manifest(path, model, nranks; repartition)
    end
    saved = HybridPlasmaPIC._mpi_collective_stage(comm, context, "rank restore preparation") do
        _pencil_empic_read_ranks(model, manifest, location)
    end
    # This collective checks source values only. Destination clocks/phase and
    # particle values are still replaceable, and no field reconstruction occurs.
    _pencil_pic_charges(model, saved.particles, context)
    return _pencil_empic_restore_prepared!(model, saved)
end

# The candidate fields and the particles are complete on every rank, so nothing here can fail.
function _pencil_empic_restore_prepared!(model, saved)
    _pencil_restore_particles!(model, saved)
    return _pencil_empic_publish_fields!(model)
end
