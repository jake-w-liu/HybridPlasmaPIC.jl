# The report is a typed named record on disk. Its exact rational reservoirs
# must compare by value across separate deserializations on different ranks.
const _PENCIL_IMPLICIT_POLICY = (
    manifest = "pencil_implicit_empic_manifest.ser",
    prefix = "_pencil_implicit_empic_",
    tag = :pencil_implicit_empic_manifest,
    label = "Pencil implicit electromagnetic",
)
const _PENCIL_IMPLICIT_PHASE = (:initialized, :time, :step, :last_dt, :last_report)
# Old files projected even exactly transverse fields through the FFT.
# Preserve the operation order on continuation, including a second save.
function _implicit_checkpoint_legacy(record)
    hasproperty(record, :configuration) && record.configuration isa NamedTuple ||
        throw(ArgumentError("invalid implicit EM checkpoint configuration"))
    return !haskey(record.configuration, :projection)
end
function _implicit_checkpoint_config(st, legacy = st._legacy_projection)
    config = st.n_sub == 1 ? st._configuration : merge(st._configuration, (; st.n_sub))
    legacy || (config = merge(config, (; projection = :transverse_lines_v1)))
    return (
        schema = (HPIC._implicit_em_reduce_turns(st) ? 2 : 1) +
                 (HPIC._implicit_em_component_forcing(st) ? 2 : 0) +
                 4 * HPIC._implicit_em_shape_index(st.shape) +
                 (st.n_sub == 1 ? 0 : 12),
        model = :distributed_implicit_empic,
        configuration = config,
        layout_policy = :physical_pencil_cic_anchor_v1,
        owned_ranges = Tuple(st._layout.by_rank),
        nranks = length(st._layout.by_rank),
    )
end

function _implicit_checkpoint_report(st::DistributedImplicitEMPIC{T}, record) where {T}
    record.initialized === true || throw(ArgumentError("implicit EM checkpoint is uninitialized"))
    report = if record.last_report !== nothing
        R = HPIC.ImplicitEMSolveReport{T}
        row = record.last_report
        row isa NamedTuple &&
            keys(row) == fieldnames(R) &&
            all(i -> getfield(row, i) isa fieldtype(R, i), 1:fieldcount(R)) ||
            throw(ArgumentError("invalid implicit EM checkpoint report"))
        R(values(row)...)
    end
    HPIC._implicit_em_phase(st, true, record.time, record.step, record.last_dt, report)
    return report
end

function _implicit_manifest(st, path; repartition = false)
    saved = _pencil_checkpoint_manifest(path, _PENCIL_IMPLICIT_POLICY)
    return _pencil_checkpoint_model_record(
        record -> _implicit_checkpoint_report(st, record),
        saved,
        _implicit_checkpoint_config(st, _implicit_checkpoint_legacy(saved)),
        _PENCIL_IMPLICIT_PHASE,
        st.g.n,
        _PENCIL_IMPLICIT_POLICY;
        repartition,
    )
end

function _implicit_checkpoint_options(st, dir, repartition)
    return _agree_configuration(st.g.fft.comm, _PENCIL_IMPLICIT_POLICY.label) do
        _pencil_checkpoint_check_options(dir, repartition)
        String(dir), repartition
    end
end

"""
    save_mpi_checkpoint(directory, model::DistributedImplicitEMPIC)

Collectively publish the current synchronous state and last solve report.
The checksummed manifest names rank files with local particles, E, B, both
currents and both charge endpoints. No solver iterates or FFT plans are saved.
"""
function HPIC.save_mpi_checkpoint(dir, st::DistributedImplicitEMPIC)
    return _with_implicit_pencils(st) do
        comm, policy = st.g.fft.comm, _PENCIL_IMPLICIT_POLICY
        _implicit_agreement(st, st.owners, :save)
        raw_dir, _ = _implicit_checkpoint_options(st, dir, false)
        _implicit_ready!(st, st.fields, st.owners, st.last_report)
        common, state = HPIC._mpi_collective_stage(comm, policy.label, "snapshot preparation") do
            common = merge(_implicit_checkpoint_config(st), _implicit_phase(st))
            fields = HPIC._implicit_em_field_state(HPIC._implicit_em_local_fields(st))
            species = map(HPIC._checkpoint_particle_state, st.owners)
            layout = _pencil_checkpoint_layout(st.fields.rho_np1)
            rank = Int(MPI.Comm_rank(comm))
            common, merge(common, layout, (; rank, fields, species))
        end
        _pencil_checkpoint_publish(
            path -> _implicit_manifest(st, path),
            _ -> state,
            (generation, rank_files, rank_sha256) ->
                merge(common, (; generation, rank_files, rank_sha256)),
            raw_dir,
            policy,
            comm,
        )
    end
end

function _implicit_read_ranks!(st::DistributedImplicitEMPIC{T}, manifest, location) where {T}
    label = _PENCIL_IMPLICIT_POLICY.label
    legacy = _implicit_checkpoint_legacy(manifest)
    config =
        merge(_implicit_checkpoint_config(st, legacy), (; manifest.nranks, manifest.owned_ranges))
    function check(@nospecialize(state), rank, layout, owned)
        header = (keys(config)..., keys(layout)..., :fields, :species)
        _pencil_checkpoint_rank_header(state, manifest, rank, header, _PENCIL_IMPLICIT_PHASE, label)
        _pencil_checkpoint_matches(state, config, label)
        _pencil_checkpoint_rank_fields(state, st.fields, layout, T, label)
        if manifest.step == 0
            (; J, Jraw, rho_n, rho_np1) = state.fields
            _pencil_empic_phase_fields((J..., Jraw...), rho_n, rho_np1, 0)
        end
        populations = _pencil_checkpoint_rank_species(state, st, owned, label)
        HPIC._implicit_em_particles(st, populations)
        return populations
    end
    candidate = _implicit_pencils(st.g, st.work.endpoint)
    particles = _pencil_checkpoint_read_model!(
        check,
        _implicit_pencil_arrays,
        _implicit_pencil_arrays(candidate),
        st,
        manifest,
        location,
        label,
    )
    return particles, candidate, _implicit_checkpoint_report(st, manifest)
end

"""
    load_mpi_checkpoint!(model::DistributedImplicitEMPIC, directory; repartition=false)

Restore saved synchronous fields, source history and marker provenance.
With `repartition=true` the physical pencils and rank count may change. All
checks, including charge and constraint replay, precede collective publication.
"""
function HPIC.load_mpi_checkpoint!(st::DistributedImplicitEMPIC, dir; repartition = false)
    return _with_implicit_pencils(st) do
        comm, policy = st.g.fft.comm, _PENCIL_IMPLICIT_POLICY
        _implicit_agreement(st, st.owners, :restore)
        raw_dir, _ = _implicit_checkpoint_options(st, dir, repartition)
        manifest, location = _pencil_checkpoint_open(raw_dir, policy, comm) do path
            _implicit_manifest(st, path; repartition)
        end
        particles, candidate, report =
            HPIC._mpi_collective_stage(comm, policy.label, "read ranks") do
                _implicit_read_ranks!(st, manifest, location)
            end
        legacy = _implicit_checkpoint_legacy(manifest)
        _implicit_ready!(st, candidate, particles, report)
        _implicit_publish!(st, particles, manifest.time, manifest.step, manifest.last_dt, report)
        st._legacy_projection = legacy
        st
    end
end
