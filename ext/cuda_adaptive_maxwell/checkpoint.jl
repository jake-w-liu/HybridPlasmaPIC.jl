const _CAM_FIELDS = (:electric, :magnetic)
const _CAM_PAYLOAD = (
    :integrator,
    :schema,
    :configuration,
    :clock,
    :fields,
    :previous,
    :energy,
    :initial_energy,
    :evolution_work,
    :mesh_work,
    :latest,
    :remesh,
    :runtime,
)

_cam_configuration(st) = (;
    origin = st.origin,
    dt = st.dt,
    max_substeps = st.max_substeps,
    solve_rtol = st.solve_rtol,
    max_iterations = st.max_iterations,
)

_cam_runtime(st) = (
    julia = string(VERSION),
    cuda = string(Base.pkgversion(CUDA)),
    device_name = CUDA.name(st.device),
    device_capability = string(CUDA.capability(st.device)),
)

function _cam_host_pair!(arrays, values, sizes = nothing)
    _ch_keys(values, _CAM_FIELDS)
    for (i, a) in enumerate(values)
        a isa Vector{Float64} ||
            throw(ArgumentError("$_CAM_CONTEXT expected ordinary host cochains"))
        sizes === nothing || _ch_host_vector(a, Float64, sizes[i])
        _ch_host_supported((a,))
        push!(arrays, a)
    end
    return nothing
end

function _cam_host_validate(saved, st)
    _ch_keys(saved, _CAM_PAYLOAD)
    if saved.configuration isa NamedTuple && haskey(saved.configuration, :origin)
        _CH._ayt_check_numbering(saved.configuration.origin, st.active.plan.field.topology)
    end
    saved.integrator === :resident_cuda_adaptive_multirate_maxwell &&
        saved.schema === 1 &&
        isequal(saved.configuration, _cam_configuration(st)) ||
        throw(ArgumentError("$_CAM_CONTEXT checkpoint schema or fixed policy differs"))
    saved.clock isa _CAMClock &&
        isfinite(saved.clock.time) &&
        saved.clock.time >= 0 &&
        saved.clock.step >= 0 &&
        saved.clock.finest_step >= saved.clock.step ||
        throw(ArgumentError("$_CAM_CONTEXT checkpoint has an invalid macro clock"))
    saved.energy isa Float64 &&
        isfinite(saved.energy) &&
        saved.energy >= 0 &&
        all(x -> x isa _CAMQ, (saved.initial_energy, saved.evolution_work, saved.mesh_work)) &&
        saved.initial_energy >= 0 &&
        _CH._exact_rational(saved.energy) ==
        saved.initial_energy + saved.evolution_work + saved.mesh_work ||
        throw(ArgumentError("$_CAM_CONTEXT checkpoint energy ledger does not close"))
    saved.latest isa Union{Nothing,_CAMWork} ||
        throw(ArgumentError("$_CAM_CONTEXT checkpoint work record has the wrong type"))
    _ch_keys(saved.runtime, _CYV_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(saved.runtime)) ||
        throw(ArgumentError("$_CAM_CONTEXT checkpoint runtime provenance must be strings"))
    arrays = AbstractArray[]
    _cam_host_pair!(arrays, saved.fields)
    _cam_host_pair!(arrays, saved.previous)
    history = saved.remesh
    if history === nothing
        iszero(saved.mesh_work) || throw(ArgumentError("$_CAM_CONTEXT unexpected remesh work"))
    else
        history isa _CAMRemesh && !isempty(history.entries) ||
            throw(ArgumentError("$_CAM_CONTEXT checkpoint remesh record is invalid"))
        for entry in history.entries
            e0, e1 = entry.represented_before, entry.represented_after
            isfinite(e0) &&
                e0 >= 0 &&
                isfinite(e1) &&
                e1 >= 0 &&
                all(>=(zero(_CAMQ)), values(entry.transfer)) ||
                throw(ArgumentError("$_CAM_CONTEXT remesh work record has an invalid energy"))
        end
        _cam_host_pair!(
            arrays,
            (electric = history.opening_electric, magnetic = history.opening_magnetic),
        )
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("$_CAM_CONTEXT checkpoint arrays must be detached"))
    end
    return nothing
end

_CH._validate_checkpoint_state(saved, st::_ResidentCUDAAdaptiveMaxwell) =
    _cam_host_validate(saved, st)

function _cam_compare_fields!(st, a, b, label)
    for (x, y) in zip(_cam_arrays(a), _cam_arrays(b))
        _ch_launch!(st, label, _cye_replay_fields!, length(x), (x,), (y,))
    end
    return nothing
end

function _cam_replay_macro!(st, active, clock, base, latest, energy)
    if clock.step == base.step
        latest === nothing ||
            throw(ArgumentError("$_CAM_CONTEXT inactive segment cannot have a latest macro"))
        _cam_compare_fields!(
            st,
            active.fields,
            active.previous,
            "adaptive Maxwell segment boundary",
        )
    else
        latest isa _CAMWork ||
            throw(ArgumentError("$_CAM_CONTEXT checkpoint lacks its latest macro work"))
        replay = _cam_propose!(st, active, active.previous, active.candidate)
        isequal(latest, replay) && isequal(energy, replay.closing_energy) ||
            throw(ArgumentError("$_CAM_CONTEXT latest macro work did not replay"))
        _cam_compare_fields!(st, active.fields, active.candidate, "adaptive Maxwell replayed macro")
    end
    return nothing
end

function _cam_snapshot(st)
    _cam_check_clock(st)
    active = st.active
    energy = _cam_field_energy(st, active, active.fields).energy
    isequal(energy, st.energy) ||
        throw(ArgumentError("$_CAM_CONTEXT checkpoint energy differs from the accepted ledger"))
    _cam_replay_macro!(st, active, st.clock, st.base_clock, st.latest, st.energy)
    return (;
        integrator = :resident_cuda_adaptive_multirate_maxwell,
        schema = 1,
        configuration = deepcopy(_cam_configuration(st)),
        clock = st.clock,
        fields = _cam_download(active.fields),
        previous = _cam_download(active.previous),
        energy = st.energy,
        initial_energy = st.initial_energy,
        evolution_work = st.evolution_work,
        mesh_work = st.mesh_work,
        latest = st.latest,
        remesh = deepcopy(st.remesh),
        runtime = _cam_runtime(st),
    )
end

function _cam_calendar(st, saved)
    origin = st.origin
    initial = _cam_origin_mesh(origin)
    field = _CH._amr_maxwell_mesh_field(origin, initial, initial)
    mesh = initial
    _, _, fast, substeps = _CH._amr_maxwell_schedule(field, st.dt, st.max_substeps)
    base = _cam_zero_clock()
    history = saved.remesh
    mesh_work = zero(_CAMQ)
    inherited_energy = saved.initial_energy
    transferred_fields = nothing
    segment_energy = inherited_energy
    if history !== nothing
        for (i, entry) in enumerate(history.entries)
            entry.clock.step >= base.step && isequal(
                entry.clock,
                _CH._amr_maxwell_segment_clock(base, fast, substeps, entry.clock.step - base.step),
            ) || throw(ArgumentError("$_CAM_CONTEXT remesh calendar cannot reproduce its clock"))
            Q = _CH._exact_rational
            if entry.clock.step == base.step
                Q(entry.represented_before) == inherited_energy ||
                    throw(ArgumentError("$_CAM_CONTEXT adjacent remesh energies do not agree"))
            end
            target = _CH.CartesianAMRHierarchy(
                origin.nbase,
                origin.lengths,
                entry.refinements;
                periodic = origin.periodic_axes,
            )
            _cam_check_regrid_domain(origin, target)
            isequal(target.refinements, entry.refinements) &&
                !isequal(target.addresses, mesh.addresses) || throw(
                ArgumentError("$_CAM_CONTEXT checkpoint has a noncanonical or unchanged remesh"),
            )
            if i == length(history.entries)
                opening = (electric = history.opening_electric, magnetic = history.opening_magnetic)
                previous_plan = _cam_make_plan(field, st.dt, st.max_substeps)
                previous = _cam_hierarchy(previous_plan)
                _cam_host_pair!(AbstractArray[], opening, _cam_sizes(previous_plan))
                _cam_upload_fields!(st, previous.fields, opening.electric, opening.magnetic)
                before = _cam_field_energy(st, previous, previous.fields).energy
                isequal(before, entry.represented_before) || throw(
                    ArgumentError("$_CAM_CONTEXT remesh opening device energy did not replay"),
                )
                transition = _cam_mesh_transition(st, field, mesh, target, opening)
                isequal(transition.work, entry.transfer) ||
                    throw(ArgumentError("$_CAM_CONTEXT canonical remesh work did not replay"))
                next_field = transition.field
                transferred_fields =
                    (electric = copy(next_field.electric), magnetic = copy(next_field.magnetic))
            else
                next_field = _CH._amr_maxwell_mesh_field(origin, initial, target)
            end
            _, _, fast, substeps = _CH._amr_maxwell_schedule(next_field, st.dt, st.max_substeps)
            isequal(entry.fast_dt, fast) && entry.substeps == substeps ||
                throw(ArgumentError("$_CAM_CONTEXT restored remesh cadence differs"))
            inherited_energy = Q(entry.represented_after)
            mesh_work += inherited_energy - Q(entry.represented_before)
            mesh, field, base = target, next_field, entry.clock
        end
        segment_energy = inherited_energy
    end
    mesh_work == saved.mesh_work ||
        throw(ArgumentError("$_CAM_CONTEXT cumulative remesh work differs"))
    saved.clock.step >= base.step && isequal(
        saved.clock,
        _CH._amr_maxwell_segment_clock(base, fast, substeps, saved.clock.step - base.step),
    ) || throw(ArgumentError("$_CAM_CONTEXT restored active clock differs"))
    return (; field, base, transferred_fields, segment_energy)
end

function _cam_restore!(st, saved)
    _cam_host_validate(saved, st)
    calendar = _cam_calendar(st, saved)
    plan = _cam_make_plan(calendar.field, st.dt, st.max_substeps)
    active = _cam_hierarchy(plan)
    _cam_check_storage(st, active)
    for (destination, fields) in ((active.fields, saved.fields), (active.previous, saved.previous))
        _cam_host_pair!(AbstractArray[], fields, _cam_sizes(plan))
        _cam_upload_fields!(st, destination, fields.electric, fields.magnetic)
    end
    if calendar.transferred_fields !== nothing
        f = calendar.transferred_fields
        _cam_upload_fields!(st, active.candidate, f.electric, f.magnetic)
        energy = _cam_field_energy(st, active, active.candidate).energy
        _CH._exact_rational(energy) == calendar.segment_energy ||
            throw(ArgumentError("$_CAM_CONTEXT remesh target device energy did not replay"))
        if saved.clock.step == calendar.base.step
            _cam_compare_fields!(
                st,
                active.fields,
                active.candidate,
                "adaptive Maxwell replayed remesh",
            )
        elseif saved.clock.step == calendar.base.step + 1
            _cam_compare_fields!(
                st,
                active.previous,
                active.candidate,
                "adaptive Maxwell first macro after remesh",
            )
        end
    end
    if saved.clock.step == calendar.base.step
        _CH._exact_rational(saved.energy) == calendar.segment_energy ||
            throw(ArgumentError("$_CAM_CONTEXT segment opening energy differs"))
    elseif saved.clock.step == calendar.base.step + 1
        saved.latest isa _CAMWork &&
            _CH._exact_rational(saved.latest.opening_energy) == calendar.segment_energy ||
            throw(ArgumentError("$_CAM_CONTEXT first macro opening energy differs"))
    end
    energy = _cam_field_energy(st, active, active.fields).energy
    isequal(saved.energy, energy) ||
        throw(ArgumentError("$_CAM_CONTEXT checkpoint endpoint energy did not replay"))
    _cam_replay_macro!(st, active, saved.clock, calendar.base, saved.latest, saved.energy)
    CUDA.synchronize(st.stream)
    st.active, st.base_clock, st.clock = active, calendar.base, saved.clock
    st.initial_energy, st.evolution_work, st.mesh_work =
        saved.initial_energy, saved.evolution_work, saved.mesh_work
    st.energy, st.latest, st.remesh = saved.energy, saved.latest, saved.remesh
    return st
end

_CH.cuda_adaptive_maxwell_snapshot(st::_ResidentCUDAAdaptiveMaxwell) =
    _cam_operation(() -> _cam_snapshot(st), st)

function _CH.save_checkpoint(path::AbstractString, st::_ResidentCUDAAdaptiveMaxwell)
    return _cam_operation(st) do
        _CH._save_checkpoint(path, st, _cam_snapshot(st))
    end
end

function _CH.load_checkpoint!(st::_ResidentCUDAAdaptiveMaxwell, path::AbstractString)
    return _cam_operation(st) do
        _cam_restore!(st, Serialization.deserialize(path))
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDAAdaptiveMaxwell;
    boundary_desc::AbstractString = "adaptive Yee periodic/PEC",
    kwargs...,
)
    return _cam_operation(st) do
        _CH._archive_run(path, st, _cam_snapshot(st); boundary_desc, kwargs...)
    end
end

function _CH.load_archive!(st::_ResidentCUDAAdaptiveMaxwell, path::AbstractString)
    return _cam_operation(st) do
        _cam_restore!(st, _CH.load_run(path).state)
    end
end
