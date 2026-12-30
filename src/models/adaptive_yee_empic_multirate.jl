_aep_multirate_configuration(sourced, boundary, ::Nothing, cap) = nothing

function _aep_multirate_configuration(sourced, boundary, dt::Real, cap)
    boundary in (:reject, :specular, :restitution, :thermal, :mixed) &&
        sourced._material === nothing || throw(
        ArgumentError(
            "adaptive EMPIC multirate needs :reject or closed reflecting boundaries and zero conductivity",
        ),
    )
    limit = _require_positive_intlike("adaptive EMPIC max_multirate_substeps", cap)
    levels, duration, fast, count = _amr_maxwell_schedule(sourced._field, dt, limit)
    return _AdaptiveYeeMultirate(levels, duration, fast, count, limit)
end

_aep_multirate_initial_energy(::Nothing, field, e, b) = nothing

function _aep_multirate_initial_energy(mode::_AdaptiveYeeMultirate{T}, field, e, b) where {T}
    represented = _amv_fields(field, _amv_materialize(T, e), _amv_materialize(T, b))
    return _amr_maxwell_energy(field, represented...)
end

_aep_multirate_reset!(::Nothing, initial) = nothing

function _aep_multirate_reset!(mode::_AdaptiveYeeMultirate, initial)
    z = zero(_CompositeQ)
    mode.initial_energy, mode.splitting_work, mode.rounding_work, mode.current_work =
        initial, z, z, z
    mode.latest = nothing
    mode.remesh = nothing
    return nothing
end

_aep_multirate_ledger(mode) =
    (splitting = mode.splitting_work, rounding = mode.rounding_work, current = mode.current_work)

_aep_multirate_layout(mode) = Tuple((band.level, band.subdivisions) for band in mode.levels)

function _aep_multirate_macros(mode, step, last_dt, latest)
    count, remainder = divrem(step, mode.substeps)
    completed =
        iszero(count) ? latest === nothing : latest !== nothing && isequal(last_dt, mode.fast_dt)
    iszero(remainder) && completed ||
        throw(ArgumentError("adaptive EMPIC clock is outside a completed multirate macro boundary"))
    return count
end

function _aep_multirate_boundary(model)
    sourced, mode = model._sourced, model._multirate
    field = sourced._field
    _ams_storage(sourced)
    _amv_phase(field, field.time, field.step, field.last_dt, field.last_roundoff_work)
    _aep_clock(model)
    count = _aep_multirate_macros(mode, field.step, field.last_dt, mode.latest)
    charge = _ams_charge(field.topology, sourced._charge)
    isequal(_aep_charge(model, model._particles), charge) ||
        throw(ArgumentError("adaptive EMPIC multirate particles and nodal charge differ"))
    e, b = _amv_fields(field, field.electric, field.magnetic)
    energy = _amr_maxwell_energy(field, e, b)
    energy ==
    mode.initial_energy + mode.splitting_work + mode.rounding_work - mode.current_work +
    model._mesh_work ||
        throw(ArgumentError("adaptive EMPIC multirate opening field energy changed; call init!"))
    clock = if mode.remesh === nothing
        (time = field.time, step = count, finest_step = field.step)
    else
        _amr_maxwell_segment_clock(_aep_multirate_base(mode), mode.fast_dt, mode.substeps, count)
    end
    return (; count, clock, charge, e, b, energy)
end

function _aep_multirate_interval!(
    field,
    mode,
    displacement,
    flux,
    scratch,
    e,
    impulse,
    k,
    h,
    durations,
)
    half = all(iszero, impulse) ? nothing : map(q -> q / 2, impulse)
    work = zero(_CompositeQ)
    if half !== nothing
        _, work = _amr_maxwell_current_kick!(field, displacement, e, half)
    end
    # Each field band contributes two half kicks per interval at its own rate.
    # At a shared endpoint the band contributions commute on the same B.
    for i in eachindex(mode.levels)
        band = mode.levels[i]
        stride = mode.substeps ÷ band.subdivisions
        iszero(rem(k - 1, stride)) &&
            _amr_maxwell_kick!(field, displacement, flux, band, scratch, durations[i])
    end
    _amr_maxwell_drift!(field, displacement, flux, h)
    for i in reverse(eachindex(mode.levels))
        band = mode.levels[i]
        stride = mode.substeps ÷ band.subdivisions
        iszero(rem(k, stride)) &&
            _amr_maxwell_kick!(field, displacement, flux, band, scratch, durations[i])
    end
    hodge = field._hodge
    electric = _ayh_inverse(hodge, displacement)
    if half !== nothing
        electric, closing_work = _amr_maxwell_current_kick!(field, displacement, electric, half)
        work += closing_work
    end
    _amv_pec(hodge, electric, flux)
    return electric, work
end

function _aep_record_wall_interval!(
    intervals::Vector{_AdaptiveYeeMultirateDiffuseInterval{T}},
    k,
    model,
    events,
    particles,
) where {T}
    events isa Union{Vector{_AdaptiveYeeThermalEvent{T}},Vector{_AdaptiveYeeMixedWallEvent}} ||
        throw(ArgumentError("diffuse wall interval requires thermal or mixed events"))
    work = _aep_multirate_diffuse_wall_work(model, events, particles)
    intervals[k] = _AdaptiveYeeMultirateDiffuseInterval{T}(copy(events), work)
    return nothing
end

function _aep_record_wall_interval!(
    intervals::Vector{_AdaptiveYeeMultirateWallInterval{T}},
    k,
    model,
    events,
    particles,
) where {T}
    events isa Union{Vector{_AdaptiveYeeWallEvent{T}},Vector{_AdaptiveYeeRestitutionEvent}} ||
        throw(ArgumentError("reflecting wall interval requires specular or restitution events"))
    work = _aep_reflecting_wall_work(model, events, particles)
    intervals[k] = _AdaptiveYeeMultirateWallInterval{T}(copy(events), work)
    return nothing
end

_aep_multirate_diffuse_wall(model) = _aep_thermal(model) || _aep_mixed(model)

function _aep_multirate_diffuse_wall_work(model, events, particles)
    z = zero(_CompositeQ)
    # Thermal events already store represented velocities. Mixed events
    # retain exact velocities until the final contact of the drift.
    ledger, roundoff = if events isa Vector{_AdaptiveYeeMixedWallEvent}
        mixed = _aep_mixed_wall_ledger(model, (events,), particles)
        mixed, mixed.wall_velocity_roundoff_work
    else
        events isa Vector{<:_AdaptiveYeeThermalEvent} ||
            throw(ArgumentError("diffuse wall work requires thermal or mixed events"))
        _aep_thermal_ledger(model, events, particles), z
    end
    zero_faces = ntuple(_ -> (z, z), 3)
    heat = ledger.wall_heat_by_face
    mechanical = get(ledger, :wall_mechanical_energy_by_face, zero_faces)
    work = ntuple(d -> ntuple(f -> -heat[d][f] - mechanical[d][f], 2), 3)
    return (
        wall_contact_count = ledger.wall_contact_count,
        wall_vector_impulse = ledger.wall_vector_impulse,
        wall_heat_by_face = heat,
        wall_mechanical_energy_by_face = mechanical,
        wall_work = sum(sum, work),
        wall_work_by_face = work,
        wall_velocity_roundoff_work = roundoff,
    )
end

function _aep_multirate_wall_totals(intervals)
    intervals === nothing ||
        eltype(intervals) <: _AdaptiveYeeMultirateWallInterval ||
        throw(ArgumentError("adaptive EMPIC requires normal wall intervals"))
    z = zero(_CompositeQ)
    impulse = fill(z, 2, 3)
    work = fill(z, 2, 3)
    contacts = 0
    roundoff = z
    if intervals !== nothing
        for interval in intervals
            receipt = interval.work
            contacts = Base.checked_add(contacts, receipt.wall_contact_count)
            roundoff += receipt.wall_velocity_roundoff_work
            for d = 1:3, f = 1:2
                impulse[f, d] += receipt.wall_impulse[d][f]
                work[f, d] += receipt.wall_work_by_face[d][f]
            end
        end
    end
    return (
        wall_contact_count = contacts,
        wall_impulse = ntuple(d -> (impulse[1, d], impulse[2, d]), 3),
        wall_work = sum(work),
        wall_work_by_face = ntuple(d -> (work[1, d], work[2, d]), 3),
        wall_velocity_roundoff_work = roundoff,
    )
end

function _aep_multirate_diffuse_wall_totals(intervals)
    intervals === nothing ||
        eltype(intervals) <: _AdaptiveYeeMultirateDiffuseInterval ||
        throw(ArgumentError("adaptive EMPIC requires diffuse wall intervals"))
    z = zero(_CompositeQ)
    impulse = fill(z, 3, 2, 3)
    heat = fill(z, 2, 3)
    mechanical = fill(z, 2, 3)
    contacts = 0
    roundoff = z
    if intervals !== nothing
        for interval in intervals
            receipt = interval.work
            contacts = Base.checked_add(contacts, receipt.wall_contact_count)
            roundoff += receipt.wall_velocity_roundoff_work
            for d = 1:3, f = 1:2
                heat[f, d] += receipt.wall_heat_by_face[d][f]
                mechanical[f, d] += receipt.wall_mechanical_energy_by_face[d][f]
                for c = 1:3
                    impulse[c, f, d] += receipt.wall_vector_impulse[d][f][c]
                end
            end
        end
    end
    wall_heat, wall_mechanical_energy = sum(heat), sum(mechanical)
    return (
        wall_contact_count = contacts,
        wall_impulse = ntuple(d -> (impulse[d, 1, d], impulse[d, 2, d]), 3),
        wall_vector_impulse = ntuple(d -> ntuple(f -> ntuple(c -> impulse[c, f, d], 3), 2), 3),
        wall_work = -wall_heat - wall_mechanical_energy,
        wall_work_by_face = ntuple(d -> ntuple(f -> -heat[f, d] - mechanical[f, d], 2), 3),
        wall_heat = wall_heat,
        wall_heat_by_face = ntuple(d -> (heat[1, d], heat[2, d]), 3),
        wall_mechanical_energy = wall_mechanical_energy,
        wall_mechanical_energy_by_face = ntuple(d -> (mechanical[1, d], mechanical[2, d]), 3),
        wall_velocity_roundoff_work = roundoff,
    )
end

function _aep_multirate_candidate(
    model::AdaptiveYeeEMPIC{T},
    owned,
    first,
    alternate,
    events,
    e,
    b,
    charge,
    opening_step,
    energy,
) where {T}
    sourced, mode = model._sourced, model._multirate
    mode === nothing && throw(ArgumentError("adaptive EMPIC step requires a multirate clock"))
    field = sourced._field
    h = _exact_rational(mode.fast_dt)
    durations = _CompositeQ[h * (mode.substeps ÷ band.subdivisions) / 2 for band in mode.levels]
    factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in owned]
    z = zero(_CompositeQ)
    current_work = kinetic_change = z
    displacement, flux = _ayh_apply(field._hodge.electric, e), copy(b)
    divergence = adaptive_yee_divergence(field.topology, b)
    scratch = (fill(z, length(b)), fill(z, 3), fill(z, 3))
    intervals = Vector{_AdaptiveYeeMultirateInterval}(undef, mode.substeps)
    wall_intervals = if _aep_multirate_diffuse_wall(model)
        Vector{_AdaptiveYeeMultirateDiffuseInterval{T}}(undef, mode.substeps)
    elseif _aep_wall_trace(model)
        Vector{_AdaptiveYeeMultirateWallInterval{T}}(undef, mode.substeps)
    else
        nothing
    end
    particles, destination = owned, first
    electric = magnetic = nothing
    final_energy = stored_energy = z
    for k = 1:mode.substeps
        current, _, _ = _aep_begin_particles!(
            model,
            particles,
            destination,
            events,
            e,
            flux,
            mode.fast_dt,
            h,
            factors,
            opening_step + k,
            nothing,
            (),
            nothing,
        )
        after, impulse = _ams_transition(sourced, charge, current)
        next_e, work = _aep_multirate_interval!(
            field,
            mode,
            displacement,
            flux,
            scratch,
            e,
            impulse,
            k,
            h,
            durations,
        )
        _ams_verify_gauss(field, e, next_e, charge, after)
        adaptive_yee_divergence(field.topology, flux) == divergence ||
            throw(ArgumentError("adaptive EMPIC multirate Faraday update changed magnetic Gauss"))
        gather_e, gather_b = if k == mode.substeps
            electric, magnetic = _amv_materialize(T, next_e), _amv_materialize(T, flux)
            stored_e, stored_b = _amv_fields(field, electric, magnetic)
            final_energy = _amr_maxwell_energy(field, next_e, flux)
            stored_energy = _amr_maxwell_energy(field, stored_e, stored_b)
            (stored_e, stored_b)
        else
            (next_e, flux)
        end
        delta = _aep_finish_particles!(
            model,
            particles,
            destination,
            gather_e,
            gather_b,
            h / 2,
            factors,
            nothing,
        )
        intervals[k] = (; current_work = work, kinetic_change = delta)
        if wall_intervals !== nothing
            _aep_validate_wall_events(model, events, destination, opening_step + k, mode.fast_dt)
            _aep_record_wall_interval!(wall_intervals, k, model, events, destination)
        end
        current_work += work
        kinetic_change += delta
        e, charge, particles = next_e, after, destination
        destination = destination === first ? alternate : first
    end
    _kinetic_energy_rational(particles) - _kinetic_energy_rational(owned) == kinetic_change ||
        throw(ArgumentError("adaptive EMPIC multirate kinetic change does not telescope"))
    if wall_intervals !== nothing
        count = sum(interval -> Int128(interval.work.wall_contact_count), wall_intervals)
        count <= typemax(Int) ||
            throw(ArgumentError("adaptive EMPIC multirate macro wall contact count exceeds Int"))
    end
    field_work = _AdaptiveMaxwellMultirateWork((
        energy,
        final_energy,
        stored_energy,
        final_energy - energy + current_work,
        stored_energy - final_energy,
    ))
    return (;
        electric,
        magnetic,
        charge,
        particles,
        spare = destination,
        intervals,
        wall_intervals,
        work = field_work,
        current_work,
        kinetic_change,
    )
end

function _aep_multirate_step!(model::AdaptiveYeeEMPIC{T}, dt, count, emissions) where {T}
    mode, field = model._multirate, model._sourced._field
    count == 1 && emissions === nothing || throw(
        ArgumentError("adaptive EMPIC multirate owns its inner intervals and rejects emissions"),
    )
    duration = _amv_duration(field, dt)
    opening = _aep_multirate_boundary(model)
    iszero(duration) && return model
    isequal(duration, mode.dt) ||
        throw(ArgumentError("adaptive EMPIC multirate requires its fixed macro duration"))
    # Check the cumulative clock before issuing any fine-step RNG addresses.
    mode.remesh === nothing ||
        _amr_maxwell_segment_clock(opening.clock, mode.fast_dt, mode.substeps, 1)
    step = Base.checked_add(field.step, mode.substeps)
    time = _fixed_step_replayed_time(mode.fast_dt, mode.substeps, field.time)
    owned, first = model._particles, model._candidate
    alternate = model._subcycle_stage
    alternate === nothing && (alternate = _aep_copy(owned, T))
    result = _aep_multirate_candidate(
        model,
        owned,
        first,
        alternate,
        model._candidate_wall_events,
        opening.e,
        opening.b,
        opening.charge,
        opening.clock.finest_step,
        opening.energy,
    )
    work = result.work
    ledger = _aep_multirate_ledger(mode)
    totals = (
        ledger.splitting + work.splitting,
        ledger.rounding + work.rounding,
        ledger.current + result.current_work,
    )
    latest = _AdaptiveYeeMultirateOpening(
        copy(field.electric),
        copy(field.magnetic),
        owned,
        result.intervals,
        work,
        ledger,
        result.wall_intervals,
    )
    previous = mode.latest === nothing ? nothing : mode.latest.particles
    _amv_publish!(field, result.electric, result.magnetic, time, step, mode.fast_dt, work.rounding)
    _ams_publish_charge!(model._sourced, result.charge, result.current_work)
    model._particles, model._candidate, model._subcycle_stage =
        result.particles, result.spare, previous
    if result.wall_intervals !== nothing
        model._wall_events, model._candidate_wall_events =
            model._candidate_wall_events, model._wall_events
    end
    model.last_kinetic_change = result.kinetic_change
    mode.splitting_work, mode.rounding_work, mode.current_work = totals
    mode.latest = latest
    return model
end

function _aep_multirate_diagnostics(model)
    phase = _aep_multirate_boundary(model)
    mode, field = model._multirate, model._sourced._field
    latest = mode.latest
    hodge = field._hodge
    displacement = _ayh_apply(hodge.electric, phase.e)
    gauss = _amv_gauss_diagnostics(field, displacement, phase.b)
    electric_energy = _ayh_dot(phase.e, displacement) / 2
    magnetic_energy = _amr_maxwell_magnetic_energy(field, phase.b)
    last_current = model._sourced.last_current_work
    defect = model.last_kinetic_change - last_current
    last_split = latest === nothing ? zero(_CompositeQ) : latest.work.splitting
    diagnostic = (
        time = phase.clock.time,
        step = phase.clock.step,
        last_dt = iszero(phase.clock.step) ? zero(mode.dt) : mode.dt,
        finest_step = phase.clock.finest_step,
        finest_dt = mode.fast_dt,
        level_intervals = _aep_multirate_layout(mode),
        electric = copy(field.electric),
        magnetic = copy(field.magnetic),
        charge = copy(phase.charge),
        electric_gauss_defect = map(-, gauss.electric_gauss, phase.charge[gauss.electric_nodes]),
        electric_energy = electric_energy,
        magnetic_energy = magnetic_energy,
        field_energy = phase.energy,
        kinetic_energy = _kinetic_energy_rational(model._particles),
        initial_field_energy = mode.initial_energy,
        last_current_work = last_current,
        last_kinetic_change = model.last_kinetic_change,
        particle_work_defect = defect,
        last_splitting_work = last_split,
        last_roundoff_work = field.last_roundoff_work,
        last_total_energy_defect = defect + last_split + field.last_roundoff_work,
        total_splitting_work = mode.splitting_work,
        total_roundoff_work = mode.rounding_work,
        total_current_work = mode.current_work,
        last_intervals = latest === nothing ? nothing : copy(latest.intervals),
    )
    diagnostic = merge(diagnostic, gauss)
    if mode.remesh !== nothing
        diagnostic = merge(
            diagnostic,
            (
                regrid_count = length(mode.remesh.entries),
                mesh_work = model._mesh_work,
                last_regrid = deepcopy(last(mode.remesh.entries)),
                steps_since_regrid = phase.count,
            ),
        )
    end
    if _aep_wall_trace(model)
        intervals = latest === nothing ? nothing : latest.wall_intervals
        wall =
            _aep_multirate_diffuse_wall(model) ? _aep_multirate_diffuse_wall_totals(intervals) :
            _aep_multirate_wall_totals(intervals)
        corrected = defect - wall.wall_work - wall.wall_velocity_roundoff_work
        diagnostic = merge(
            diagnostic,
            wall,
            (
                last_wall_intervals = deepcopy(intervals),
                particle_work_defect_after_wall = corrected,
                last_total_energy_defect_after_wall = corrected +
                                                      last_split +
                                                      field.last_roundoff_work,
            ),
        )
    end
    constitutive = _amv_constitutive(field)
    constitutive === nothing && return diagnostic
    return merge(diagnostic, (constitutive = deepcopy(constitutive),))
end

function _aep_multirate_base(mode)
    remesh = mode.remesh
    remesh === nothing && return (time = zero(mode.dt), step = 0, finest_step = 0)
    return last(remesh.entries).clock
end

function _aep_multirate_transfer(model, mesh, fields, clock)
    mode = model._multirate
    staged = _aep_transfer_state(
        model.coupling,
        model._sourced,
        fields,
        model._particles,
        nothing,
        model.background_density,
        _aep_resident_wall_trace(model),
        mesh;
        retime = clock,
    )
    next =
        _aep_multirate_configuration(staged.sourced, model.particle_boundary, mode.dt, mode.limit)
    next === nothing && throw(ArgumentError("multirate regrid lost its macro interval"))
    _amr_maxwell_segment_clock(clock, next.fast_dt, next.substeps, 1)
    next.initial_energy = mode.initial_energy
    next.splitting_work, next.rounding_work, next.current_work =
        mode.splitting_work, mode.rounding_work, mode.current_work
    report = staged.report
    work = (
        before = report.field_before,
        transferred = report.field_transferred,
        corrected = report.field_corrected,
        stored = report.field_after,
    )
    entry = _AdaptiveMaxwellRetiming(mesh.refinements, clock, next.fast_dt, next.substeps, work)
    return (; staged, next, entry)
end

function _aep_multirate_publish_transfer!(
    model::AdaptiveYeeEMPIC{T},
    candidate,
    count,
    work,
) where {T}
    staged, next = candidate.staged, candidate.next
    next isa _AdaptiveYeeMultirate{T} ||
        throw(ArgumentError("multirate EMPIC transfer changed clock precision"))
    model.coupling, model._sourced, model._background =
        staged.coupling, staged.sourced, staged.background
    model._multirate = next
    model._regrid_count, model._mesh_work, model._last_regrid = count, work, staged.report
    # The local field clock restarts on this hierarchy. The last physical
    # interval belongs to the old mesh and is retained in the replay opening.
    model.last_kinetic_change = zero(_CompositeQ)
    empty!(model._wall_events)
    empty!(model._candidate_wall_events)
    model._subcycle_stage = nothing
    return model
end

function _aep_multirate_regrid!(model, mesh, fields)
    mode, field = model._multirate, model._sourced._field
    _camr_validate(mesh)
    count = _aep_multirate_macros(mode, field.step, field.last_dt, mode.latest)
    clock =
        _amr_maxwell_segment_clock(_aep_multirate_base(mode), mode.fast_dt, mode.substeps, count)
    candidate = _aep_multirate_transfer(model, mesh, fields, clock)
    entry = candidate.entry
    previous = mode.remesh
    origin =
        previous === nothing ? _amr_maxwell_origin(field, model.coupling.mesh) : previous.origin
    entries = previous === nothing ? [entry] : [previous.entries; entry]
    if previous === nothing || count > 0
        start, opening = length(entries), _aep_multirate_local_snapshot(model)
    else
        start, opening = previous.first_transfer, previous.opening
    end
    candidate.next.remesh = _AdaptiveYeeMultirateRemesh(origin, entries, start, opening)
    work = model._mesh_work + entry.work.stored - entry.work.before
    return _aep_multirate_publish_transfer!(model, candidate, length(entries), work)
end
