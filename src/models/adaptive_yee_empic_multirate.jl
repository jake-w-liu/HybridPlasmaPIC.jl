_aep_multirate_configuration(sourced, boundary, ::Nothing, cap) = nothing

function _aep_multirate_configuration(sourced, boundary, dt::Real, cap)
    boundary === :reject && sourced._material === nothing ||
        throw(ArgumentError("adaptive EMPIC multirate needs :reject particles and zero conductivity"))
    limit = _require_positive_intlike("adaptive EMPIC max_multirate_substeps", cap)
    levels, duration, fast, count = _amr_maxwell_schedule(sourced._field, dt, limit)
    z = zero(_CompositeQ)
    return _AdaptiveYeeMultirate(levels, duration, fast, count, z, z, z, z, nothing)
end

_aep_multirate_initial_energy(::Nothing, field, e, b) = nothing

function _aep_multirate_initial_energy(mode::_AdaptiveYeeMultirate{T}, field, e, b) where {T}
    represented = _amv_fields(field, _amv_materialize(T, e), _amv_materialize(T, b))
    return _amr_maxwell_energy(field, represented...)
end

_aep_multirate_reset!(::Nothing, initial) = nothing

function _aep_multirate_reset!(mode::_AdaptiveYeeMultirate, initial)
    z = zero(_CompositeQ)
    mode.initial_energy, mode.splitting_work, mode.rounding_work, mode.current_work = initial, z, z, z
    mode.latest = nothing
    return nothing
end

_aep_multirate_ledger(mode) =
    (splitting = mode.splitting_work, rounding = mode.rounding_work, current = mode.current_work)

_aep_multirate_layout(mode) = Tuple((band.level, band.subdivisions) for band in mode.levels)

function _aep_multirate_macros(mode, step, last_dt, latest)
    count, remainder = divrem(step, mode.substeps)
    completed = iszero(count) ? latest === nothing :
                latest !== nothing && isequal(last_dt, mode.fast_dt)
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
    energy == mode.initial_energy + mode.splitting_work + mode.rounding_work - mode.current_work ||
        throw(ArgumentError("adaptive EMPIC multirate opening field energy changed; call init!"))
    return (; count, charge, e, b, energy)
end

function _aep_multirate_interval!(
    field, mode, displacement, flux, scratch, e, impulse, k, h, durations,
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
    electric = _ayh_inverse(hodge.electric, hodge.free_edges, displacement)
    if half !== nothing
        electric, closing_work = _amr_maxwell_current_kick!(field, displacement, electric, half)
        work += closing_work
    end
    _amv_pec(hodge, electric, flux)
    return electric, work
end

function _aep_multirate_candidate(
    model::AdaptiveYeeEMPIC{T}, owned, first, alternate, events, e, b, charge, opening_step, energy,
) where {T}
    sourced, mode = model._sourced, model._multirate
    field = sourced._field
    h = _exact_rational(mode.fast_dt)
    durations = [h * (mode.substeps ÷ band.subdivisions) / 2 for band in mode.levels]
    factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in owned]
    z = zero(_CompositeQ)
    current_work = kinetic_change = z
    displacement, flux = _ayh_apply(field._hodge.electric, e), copy(b)
    divergence = adaptive_yee_divergence(field.topology, b)
    scratch = (fill(z, length(b)), fill(z, 3), fill(z, 3))
    intervals = Vector{_AdaptiveYeeMultirateInterval}(undef, mode.substeps)
    particles, destination = owned, first
    electric = magnetic = nothing
    final_energy = stored_energy = z
    for k = 1:mode.substeps
        current, _, _ = _aep_begin_particles!(
            model, particles, destination, events, e, flux, mode.fast_dt, h, factors,
            opening_step + k, nothing, (), nothing,
        )
        after, impulse = _ams_transition(sourced, charge, current)
        next_e, work = _aep_multirate_interval!(
            field, mode, displacement, flux, scratch, e, impulse, k, h, durations,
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
            model, particles, destination, gather_e, gather_b, h / 2, factors, nothing,
        )
        intervals[k] = (; current_work = work, kinetic_change = delta)
        current_work += work
        kinetic_change += delta
        e, charge, particles = next_e, after, destination
        destination = destination === first ? alternate : first
    end
    _kinetic_energy_rational(particles) - _kinetic_energy_rational(owned) == kinetic_change ||
        throw(ArgumentError("adaptive EMPIC multirate kinetic change does not telescope"))
    field_work = _AdaptiveMaxwellMultirateWork((
        energy, final_energy, stored_energy, final_energy - energy + current_work,
        stored_energy - final_energy,
    ))
    return (;
        electric,
        magnetic,
        charge,
        particles,
        spare = destination,
        intervals,
        work = field_work,
        current_work,
        kinetic_change,
    )
end

function _aep_multirate_step!(model::AdaptiveYeeEMPIC{T}, dt, count, emissions) where {T}
    mode, field = model._multirate, model._sourced._field
    count == 1 && emissions === nothing ||
        throw(ArgumentError("adaptive EMPIC multirate owns its inner intervals and rejects emissions"))
    duration = _amv_duration(field, dt)
    opening = _aep_multirate_boundary(model)
    iszero(duration) && return model
    isequal(duration, mode.dt) ||
        throw(ArgumentError("adaptive EMPIC multirate requires its fixed macro duration"))
    step = Base.checked_add(field.step, mode.substeps)
    time = _fixed_step_replayed_time(mode.fast_dt, mode.substeps, field.time)
    owned, first = model._particles, model._candidate
    alternate = model._subcycle_stage
    alternate === nothing && (alternate = _aep_copy(owned, T))
    result = _aep_multirate_candidate(
        model, owned, first, alternate, model._candidate_wall_events,
        opening.e, opening.b, opening.charge, field.step, opening.energy,
    )
    work = result.work
    ledger = _aep_multirate_ledger(mode)
    totals = (
        ledger.splitting + work.splitting, ledger.rounding + work.rounding,
        ledger.current + result.current_work,
    )
    latest = _AdaptiveYeeMultirateOpening(
        copy(field.electric), copy(field.magnetic), owned, result.intervals, work, ledger,
    )
    previous = mode.latest === nothing ? nothing : mode.latest.particles
    _amv_publish!(
        field, result.electric, result.magnetic, time, step, mode.fast_dt, work.rounding,
    )
    _ams_publish_charge!(model._sourced, result.charge, result.current_work)
    model._particles, model._candidate, model._subcycle_stage =
        result.particles, result.spare, previous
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
        time = field.time,
        step = phase.count,
        last_dt = iszero(phase.count) ? zero(mode.dt) : mode.dt,
        finest_step = field.step,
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
    constitutive = _amv_constitutive(field)
    return constitutive === nothing ? diagnostic : merge(diagnostic, (; constitutive))
end
