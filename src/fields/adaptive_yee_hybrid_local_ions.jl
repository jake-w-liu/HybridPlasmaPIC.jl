const _AYHYLocalIonSteps{T} = @NamedTuple{counts::Vector{Int}, durations::Vector{T}}
const _AYHYLocalIonWork = @NamedTuple{
    kinetic_before::_CompositeQ,
    kinetic_after::_CompositeQ,
    electric_work::_CompositeQ,
    velocity_residual_work::_CompositeQ,
    drift_residual_work::_CompositeQ,
}

struct _AYHYLocalIonSegment{T}
    position::NTuple{3,T}
    velocity::NTuple{3,T}
    winding::NTuple{3,BigInt}
    trajectory::AdaptiveYeeTrajectory
    receipt::_AYHYLocalIonWork
end

_ayhy_local_ion_schedule(coupling, dt, ::Nothing) = nothing

function _ayhy_local_ion_schedule(coupling, dt::T, cap::Integer) where {T}
    limit = _require_positive_intlike("adaptive Yee ion_substeps", cap)
    minimum_level, maximum_level = extrema(first, coupling.mesh.addresses)
    ticks = big(1) << (maximum_level - minimum_level)
    ticks <= limit || throw(ArgumentError("adaptive Yee local ion schedule exceeds ion_substeps"))
    h = _exact_rational(dt)
    fast = _from_exact(T, h / ticks)
    (iszero(h) || fast > zero(T)) && _exact_rational(fast) * ticks == h || throw(
        ArgumentError("adaptive Yee local ions require an exactly represented finest duration"),
    )
    return (; ticks = Int(ticks), maximum_level)
end

function _ayhy_local_ion_intervals(
    ::Type{T},
    schedule,
    h,
    position_tolerance,
    velocity_tolerance,
    limit,
) where {T}
    return map(0:trailing_zeros(schedule.ticks)) do power
        width = 1 << power
        fraction = big(width) // big(schedule.ticks)
        duration = h * fraction
        return (
            stored_dt = _from_exact(T, duration),
            h = duration,
            position_tolerance = position_tolerance * fraction,
            velocity_tolerance = velocity_tolerance * fraction,
            limit = limit,
        )
    end
end

function _ayhy_local_ion_segment(orbit)
    receipt = orbit.receipt
    work = (;
        receipt.kinetic_before,
        receipt.kinetic_after,
        receipt.electric_work,
        receipt.velocity_residual_work,
        receipt.drift_residual_work,
    )
    return _AYHYLocalIonSegment(
        orbit.position,
        orbit.velocity,
        orbit.winding,
        orbit.trajectory,
        work,
    )
end

function _ayhy_advance_local_ion!(
    segments,
    durations,
    coupling::AdaptiveYeeCoupling{T},
    electric,
    magnetic,
    ion,
    controls,
) where {T}
    schedule = controls.local_schedule
    current = ion
    cursor = 0
    while cursor < schedule.ticks
        start = map(_exact_rational, current.position)
        leaf = _camr_locate(coupling.mesh, start)
        starting_level = first(coupling.mesh.addresses[leaf])
        stride = 1 << (schedule.maximum_level - starting_level)
        # A coarser interval begins only on a matching dyadic boundary.
        width = iszero(cursor) ? stride : min(stride, cursor & -cursor)
        while true
            interval = controls.local_intervals[trailing_zeros(width)+1]
            path_level = Ref(starting_level)
            orbit = _ayc_ion_orbit_prepared(
                coupling,
                electric,
                magnetic,
                current,
                start,
                interval,
                path_level,
            )
            allowed = 1 << (schedule.maximum_level - path_level[])
            if width <= allowed
                push!(segments, _ayhy_local_ion_segment(orbit))
                push!(durations, interval.stored_dt)
                current = (; orbit.position, orbit.velocity, ion.charge, ion.mass)
                cursor += width
                break
            end
            # Recompute the orbit from its unchanged opening state if its
            # proposed trajectory spent time on a faster level.
            width = allowed
        end
    end
    return nothing
end

function _ayhy_local_ion_deposit(coupling, ions, segments, steps, background, species, h)
    topology = coupling.topology
    z = zero(_CompositeQ)
    before = fill(z, length(topology.vertices))
    after = copy(before)
    impulse = _AycTotals(length(topology.edges))
    live = species === nothing ? _AycTotals(length(topology.cell_volumes)) : species
    lengths, periodic = map(_exact_rational, topology.L), topology.periodic_axes
    offset, total = 0, z
    for (ion, count) in zip(ions, steps.counts)
        _ayc_next_ion!(live)
        charge = _exact_rational(ion.charge)
        total += charge
        first, last = offset + 1, offset + count
        charged = !iszero(charge)
        if charged
            _ayc_nodal_charge!(before, coupling, map(_exact_rational, ion.position), charge)
            _ayc_nodal_charge!(
                after,
                coupling,
                map(_exact_rational, segments[last].position),
                charge,
            )
        end
        elapsed = z
        for i = first:last
            path = segments[i].trajectory
            duration = _exact_rational(steps.durations[i])
            elapsed += duration
            charged && _ayc_lifted_residence_current!(
                impulse,
                live,
                coupling,
                path.start,
                path.finish,
                charge,
                lengths,
                periodic,
                charge * duration / h,
            )
        end
        elapsed == h || throw(
            ArgumentError("adaptive Yee local ion residence does not cover the macro interval"),
        )
        offset = last
    end
    offset == length(segments) == length(steps.durations) ||
        throw(DimensionMismatch("adaptive Yee local ion paths and durations differ"))
    current = AdaptiveYeeCurrent(topology, before, after, _ayc_totals(impulse))
    return _ayhy_path_density_result(coupling, background, current, _ayc_totals(live), total)
end

function _ayhy_move_local_ions(
    coupling::AdaptiveYeeCoupling{T},
    electric,
    magnetic,
    ions,
    density,
    controls,
    species,
) where {T}
    segments = _AYHYLocalIonSegment{T}[]
    durations = T[]
    counts = Vector{Int}(undef, length(ions))
    for i in eachindex(ions)
        previous = length(segments)
        _ayhy_advance_local_ion!(
            segments,
            durations,
            coupling,
            _ayhy_ion_field(electric, i),
            magnetic,
            ions[i],
            controls,
        )
        counts[i] = length(segments) - previous
    end
    steps = (; counts, durations)
    (; h) = controls
    deposited = _ayhy_local_ion_deposit(coupling, ions, segments, steps, density, species, h)
    return segments, (; deposited..., ion_substeps = steps)
end

function _ayhy_accepted_local_ions(
    topology,
    before::Vector{_AdaptiveYeeHybridIon{T}},
    segments,
    steps,
) where {T}
    after = similar(before)
    lengths = map(_exact_rational, topology.L)
    index = 0
    for i in eachindex(before)
        current = before[i]
        for _ = 1:steps.counts[i]
            index += 1
            segment = segments[index]
            finish = map(segment.position, segment.winding, lengths) do coordinate, winding, period
                _exact_rational(coordinate) + winding * period
            end
            path = segment.trajectory
            path.start == map(_exact_rational, current.position) &&
                path.finish == finish &&
                path.charge == _exact_rational(current.charge) || throw(
                ArgumentError(
                    "adaptive Yee local ion segments do not join their represented endpoints",
                ),
            )
            current = (; segment.position, segment.velocity, current.charge, current.mass)
        end
        after[i] = current
    end
    return after
end

function _ayhy_local_ion_work(segments, steps)
    kinetic_before = kinetic_after = electric = drift_work = velocity_work = zero(_CompositeQ)
    offset = 0
    for count in steps.counts
        first, last = offset + 1, offset + count
        opening = segments[first].receipt.kinetic_before
        kinetic_before += opening
        for i = first:last
            receipt = segments[i].receipt
            opening == receipt.kinetic_before ||
                throw(ArgumentError("adaptive Yee local ion kinetic endpoint does not telescope"))
            electric += receipt.electric_work
            drift_work += receipt.drift_residual_work
            velocity_work += receipt.velocity_residual_work
            opening = receipt.kinetic_after
        end
        kinetic_after += opening
        offset = last
    end
    return (
        kinetic_before = kinetic_before,
        kinetic_after = kinetic_after,
        kinetic_change = kinetic_after - kinetic_before,
        ion_electric_work = electric,
        velocity_residual_work = velocity_work,
        drift_residual_work = drift_work,
    )
end
