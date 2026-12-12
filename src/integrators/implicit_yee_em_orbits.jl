function _pyee_orbit_schedule(input, g, populations)
    input === nothing && return nothing
    counts = if input isa Tuple
        length(input) == populations ||
            throw(ArgumentError("compatible Yee orbit schedule must match the ordered populations"))
        map(_implicit_hybrid_subcycles, input)
    else
        n = _implicit_hybrid_subcycles(input)
        ntuple(_ -> n, populations)
    end
    all(isone, counts) && return nothing
    g isa YeeGrid{1} || throw(ArgumentError("compatible Yee subcycles require a one-dimensional grid"))
    return counts
end

_pyee_orbit_slots(species, ::Nothing, total) = total
function _pyee_orbit_slots(species, counts::Tuple, total)
    slots = 0
    for (ps, n) in zip(species, counts)
        slots = Base.checked_add(slots, Base.checked_mul(nparticles(ps), n))
    end
    return slots
end

function _pyee_check_orbit_duration(st, h::T) where {T}
    schedule = st.orbit_schedule
    schedule === nothing && return nothing
    Q = _exact_rational
    Q(h) >= 2 * Q(floatmin(T)) * maximum(schedule) ||
        throw(ArgumentError("compatible Yee dt/subcycles must resolve each particle half interval"))
    return nothing
end

_pyee_orbit_arrays(::Nothing) = ()
_pyee_orbit_arrays(w::_PyeeOrbitWork) = (w.opening, w.endpoint, w.origins)
_pyee_orbit_arrays(i::_PyeeOrbitInterval) = (i.opening, i.velocity..., _pyee_fields(i.fields)..., i.solution)
_pyee_orbit_arrays(phase::_PyeeOrbitPhase) = (phase.positions, _pyee_orbit_arrays(phase.interval)...)

function _pyee_orbit_storage(st, particles, slots)
    work, schedule = st.work.orbits, st.orbit_schedule
    if work === nothing
        schedule === nothing && st.orbit_phase === nothing ||
            throw(ArgumentError("single-orbit compatible Yee carries subcycle state"))
        return nothing
    end
    schedule !== nothing && st.orbit_phase !== nothing && length(schedule) == length(st.owners) &&
        length(work.opening) == length(work.endpoint) == particles && length(work.origins) == slots ||
        throw(DimensionMismatch("compatible Yee orbit subcycle storage differs from its schedule"))
    return nothing
end

function _pyee_orbit_initial_phase(schedule, ::Type{T}) where {T}
    return schedule === nothing ? nothing : _PyeeOrbitPhase{T}(_PyeeRational[], nothing)
end

function _pyee_validate_orbit_positions(st, species, positions)
    period = only(_pyee_period(st.g))
    positions isa Vector{_PyeeRational} &&
        length(positions) == foldl((n, ps) -> Base.checked_add(n, nparticles(ps)), species; init = 0) &&
        all(i -> isassigned(positions, i), eachindex(positions)) ||
        throw(ArgumentError("compatible Yee exact subcycle positions differ from the population layout"))
    i = 0
    for ps in species, p in eachindex(ps.weight)
        i += 1
        x = positions[i]
        denominator(x) > 0 && 0 <= x < period &&
            isequal(ps.x[1][p], _pyee_cell_lift(x, period, typeof(st.c)).wrapped) ||
            throw(ArgumentError("compatible Yee public position differs from its exact subcycle coordinate"))
    end
    return nothing
end

function _pyee_orbit_charge!(out, species, positions, st)
    fill!(out, zero(_PyeeRational))
    Q, g = _exact_rational, st.g
    a = Q(st.shape.half_width)
    index = 0
    for ps in species, p in eachindex(ps.weight)
        index += 1
        charge = Q(ps.q) * Q(ps.weight[p])
        iszero(charge) && continue
        x = positions[index]
        _pyee_each_basis(x, x, g, a, Val(true)) do i, coefficient
            out[i] += charge * coefficient
        end
    end
    _pyee_add_background!(out, st._background, g)
    return out
end

function _pyee_stage_orbit!(st::ImplicitYeeEMPICStepper{T}, species, initial) where {T}
    w = st.work
    orbit = w.orbits
    orbit === nothing && return nothing
    if initial
        period = only(_pyee_period(st.g))
        i = 0
        for (ps, endpoint) in zip(species, w.endpoint_species), p in eachindex(ps.weight)
            i += 1
            x = _exact_rational(ps.x[1][p])
            orbit.opening[i] = x
            endpoint.x[1][p] = _pyee_cell_lift(x, period, T).wrapped
        end
    else
        phase = st.orbit_phase::_PyeeOrbitPhase{T}
        copyto!(orbit.opening, phase.positions)
    end
    return nothing
end

function _pyee_orbit_endpoints!(st::ImplicitYeeEMPICStepper{T}, z) where {T}
    w, Q = st.work, _exact_rational
    orbit = w.orbits::_PyeeOrbitWork
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    relativity = w.relativity
    light2 = relativity === nothing ? zero(_PyeeRational) : Q(st.c)^2
    period = only(_pyee_period(st.g))
    copyto!(orbit.endpoint, orbit.opening)
    fill!(w.path_error[1], zero(_PyeeRational))
    particle_base = slot_base = 0
    for (s, old) in enumerate(w.old_species)
        endpoint = w.endpoint_species[s]
        n, count = nparticles(old), counts[s]
        iszero(n) && continue
        duration = w.tau / count
        for k = 1:count
            block = 3slot_base
            for p = 1:n
                slot = slot_base + p
                row = ntuple(c -> block + (c - 1) * n + p, Val(3))
                before = k == 1 ? _pyee_proper_velocity(old, p) : map(i -> Q(z[i-3n]), row)
                after = map(i -> Q(z[i]), row)
                velocity = if relativity === nothing
                    map((a, b) -> (a + b) / 2, before, after)
                else
                    gamma0 = k == 1 ? relativity.before[slot] : relativity.after[slot-n]
                    gamma1 = _pyee_gamma_bounds(sum(abs2, after), light2, T)
                    relativity.before[slot], relativity.after[slot] = gamma0, gamma1
                    gradient = _pyee_relativistic_gradient(gamma0, gamma1, before, after, T)
                    sum(abs2, gradient) < light2 || throw(_CompatibleYeeTrialError(:subluminal_orbit))
                    gradient
                end
                for c = 1:3
                    w.average_velocity[c][slot] = velocity[c]
                    k == count && (endpoint.v[c][p] = z[row[c]])
                end
                x = orbit.endpoint[particle_base+p]
                y = x + duration * w.average_velocity[1][slot]
                orbit.origins[slot] = x
                w.lift[1][slot] = y
                orbit.endpoint[particle_base+p] = mod(y, period)
            end
            slot_base += n
        end
        for p = 1:n
            endpoint.x[1][p] = _pyee_cell_lift(orbit.endpoint[particle_base+p], period, T).wrapped
        end
        particle_base += n
    end
    return 3slot_base
end

@inline function _pyee_orbit_balance!(balance, i, amount)
    iszero(amount) || (balance[i] = get(balance, i, zero(_PyeeRational)) + amount)
    return nothing
end

function _pyee_couple_orbits!(st)
    w, Q, g = st.work, _exact_rational, st.g
    orbit = w.orbits::_PyeeOrbitWork
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    dx, a = Q(only(g.dx)), Q(st.shape.half_width)
    ncell = only(g.n)
    foreach(field -> fill!(field, zero(_PyeeRational)), (w.exact_current..., w.Ep..., w.Bp..., w.kinematic_bound))
    particle_base = slot_base = 0
    for (s, old) in enumerate(w.old_species)
        n, count = nparticles(old), counts[s]
        iszero(n) && continue
        duration = w.tau / count
        for k = 1:count
            for p = 1:n
                slot = slot_base + p
                x, y = orbit.origins[slot], w.lift[1][slot]
                endpoint = k == count ? orbit.endpoint[particle_base+p] : orbit.origins[slot+n]
                charge = Q(old.q) * Q(old.weight[p])
                macro_charge = charge / count
                vx = w.average_velocity[1][slot]
                advected = duration * charge * vx
                balance = empty!(orbit.balance)
                if !iszero(advected)
                    _pyee_each_basis(x, x, g, a, Val(true)) do i, coefficient
                        _pyee_orbit_balance!(balance, i, -charge * coefficient)
                    end
                    _pyee_each_basis(endpoint, endpoint, g, a, Val(true)) do i, coefficient
                        _pyee_orbit_balance!(balance, i, charge * coefficient)
                    end
                end
                _pyee_each_basis(x, y, g, a, Val(false)) do i, coefficient
                    w.exact_current[1][i] += macro_charge * vx * coefficient
                    w.Ep[1][slot] += dx * w.mean_E[1][i] * coefficient
                    w.Bp[2][slot] += dx * w.mean_B[2][i] * coefficient
                    w.Bp[3][slot] += dx * w.mean_B[3][i] * coefficient
                    if !iszero(advected)
                        flux = advected * coefficient
                        _pyee_orbit_balance!(balance, i, flux)
                        _pyee_orbit_balance!(balance, mod1(i + 1, ncell), -flux)
                    end
                end
                all(iszero, values(balance)) || error("compatible Yee particle subinterval violates exact cloud continuity")
                _pyee_each_basis(x, y, g, a, Val(true)) do i, coefficient
                    for c = 2:3
                        w.exact_current[c][i] += macro_charge * w.average_velocity[c][slot] * coefficient / dx
                        w.Ep[c][slot] += w.mean_E[c][i] * coefficient
                    end
                    w.Bp[1][slot] += w.mean_B[1][i] * coefficient
                end
            end
            slot_base += n
        end
        particle_base += n
    end
    return nothing
end

function _pyee_orbit_force!(out::Vector{T}, st, z, v_scale) where {T}
    w, Q = st.work, _exact_rational
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    exact_v = zero(_PyeeRational)
    slot_base = 0
    for (s, old) in enumerate(w.old_species)
        n, count = nparticles(old), counts[s]
        iszero(n) && continue
        factor = w.tau * w.factors[s] / count
        for k = 1:count
            block = 3slot_base
            for p = 1:n
                slot = slot_base + p
                velocity = ntuple(c -> w.average_velocity[c][slot], 3)
                electric = ntuple(c -> w.Ep[c][slot], 3)
                magnetic = ntuple(c -> w.Bp[c][slot], 3)
                _, parts = _euler_kick_parts(velocity..., electric..., magnetic..., factor, Val(:predict))
                for c = 1:3
                    row = block + (c - 1) * n + p
                    previous = k == 1 ? Q(old.v[c][p]) : Q(z[row-3n])
                    exact = Q(z[row]) - previous - parts[c+3]
                    w.force_residual[c][slot] = exact
                    normalized = exact / v_scale
                    value = _from_exact(T, normalized)
                    isfinite(value) || throw(_CompatibleYeeTrialError(:residual_range))
                    out[row] = value
                    exact_v = max(exact_v, abs(normalized))
                end
            end
            slot_base += n
        end
    end
    return exact_v
end

function _pyee_orbit_work(st)
    w, Q = st.work, _exact_rational
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    particle, residual = zero(_PyeeRational), zero(_PyeeRational)
    offset = 0
    for (s, old) in enumerate(w.old_species)
        n, count = nparticles(old), counts[s]
        iszero(n) && continue
        duration = w.tau / count
        charge, mass = Q(old.q), Q(old.m)
        for _ = 1:count
            for p = 1:n, c = 1:3
                slot = offset + p
                weighted_velocity = Q(old.weight[p]) * w.average_velocity[c][slot]
                particle += duration * charge * weighted_velocity * w.Ep[c][slot]
                residual += mass * weighted_velocity * w.force_residual[c][slot]
            end
            offset += n
        end
    end
    return particle, residual
end

function _pyee_capture_orbit_phase(st::ImplicitYeeEMPICStepper{T}; initial = false) where {T}
    w = st.work
    orbit = w.orbits
    orbit === nothing && return nothing
    positions = copy(initial ? orbit.opening : orbit.endpoint)
    _pyee_validate_orbit_positions(st, w.endpoint_species, positions)
    initial && return _PyeeOrbitPhase{T}(positions, nothing)
    velocity = ntuple(_ -> Vector{T}(undef, length(positions)), 3)
    i = 0
    for ps in w.old_species, p in eachindex(ps.weight)
        i += 1
        for c = 1:3
            velocity[c][i] = ps.v[c][p]
        end
    end
    fields = YeeFields{1,T}(map(copy, w.old_fields.E), map(copy, w.old_fields.B))
    interval = _PyeeOrbitInterval(st.time[], copy(orbit.opening), velocity, fields, copy(w.z))
    return _PyeeOrbitPhase{T}(positions, interval)
end

function _pyee_validate_orbit_phase(st::ImplicitYeeEMPICStepper{T}, phase, species, time, step, h) where {T}
    if st.orbit_schedule === nothing
        phase === nothing || throw(ArgumentError("compatible Yee single-orbit checkpoint carries subcycle history"))
        return nothing
    end
    phase isa _PyeeOrbitPhase{T} || throw(ArgumentError("compatible Yee exact subcycle phase is missing"))
    _pyee_validate_orbit_positions(st, species, phase.positions)
    interval = phase.interval
    if iszero(step)
        interval === nothing || throw(ArgumentError("unadvanced compatible Yee subcycles have interval history"))
        return nothing
    end
    _pyee_check_orbit_duration(st, h)
    interval isa _PyeeOrbitInterval{T} && isfinite(interval.opening_time) &&
        0 <= interval.opening_time < time && isequal(interval.opening_time + h, time) &&
        (step == 1 ? isequal(interval.opening_time, zero(T)) : interval.opening_time > 0) ||
        throw(ArgumentError("compatible Yee subcycle opening clock differs from its interval"))
    count = length(phase.positions)
    slots = _pyee_orbit_slots(species, st.orbit_schedule, count)
    period = only(_pyee_period(st.g))
    length(interval.opening) == count && length(interval.solution) == _pyee_dimension(st.g, slots) &&
        all(a -> length(a) == count && all(isfinite, a), interval.velocity) && all(isfinite, interval.solution) &&
        all(i -> isassigned(interval.opening, i), eachindex(interval.opening)) &&
        all(x -> denominator(x) > 0 && 0 <= x < period, interval.opening) ||
        throw(ArgumentError("compatible Yee subcycle opening positions, velocities or solution differ in layout"))
    _pyee_field_values(interval.fields, st.g)
    return nothing
end

function _pyee_same_orbit_report(a::CompatibleYeeSolveReport{T}, b::CompatibleYeeSolveReport{T}) where {T}
    return all(field -> isequal(getfield(a, field), getfield(b, field)), fieldnames(typeof(a)))
end

function _pyee_same_orbit_report(a::RelativisticYeeSolveReport{T}, b::RelativisticYeeSolveReport{T}) where {T}
    return _pyee_same_orbit_report(a.solve, b.solve) && a.kinetic_before == b.kinetic_before &&
           a.kinetic_after == b.kinetic_after && a.kinetic_change_error_bound == b.kinetic_change_error_bound
end

function _pyee_replay_orbits!(st::ImplicitYeeEMPICStepper{T}, phase::_PyeeOrbitPhase{T}, species, saved) where {T}
    iszero(saved.step) && return nothing
    interval = phase.interval::_PyeeOrbitInterval{T}
    report = _pyee_common_report(saved.last_report)::CompatibleYeeSolveReport{T}
    _pyee_reserve!(st, species)
    w = st.work
    orbit = w.orbits::_PyeeOrbitWork
    period = only(_pyee_period(st.g))
    copyto!(orbit.opening, interval.opening)
    foreach(copyto!, _pyee_fields(w.old_fields), _pyee_fields(interval.fields))
    index = 0
    for ps in w.old_species, p in eachindex(ps.weight)
        index += 1
        ps.x[1][p] = _pyee_cell_lift(interval.opening[index], period, T).wrapped
        for c = 1:3
            ps.v[c][p] = interval.velocity[c][index]
        end
    end
    _pyee_stage_values!(st, saved.last_dt)
    isequal(w.charge0, saved.charge_n) && w.charge_scale == report.charge_scale ||
        throw(ArgumentError("compatible Yee subcycle opening charge or charge scale differs on replay"))
    _pyee_constraints(st, w.old_fields, saved.current, w.charge0, w.charge0, zero(T); continuity = false)
    initial = _pyee_residual!(w.residual, st, w.z)
    isequal(maximum(initial), report.initial_residual) ||
        throw(ArgumentError("compatible Yee subcycle initial residual differs on replay"))
    copyto!(w.z, interval.solution)
    metrics = _pyee_residual!(w.residual, st, w.z)
    _implicit_pic_set_metrics!(st, metrics)
    w.initial_residual, w.tolerance = report.initial_residual, report.tolerance
    w.newton_iterations, w.linear_iterations = report.newton_iterations, report.linear_iterations
    w.residual_evaluations, w.backtracks = report.residual_evaluations, report.backtracks
    replayed = _pyee_report(st, saved.time, saved.step)
    _pyee_same_orbit_report(replayed, saved.last_report) &&
        isequal(orbit.endpoint, phase.positions) && isequal(w.charge1, saved.charge_np1) &&
        isequal(w.current, saved.current) &&
        isequal((E = w.endpoint.E, B = w.endpoint.B), saved.fields) &&
        all(pair -> isequal(pair[1].x, pair[2].x) && isequal(pair[1].v, pair[2].v), zip(w.endpoint_species, species)) ||
        throw(ArgumentError("compatible Yee accepted subcycle paths, fields or work differ on replay"))
    return nothing
end
