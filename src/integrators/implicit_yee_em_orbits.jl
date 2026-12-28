function _pyee_orbit_schedule(input, populations)
    input === nothing && return nothing
    counts = if input isa Tuple
        length(input) == populations || throw(
            ArgumentError("compatible Yee orbit schedule must match the ordered populations"),
        )
        map(_implicit_hybrid_subcycles, input)
    else
        n = _implicit_hybrid_subcycles(input)
        ntuple(_ -> n, populations)
    end
    return all(isone, counts) ? nothing : counts
end

_pyee_orbit_slots(species, ::Nothing, total) = total
function _pyee_orbit_slots(species, counts::Tuple, total)
    slots = 0
    for (ps, n) in zip(species, counts)
        slots = Base.checked_add(slots, Base.checked_mul(nparticles(ps), n))
    end
    return slots
end

function _pyee_check_orbit_duration(st, h::T, dt = h) where {T}
    schedule = st.orbit_schedule
    schedule === nothing && return nothing
    # Counts are powers of two. The minimum admissible macro duration is
    # exactly representable. A shorter input can round up to that boundary.
    limit = T(maximum(schedule)) * (2 * floatmin(T))
    h >= limit ||
        throw(ArgumentError("compatible Yee dt/subcycles must resolve each particle half interval"))
    h == limit &&
        dt < limit &&
        throw(
            ArgumentError(
                "compatible Yee dt/subcycles must resolve each particle half interval before conversion",
            ),
        )
    return nothing
end

# The interval retains its actual opening. Many earlier floats can give
# the same closing time after adding h. Each prior step had to resolve
# the shortest half leg. Scaling by a power of two also scales each ULP
# once the clock has advanced beyond 2^precision(T) such steps.
function _pyee_opening_clock(schedule, opening::T, time, step, h) where {T}
    isfinite(opening) && opening < time && isequal(opening + h, time) || return false
    step == 1 && return isequal(opening, zero(T))
    legs = schedule === nothing ? 1 : maximum(schedule)
    return opening >= _resolved_clock_lower_bound(T, step - 1) * T(legs)
end

_pyee_orbit_axes(row::Vector) = (row,)
_pyee_orbit_axes(rows::Tuple) = rows

_pyee_make_orbit_work(::YeeGrid{1}, particles, slots, ::Type{N}) where {N} =
    _pyee_line_orbit_work(particles, slots, N)
function _pyee_line_orbit_work(particles, slots, ::Type{N}) where {N}
    row(count) = zeros(N, count)
    return _PyeeOrbitWork(row(particles), row(particles), row(slots), Dict{Int,N}())
end

function _pyee_make_orbit_work(::YeeGrid{D}, particles, slots, ::Type{N}) where {D,N}
    rows(count) = ntuple(_ -> zeros(N, count), Val(D))
    balance = Dict{CartesianIndex{D},N}()
    return _PyeeTensorOrbitWork(rows(particles), rows(particles), rows(slots), balance)
end

_pyee_orbit_arrays(::Nothing) = ()
_pyee_orbit_arrays(w::_PyeeOrbitWork) = (w.opening, w.endpoint, w.origins)
_pyee_orbit_arrays(i::_PyeeOrbitInterval) =
    (i.opening, i.velocity..., _pyee_fields(i.fields)..., i.solution)
_pyee_orbit_arrays(phase::_PyeeOrbitPhase) =
    (phase.positions, _pyee_orbit_arrays(phase.interval)...)
_pyee_orbit_arrays(w::_PyeeTensorOrbitWork) = (w.opening..., w.endpoint..., w.origins...)
_pyee_orbit_arrays(i::_PyeeTensorOrbitInterval) =
    (i.opening..., i.velocity..., _pyee_fields(i.fields)..., i.solution)
_pyee_orbit_arrays(phase::_PyeeTensorOrbitPhase) =
    (phase.positions..., _pyee_orbit_arrays(phase.interval)...)
_pyee_orbit_arrays(phase::_PyeeReflectedOrbitPhase) =
    (_pyee_orbit_arrays(phase.orbit)..., _pyee_wall_arrays(phase.wall)...)
_pyee_wall_arrays(::Nothing) = ()
_pyee_wall_arrays(wall) = (wall.contacts,)

# Reflecting subcycles pair the exact orbit state with their wall receipt.
_pyee_orbit_state(phase) = phase
_pyee_orbit_state(phase::_PyeeReflectedOrbitPhase) = phase.orbit
_pyee_wall_ledger(phase) = nothing
_pyee_wall_ledger(phase::Union{_PyeePECReflectionInterval,_PyeeReflectedOrbitPhase}) = phase.wall

# A classical leg adds h/(2N) times the sum of two stored velocities.
# Both factors are multiples of the smallest quantum of T. When the
# first interval is known its half legs can give a coarser lattice.
# Initial positions, periods, wraps and reflections preserve the bound.
function _pyee_position_bits(st::ImplicitYeeEMPICStepper{T}, first_dt = nothing) where {T}
    bits = precision(T) - 1 - exponent(floatmin(T))
    half_bits = if first_dt === nothing
        bits
    else
        hbits = ndigits(denominator(_exact_rational(first_dt)); base = 2) - 1
        min(bits, hbits + 1 + trailing_zeros(maximum(st.orbit_schedule)))
    end
    _pyee_is_relativistic(st) || return bits + half_bits
    # Each gamma, including its upper enclosure, is at most
    # 2^(emax+2-exponent(c)). Add a bit for the sum and subtract
    # one because this gradient uses h/N instead of h/(2N).
    extra = 2 * precision(T) + exponent(floatmax(T)) + 2 - exponent(st.c)
    return bits + half_bits + extra
end

function _pyee_orbit_coordinate(
    g,
    x,
    period,
    ::Type{T},
    initial,
    bits = typemax(Int),
) where {T<:AbstractFloat}
    return x isa _PyeeRational &&
           ispow2(denominator(x)) &&
           ndigits(denominator(x); base = 2) - 1 <= bits &&
           0 <= x &&
           (_pyee_pec(g) ? x <= period : x < period) &&
           (!initial || x == _exact_rational(_from_exact(T, x)))
end
_pyee_orbit_view(g, x, period, ::Type{T}) where {T} =
    _pyee_pec(g) ? _from_exact(T, x) : _pyee_cell_lift(x, period, T).wrapped

function _pyee_orbit_storage(
    st::ImplicitYeeEMPICStepper{T,S,K,M,D},
    particles,
    slots,
) where {T,S,K,M,D}
    work, schedule = st.work.orbits, st.orbit_schedule
    if work === nothing
        phase = st.orbit_phase
        schedule === nothing &&
            (phase === nothing || (_pyee_pec(st.g) && phase isa _PyeePECPhase{T})) ||
            throw(ArgumentError("single-orbit compatible Yee carries subcycle state"))
        return nothing
    end
    if D == 1
        phase = _pyee_orbit_state(st.orbit_phase)
        work isa _PyeeOrbitWork && phase isa _PyeeOrbitPhase{T} || throw(
            ArgumentError(
                "compatible Yee orbit workspace or phase differs from the one-dimensional geometry",
            ),
        )
    else
        work isa _PyeeTensorOrbitWork{D} && st.orbit_phase isa _PyeeTensorOrbitPhase{D,T} || throw(
            ArgumentError(
                "compatible Yee orbit workspace or phase differs from the tensor geometry",
            ),
        )
    end
    schedule !== nothing &&
        length(schedule) == length(st.owners) &&
        all(
            a -> length(a) == particles,
            (_pyee_orbit_axes(work.opening)..., _pyee_orbit_axes(work.endpoint)...),
        ) &&
        all(a -> length(a) == slots, _pyee_orbit_axes(work.origins)) ||
        throw(DimensionMismatch("compatible Yee orbit subcycle storage differs from its schedule"))
    return nothing
end

function _pyee_orbit_initial_phase(schedule, ::YeeGrid{1,T}) where {T}
    return schedule === nothing ? nothing : _PyeeOrbitPhase{T}(_PyeeRational[], nothing)
end

function _pyee_orbit_initial_phase(schedule, ::YeeGrid{D,T}) where {D,T}
    return schedule === nothing ? nothing :
           _PyeeTensorOrbitPhase{D,T}(ntuple(_ -> _PyeeRational[], Val(D)), nothing)
end

function _pyee_initial_phase(schedule, g, wall_budget)
    phase = _pyee_orbit_initial_phase(schedule, g)
    return phase isa _PyeeOrbitPhase && wall_budget !== nothing ?
           _PyeeReflectedOrbitPhase(phase, nothing) : phase
end

function _pyee_validate_orbit_positions(
    st::ImplicitYeeEMPICStepper{T,S,K,M,D},
    species,
    positions,
    initial,
    bits = _pyee_position_bits(st),
) where {T,S,K,M,D}
    periods = _pyee_period(st.g)
    axes = _pyee_orbit_axes(positions)
    particles = foldl((n, ps) -> Base.checked_add(n, nparticles(ps)), species; init = 0)
    length(axes) == D &&
        all(a -> length(a) == particles && all(i -> isassigned(a, i), eachindex(a)), axes) || throw(
        ArgumentError("compatible Yee exact subcycle positions differ from the population layout"),
    )
    i = 0
    for ps in species, p in eachindex(ps.weight)
        i += 1
        for d = 1:D
            x, period = axes[d][i], periods[d]
            _pyee_orbit_coordinate(st.g, x, period, T, initial, bits) &&
                isequal(ps.x[d][p], _pyee_orbit_view(st.g, x, period, T)) || throw(
                ArgumentError(
                    "compatible Yee public position differs from its exact subcycle coordinate",
                ),
            )
        end
    end
    return nothing
end

function _pyee_orbit_charge!(out, species, positions::Vector{N}, st, w = st.work) where {N}
    fill!(out, zero(N))
    Q, g = _number_maker(N), st.g
    if _pyee_pec(g)
        _pyee_cavity_orbit_charge!(out, species, positions, _pyee_cavity_geometry(w, st))
        _pyee_add_background!(out, st._background, g)
        return out
    end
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

function _pyee_stage_orbit!(
    st::ImplicitYeeEMPICStepper{T,S,K,M,D},
    species,
    initial,
) where {T,S,K,M,D}
    w = st.work
    orbit = w.orbits
    orbit === nothing && return nothing
    opening = _pyee_orbit_axes(orbit.opening)
    if initial
        periods = _pyee_period(st.g)
        i = 0
        for (ps, endpoint) in zip(species, w.endpoint_species), p in eachindex(ps.weight)
            i += 1
            for d = 1:D
                x = _exact_rational(ps.x[d][p])
                opening[d][i] = x
                endpoint.x[d][p] = _pyee_orbit_view(st.g, x, periods[d], T)
            end
        end
    else
        phase = _pyee_orbit_state(st.orbit_phase)::_PyeeOrbitPhaseState{D,T}
        foreach(copyto!, opening, _pyee_orbit_axes(phase.positions))
    end
    return nothing
end

function _pyee_orbit_endpoints!(w, st::ImplicitYeeEMPICStepper{T,S,K,M,D}, z) where {T,S,K,M,D}
    Q = _pyee_number(w)
    orbit = something(w.orbits)
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    relativity = w.relativity
    light2 = relativity === nothing ? Q(false) : Q(st.c)^2
    periods = map(Q, _pyee_period(st.g))
    cavity, specular = _pyee_pec(st.g), w.specular
    origins, closing = _pyee_orbit_axes(orbit.origins), _pyee_orbit_axes(orbit.endpoint)
    foreach(copyto!, closing, _pyee_orbit_axes(orbit.opening))
    foreach(a -> fill!(a, Q(false)), w.path_error)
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
                before = k == 1 ? _pyee_proper_velocity(old, p, Q) : map(i -> Q(z[i-3n]), row)
                after = map(i -> Q(z[i]), row)
                velocity = if relativity === nothing
                    map((a, b) -> (a + b) / 2, before, after)
                else
                    gamma0 = k == 1 ? relativity.before[slot] : relativity.after[slot-n]
                    gamma1 = _pyee_gamma_bounds(sum(abs2, after), light2, T)
                    relativity.before[slot], relativity.after[slot] = gamma0, gamma1
                    gradient = _pyee_relativistic_gradient(gamma0, gamma1, before, after, T)
                    sum(abs2, gradient) < light2 ||
                        throw(_CompatibleYeeTrialError(:subluminal_orbit))
                    gradient
                end
                for c = 1:3
                    w.average_velocity[c][slot] = velocity[c]
                    k == count && (endpoint.v[c][p] = z[row[c]])
                end
                for d = 1:D
                    x = closing[d][particle_base+p]
                    y = x + duration * velocity[d]
                    origins[d][slot] = x
                    if cavity
                        y = _pyee_close_cavity_leg!(w, slot, k == 1 ? 0 : n, x, y - x, periods[d])
                    end
                    w.lift[d][slot] = y
                    closing[d][particle_base+p] = cavity ? y : mod(y, periods[d])
                end
                if k == count && specular !== nothing
                    endpoint.v[1][p] *= _pyee_specular_parity(specular.paths[slot])
                end
            end
            slot_base += n
        end
        for d = 1:D, p = 1:n
            endpoint.x[d][p] = _pyee_orbit_view(st.g, closing[d][particle_base+p], periods[d], T)
        end
        particle_base += n
    end
    return 3slot_base
end

@inline function _pyee_orbit_balance!(balance, i, amount)
    iszero(amount) || (balance[i] = get(balance, i, zero(amount)) + amount)
    return nothing
end

function _pyee_couple_orbits!(w, st)
    Q, g = _pyee_number(w), st.g
    orbit = w.orbits::_PyeeOrbitWork
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    dx, a = Q(only(g.dx)), Q(st.shape.half_width)
    ncell = only(g.n)
    _pyee_clear_coupling!(w)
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
                # Only exact numbers can show that the charge is conserved exactly.
                advected = _pyee_is_exact(w) ? duration * charge * vx : zero(vx)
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
                all(iszero, values(balance)) ||
                    error("compatible Yee particle subinterval violates exact cloud continuity")
                _pyee_each_basis(x, y, g, a, Val(true)) do i, coefficient
                    for c = 2:3
                        w.exact_current[c][i] +=
                            macro_charge * w.average_velocity[c][slot] * coefficient / dx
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

function _pyee_orbit_force!(out::Vector{T}, w, st, z, v_scale) where {T}
    Q = _pyee_number(w)
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    exact_v = Q(false)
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
                _, parts =
                    _euler_kick_parts(velocity..., electric..., magnetic..., factor, Val(:predict))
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

_pyee_copy_orbit_coordinates(positions::Vector{_PyeeRational}) = copy(positions)
_pyee_copy_orbit_coordinates(positions::Tuple) = map(copy, positions)

_pyee_make_orbit_interval(time, opening::Vector{_PyeeRational}, velocity, fields, solution) =
    _PyeeOrbitInterval(time, opening, velocity, fields, solution)
_pyee_make_orbit_interval(time, opening::Tuple, velocity, fields, solution) =
    _PyeeTensorOrbitInterval(time, opening, velocity, fields, solution)

_pyee_make_orbit_phase(positions::Vector{_PyeeRational}, interval, ::Type{T}) where {T} =
    _PyeeOrbitPhase{T}(positions, interval)
_pyee_make_orbit_phase(
    positions::NTuple{D,Vector{_PyeeRational}},
    interval,
    ::Type{T},
) where {D,T} = _PyeeTensorOrbitPhase{D,T}(positions, interval)

function _pyee_capture_orbit_phase(
    st::ImplicitYeeEMPICStepper{T,S,K,M,D};
    initial = false,
) where {T,S,K,M,D}
    w = st.work
    orbit = w.orbits
    if orbit === nothing
        return _pyee_pec(st.g) ? _pyee_capture_pec_phase(st, initial) : nothing
    end
    positions = _pyee_copy_orbit_coordinates(initial ? orbit.opening : orbit.endpoint)
    _pyee_validate_orbit_positions(st, w.endpoint_species, positions, initial)
    # Only the 1D cavity reflects, so a reflected phase never holds tensor orbits.
    specular = w.specular
    if initial
        phase = _pyee_make_orbit_phase(positions, nothing, T)
        specular === nothing && return phase
        return _PyeeReflectedOrbitPhase(phase::_PyeeOrbitPhase{T}, nothing)
    end
    particles = length(first(_pyee_orbit_axes(positions)))
    velocity = ntuple(_ -> Vector{T}(undef, particles), 3)
    i = 0
    for ps in w.old_species, p in eachindex(ps.weight)
        i += 1
        for c = 1:3
            velocity[c][i] = ps.v[c][p]
        end
    end
    fields = YeeFields{D,T}(map(copy, w.old_fields.E), map(copy, w.old_fields.B))
    opening = _pyee_copy_orbit_coordinates(orbit.opening)
    interval = _pyee_make_orbit_interval(st.time[], opening, velocity, fields, copy(w.z))
    phase = _pyee_make_orbit_phase(positions, interval, T)
    specular === nothing && return phase
    wall = deepcopy(specular.ledger::_PyeePECSpecularLedger)
    return _PyeeReflectedOrbitPhase(phase::_PyeeOrbitPhase{T}, wall)
end

function _pyee_validate_orbit_wall(st, phase, species, step)
    reflected = phase isa _PyeeReflectedOrbitPhase
    reflected == (st.work.specular !== nothing) ||
        throw(ArgumentError("compatible Yee subcycle history differs from its wall policy"))
    reflected || return nothing
    wall = phase.wall
    iszero(step) == (wall === nothing) ||
        throw(ArgumentError("compatible PEC subcycle contacts differ from their clock"))
    wall === nothing || _pyee_validate_wall_receipt(st, wall, species)
    return nothing
end

function _pyee_validate_orbit_phase(
    st::ImplicitYeeEMPICStepper{T,S,K,M,D},
    phase,
    species,
    time,
    step,
    h,
) where {T,S,K,M,D}
    if st.orbit_schedule === nothing
        _pyee_pec(st.g) && return _pyee_validate_pec_phase(st, phase, species, time, step, h)
        phase === nothing ||
            throw(ArgumentError("compatible Yee single-orbit checkpoint carries subcycle history"))
        return nothing
    end
    _pyee_validate_orbit_wall(st, phase, species, step)
    phase = _pyee_orbit_state(phase)
    phase_type = D == 1 ? _PyeeOrbitPhase{T} : _PyeeTensorOrbitPhase{D,T}
    phase isa phase_type ||
        throw(ArgumentError("compatible Yee exact subcycle phase differs from its geometry"))
    interval = phase.interval
    iszero(step) &&
        interval !== nothing &&
        throw(ArgumentError("unadvanced compatible Yee subcycles have interval history"))
    iszero(step) && return _pyee_validate_orbit_positions(st, species, phase.positions, true)
    _pyee_check_orbit_duration(st, h)
    interval !== nothing &&
        _pyee_opening_clock(st.orbit_schedule, interval.opening_time, time, step, h) ||
        throw(ArgumentError("compatible Yee subcycle opening clock differs from its interval"))
    # At step two exactly one addition from zero produced the opening.
    # Any earlier duration is unknown after that.
    bits = _pyee_position_bits(st, step == 2 ? interval.opening_time : nothing)
    closing_bits =
        step == 1 ? _pyee_position_bits(st, h) :
        step == 2 ? max(bits, _pyee_position_bits(st, h)) : bits
    _pyee_validate_orbit_positions(st, species, phase.positions, false, closing_bits)
    count = length(first(_pyee_orbit_axes(phase.positions)))
    slots = _pyee_orbit_slots(species, st.orbit_schedule, count)
    opening, periods = _pyee_orbit_axes(interval.opening), _pyee_period(st.g)
    for (axis, period) in zip(opening, periods)
        length(axis) == count &&
            all(i -> isassigned(axis, i), eachindex(axis)) &&
            all(x -> _pyee_orbit_coordinate(st.g, x, period, T, step == 1, bits), axis) ||
            throw(ArgumentError("compatible Yee subcycle opening position differs from its grid"))
    end
    length(interval.solution) == _pyee_dimension(st.g, slots) &&
        all(isfinite, interval.solution) &&
        all(a -> length(a) == count && all(isfinite, a), interval.velocity) || throw(
        ArgumentError("compatible Yee subcycle opening velocities or solution differ in layout"),
    )
    _pyee_field_values(interval.fields, st.g)
    return nothing
end

function _pyee_same_orbit_report(
    a::CompatibleYeeSolveReport{T},
    b::CompatibleYeeSolveReport{T},
) where {T}
    return all(field -> isequal(getfield(a, field), getfield(b, field)), fieldnames(typeof(a)))
end

function _pyee_same_orbit_report(
    a::RelativisticYeeSolveReport{T},
    b::RelativisticYeeSolveReport{T},
) where {T}
    return _pyee_same_orbit_report(a.solve, b.solve) &&
           a.kinetic_before == b.kinetic_before &&
           a.kinetic_after == b.kinetic_after &&
           a.kinetic_change_error_bound == b.kinetic_change_error_bound
end

function _pyee_replay_orbits!(
    st::ImplicitYeeEMPICStepper{T,S,K,M,D},
    phase::_PyeeOrbitPhaseState{D,T},
    species,
    saved,
) where {T,S,K,M,D}
    iszero(saved.step) && return nothing
    interval = something(phase.interval)
    _pyee_reserve!(st, species)
    w = st.work
    orbit = something(w.orbits)
    periods = _pyee_period(st.g)
    opening = _pyee_orbit_axes(interval.opening)
    foreach(copyto!, _pyee_orbit_axes(orbit.opening), opening)
    foreach(copyto!, _pyee_fields(w.old_fields), _pyee_fields(interval.fields))
    index = 0
    for ps in w.old_species, p in eachindex(ps.weight)
        index += 1
        for d = 1:D
            ps.x[d][p] = _pyee_orbit_view(st.g, opening[d][index], periods[d], T)
        end
        for c = 1:3
            ps.v[c][p] = interval.velocity[c][index]
        end
    end
    _pyee_replay_accepted_trial!(st, interval, species, saved)
    isequal(orbit.endpoint, phase.positions) ||
        throw(ArgumentError("compatible Yee accepted subcycle coordinates differ on replay"))
    return nothing
end

function _pyee_replay_orbits!(st, phase::_PyeeReflectedOrbitPhase, species, saved)
    _pyee_replay_orbits!(st, phase.orbit, species, saved)
    iszero(saved.step) && return nothing
    specular = st.work.specular::_PyeePECSpecularWork
    isequal(specular.ledger, phase.wall) ||
        throw(ArgumentError("compatible PEC subcycle contacts or momentum differ on replay"))
    return nothing
end

function _pyee_replay_accepted_trial!(
    st::ImplicitYeeEMPICStepper{T},
    interval,
    species,
    saved,
) where {T}
    report = _pyee_common_report(saved.last_report)
    w = st.work
    _pyee_stage_values!(st, saved.last_dt)
    isequal(w.charge0, saved.charge_n) && w.charge_scale == report.charge_scale ||
        throw(ArgumentError("compatible Yee opening charge or charge scale differs on replay"))
    _pyee_constraints(
        st,
        w.old_fields,
        saved.current,
        w.charge0,
        w.charge0,
        zero(T);
        continuity = false,
    )
    # A solve that had to repeat its trials in exact numbers reports their first residual.
    matches(exact) =
        isequal(maximum(_pyee_residual!(w.residual, st, w.z; exact)), report.initial_residual)
    matches(false) ||
        matches(true) ||
        throw(ArgumentError("compatible Yee initial residual differs on replay"))
    copyto!(w.z, interval.solution)
    metrics = _pyee_residual!(w.residual, st, w.z; exact = true)
    _implicit_pic_set_metrics!(st, metrics)
    w.initial_residual, w.tolerance = report.initial_residual, report.tolerance
    w.newton_iterations, w.linear_iterations = report.newton_iterations, report.linear_iterations
    w.residual_evaluations, w.backtracks = report.residual_evaluations, report.backtracks
    replayed = _pyee_report(st, saved.time, saved.step)
    _pyee_same_orbit_report(replayed, saved.last_report) &&
        isequal(w.charge1, saved.charge_np1) &&
        isequal(w.current, saved.current) &&
        isequal((E = w.endpoint.E, B = w.endpoint.B), saved.fields) &&
        all(
            pair -> isequal(pair[1].x, pair[2].x) && isequal(pair[1].v, pair[2].v),
            zip(w.endpoint_species, species),
        ) || throw(ArgumentError("compatible Yee accepted paths, fields or work differ on replay"))
    return nothing
end
