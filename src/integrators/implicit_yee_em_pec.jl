_pyee_pec(::YeeGrid) = false
_pyee_pec(g::YeeGrid{1}) = !g.periodic[1]
_pyee_charge_shape(g::YeeGrid) = g.n
_pyee_charge_shape(g::YeeGrid{1}) = (g.n[1] + Int(_pyee_pec(g)),)

function _pyee_current_values(current, g)
    _yee_check_shape(current, g, true)
    all(_yee_all_finite, current) || throw(ArgumentError("compatible Yee current must be finite"))
    _pyee_pec(g) && _yee_validate_electric_pec(current, g)
    return nothing
end

function _pyee_pec_endpoint(ideal, L::T) where {T}
    Q = _number_maker(typeof(ideal))
    0 <= ideal <= Q(L) || throw(_CompatibleYeeTrialError(:pec_wall_crossing))
    stored = _from_exact(T, ideal)
    return (wrapped = stored, lifted = Q(stored))
end

function _pyee_pec_incidence(edge, node)
    Q = _exact_rational
    node == 1 && return Q(edge[1])
    node > length(edge) && return -Q(edge[end])
    return Q(edge[node]) - Q(edge[node-1])
end

_pyee_pec_surfaces(fields, charge) = (
    _exact_rational(first(fields.E[1])) - first(charge),
    -_exact_rational(last(fields.E[1])) - last(charge),
)

# A row of equal cells between the plates. `unit` is 6a^2 for a cloud of the half width a.
struct _PyeeEqualCavity{N}
    cells::Int
    dx::N
    width::N
    length::N
    unit::N
end
_pyee_cavity_geometry(w, st) = _pyee_cavity_geometry(w, st.g, st.shape)
function _pyee_cavity_geometry(w, g::YeeGrid{1}, shape)
    N, Q = eltype(w.charge1), _pyee_number(w)
    width = Q(shape.half_width)
    return _PyeeEqualCavity{N}(g.n[1], Q(g.dx[1]), width, Q(g.L[1]), 6 * width^2)
end
@inline _pyee_cavity_node(geometry::_PyeeEqualCavity, i) = (i - 1) * geometry.dx
@inline _pyee_cavity_cell(geometry::_PyeeEqualCavity, i) = geometry.dx
@inline _pyee_cavity_dual(geometry::_PyeeEqualCavity, i) = geometry.dx
# The cells that a cloud touches on its way between two places.
@inline function _pyee_cavity_edges(geometry::_PyeeEqualCavity, lower, upper)
    (; dx, width, cells) = geometry
    return _yee_cloud_edge_span(lower, upper, dx, width, cells) .+ 1
end

# The part of a cloud above a node at the distance t below its middle, times 6a^2.
@inline function _pyee_cloud_part(t, a, unit)
    above = t + a
    _is_positive(above) || return zero(t)
    _is_positive(t) || return 3 * (above * above)
    below = a - t
    return _is_positive(below) ? unit - 3 * (below * below) : unit
end
# The first integral of this part over t, times 6a^2.
@inline function _pyee_cloud_first(t, a, unit)
    above = t + a
    _is_positive(above) || return zero(t)
    _is_positive(t) || return above * above * above
    below = a - t
    return _is_positive(below) ? unit * t + below * below * below : unit * t
end
# Both integrals, the second one times 24a^2.
@inline function _pyee_cloud_integrals(t, a, unit)
    above = t + a
    _is_positive(above) || return zero(t), zero(t)
    square = above * above
    _is_positive(t) || return square * above, square * square
    below, line = a - t, unit * t
    _is_positive(below) || return line, 2 * (line * t + a^4)
    middle = t * t
    return line + below * below * below, square * square - 2 * (middle * middle)
end
# The part and its first integral for a cloud at rest, or the differences of both integrals over
# a path.
@inline function _pyee_cavity_knot(geometry, i, lower, upper, moving)
    node, a, unit = _pyee_cavity_node(geometry, i), geometry.width, geometry.unit
    from = lower - node
    moving || return _pyee_cloud_part(from, a, unit), 4 * _pyee_cloud_first(from, a, unit)
    return map(
        -,
        _pyee_cloud_integrals(upper - node, a, unit),
        _pyee_cloud_integrals(from, a, unit),
    )
end

# The reciprocal length of a path, for its edges and its nodes. The odd divisor differs from
# marker to marker, so an exact sum of such quotients would grow with every marker. Exact numbers
# therefore keep 128 bits of the reciprocal. The deposit and the gather share it, so the work of
# the current still equals the work of the force. The velocity cancels the divisor of an edge if
# the path has no rounding defect. Such a path keeps the exact reciprocal, and its charge is
# conserved exactly.
function _pyee_path_rates(travel, exact::Bool)
    rate = one(travel) / travel
    return rate, rate
end
function _pyee_path_rates(travel::_PyeeRational, exact::Bool)
    rate = inv(travel)
    short = _round_significant(rate, 128; down = true)
    return exact ? rate : short, short
end

# Scatter the current of one straight path and return the fields averaged along it. A cell takes
# the part of the cloud inside it, and an inner node the difference between the mean parts of the
# cloud above its two cells. Between two plates, transverse fields and currents have only inner
# nodes, and the charge of the clamped tails belongs to the plates. `exact` states that the path
# ends where the velocity leads. Otherwise `rounding` takes the largest charge error of each node.
function _pyee_cavity_path!(w, current, rounding, geometry, x, y, charge, velocity, exact::Bool)
    z, unit, cells = zero(x), geometry.unit, geometry.cells
    lower, upper = minmax(x, y)
    moving = lower < upper
    travel = moving ? upper - lower : one(z)
    along, across = _pyee_path_rates(travel, exact)
    edge_rate, magnetic_rate, node_rate = along / unit, across / unit, across / (4 * unit)
    lost = z
    if !exact && _pyee_is_exact(w)
        flown = w.tau * velocity[1] * along
        lost = abs(charge * (moving ? one(z) - (x < y ? flown : -flown) : flown)) / unit
    end
    flow = (
        charge * velocity[1] * edge_rate,
        charge * velocity[2] * node_rate,
        charge * velocity[3] * node_rate,
    )
    ex = ey = ez = by = bz = z
    edges = _pyee_cavity_edges(geometry, lower, upper)
    left = 4 * unit * travel
    edge_knot, node_knot = _pyee_cavity_knot(geometry, first(edges), lower, upper, moving)
    for i = first(edges):(last(edges)+1)
        right = z
        if i <= last(edges)
            next_edge, next_node = _pyee_cavity_knot(geometry, i + 1, lower, upper, moving)
            cell = _pyee_cavity_cell(geometry, i)
            part, right = edge_knot - next_edge, (node_knot - next_node) / cell
            share = part / cell
            current[1][i] += flow[1] * share
            ex += part * w.mean_E[1][i]
            by += part * w.mean_B[2][i]
            bz += part * w.mean_B[3][i]
            if !iszero(lost)
                rounding[i] += lost * share
                rounding[i+1] += lost * share
            end
            edge_knot, node_knot = next_edge, next_node
        end
        if 1 < i <= cells
            part = left - right
            share = part / _pyee_cavity_dual(geometry, i)
            current[2][i] += flow[2] * share
            current[3][i] += flow[3] * share
            ey += part * w.mean_E[2][i]
            ez += part * w.mean_E[3][i]
        end
        left = right
    end
    electric = (edge_rate * ex, node_rate * ey, node_rate * ez)
    return electric, (z, magnetic_rate * by, magnetic_rate * bz)
end

# Couple one marker whose path ends at its stored place without a contact.
function _pyee_couple_cavity_marker!(w, current, rounding, geometry, ps, p, marker)
    Q = _pyee_number(w)
    x, y = Q(ps.x[1][p]), w.lift[1][marker]
    charge = Q(ps.q) * Q(ps.weight[p])
    velocity = ntuple(c -> w.average_velocity[c][marker], Val(3))
    exact = iszero(w.path_error[1][marker])
    electric, magnetic =
        _pyee_cavity_path!(w, current, rounding, geometry, x, y, charge, velocity, exact)
    for c = 1:3
        w.Ep[c][marker] = electric[c]
        w.Bp[c][marker] = magnetic[c]
    end
    return nothing
end

function _pyee_couple_pec!(w, g::YeeGrid{1}, shape)
    geometry = _pyee_cavity_geometry(w, g, shape)
    _pyee_clear_coupling!(w)
    marker = 0
    for ps in w.old_species, p in eachindex(ps.weight)
        marker += 1
        _pyee_couple_cavity_marker!(w, w.exact_current, w.kinematic_bound, geometry, ps, p, marker)
    end
    return nothing
end

_pyee_orbit_arrays(i::_PyeePECInterval) =
    (i.opening, i.velocity..., _pyee_fields(i.fields)..., i.solution)
_pyee_orbit_arrays(i::_PyeePECReflectionInterval) =
    (_pyee_orbit_arrays(i.opening)..., i.wall.contacts)
_pyee_pec_opening_interval(interval::_PyeePECInterval) = interval
_pyee_pec_opening_interval(interval::_PyeePECReflectionInterval) = interval.opening
_pyee_pec_opening_fields(::Nothing) = nothing
_pyee_pec_opening_fields(phase::_PyeePECPhase) = _pyee_pec_opening_interval(phase).fields
_pyee_pec_opening_fields(phase::_PyeeReflectedOrbitPhase) = _pyee_pec_opening_fields(phase.orbit)
function _pyee_pec_opening_fields(phase::_PyeeOrbitPhase)
    return phase.interval === nothing ? nothing : phase.interval.fields
end

# Exact closed-cloud nodal charge at carried coordinates, with both end tails.
function _pyee_cavity_orbit_charge!(out, species, positions, geometry)
    Q = _number_maker(eltype(out))
    fill!(out, Q(false))
    owners = ((ps, p) for ps in species for p in eachindex(ps.weight))
    for ((ps, p), x) in zip(owners, positions)
        charge = Q(ps.q) * Q(ps.weight[p])
        iszero(charge) || _pyee_cavity_deposit!(out, geometry, Q(x), charge)
    end
    return out
end

function _pyee_cavity_deposit!(out, geometry, x, charge)
    a, unit = geometry.width, geometry.unit
    knot(i) = _pyee_cloud_first(x - _pyee_cavity_node(geometry, i), a, unit)
    edges = _pyee_cavity_edges(geometry, x, x)
    scale = charge / unit
    left, before = unit, knot(first(edges))
    for i in edges
        after = knot(i + 1)
        right = (before - after) / _pyee_cavity_cell(geometry, i)
        out[i] += scale * (left - right)
        left, before = right, after
    end
    out[last(edges)+1] += scale * left
    return nothing
end

# Couple one straight physical leg. `charge` carries its share of the macro interval
# and `share` its part of the particle's own force average. Polar E and axial B are
# reflected into the unfolded coordinate, where homogeneous 1D PEC has zero normal B.
function _pyee_cavity_leg!(w, geometry, slot, x, y, charge, share, parity, velocity, exact)
    electric, magnetic = _pyee_cavity_path!(
        w,
        w.exact_current,
        w.kinematic_bound,
        geometry,
        x,
        y,
        charge,
        (parity * velocity[1], velocity[2], velocity[3]),
        exact,
    )
    electric = (parity * electric[1], electric[2], electric[3])
    magnetic = map(b -> parity * b, magnetic)
    for c = 1:3
        w.Ep[c][slot] += share * electric[c]
        w.Bp[c][slot] += share * magnetic[c]
    end
    return electric, magnetic
end

# Event-free subcycles. Every leg ends at its exact coordinate, so no rounding
# defect enters the nodal charge balance.
function _pyee_couple_cavity_legs!(w, st, orbit::_PyeeOrbitWork)
    Q = _pyee_number(w)
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    geometry = _pyee_cavity_geometry(w, st)
    origins = orbit.origins
    _pyee_clear_coupling!(w)
    slot = 0
    for (s, ps) in enumerate(w.old_species), _ = 1:counts[s], p in eachindex(ps.weight)
        slot += 1
        charge = Q(ps.q) * Q(ps.weight[p]) / counts[s]
        row = slot
        velocity = ntuple(c -> w.average_velocity[c][row], 3)
        x, y = origins[slot], w.lift[1][slot]
        _pyee_cavity_leg!(w, geometry, slot, x, y, charge, 1, 1, velocity, true)
    end
    return nothing
end

# Close one leg. The displacement belongs to the chart unfolded over the whole
# interval, whose normal direction follows the contacts made before this leg.
function _pyee_close_cavity_leg!(w, slot, stride, x, displacement, L)
    specular = w.specular
    if specular === nothing
        y = x + displacement
        0 <= y <= L || throw(_CompatibleYeeTrialError(:pec_wall_crossing))
        return y
    end
    previous = 0
    if stride > 0
        path = specular.paths[slot-stride]
        previous = path.previous + path.count
    end
    direction = isodd(previous) ? -displacement : displacement
    path = _pyee_specular_path(x, direction, L, specular.max_contacts, previous)
    specular.paths[slot] = path
    return path.finish
end

function _pyee_capture_pec_phase(st::ImplicitYeeEMPICStepper{T}, initial) where {T}
    initial && return nothing
    w = st.work
    count = length(w.lift[1])
    opening = Vector{T}(undef, count)
    velocity = ntuple(_ -> Vector{T}(undef, count), 3)
    i = 0
    for ps in w.old_species, p in eachindex(ps.weight)
        i += 1
        opening[i] = ps.x[1][p]
        for c = 1:3
            velocity[c][i] = ps.v[c][p]
        end
    end
    fields = YeeFields{1,T}(map(copy, w.old_fields.E), map(copy, w.old_fields.B))
    interval = _PyeePECInterval(st.time[], opening, velocity, fields, copy(w.z))
    w.specular === nothing && return interval
    return _PyeePECReflectionInterval(interval, deepcopy(w.specular.ledger::_PyeePECSpecularLedger))
end

function _pyee_validate_pec_phase(
    st::ImplicitYeeEMPICStepper{T},
    interval,
    species,
    time,
    step,
    h,
) where {T}
    if iszero(step)
        interval === nothing ||
            throw(ArgumentError("unadvanced compatible PEC has an interval witness"))
        return nothing
    end
    if st.work.specular === nothing
        interval isa _PyeePECInterval{T} ||
            throw(ArgumentError("compatible event-free PEC requires its straight interval witness"))
    else
        interval isa _PyeePECReflectionInterval{T} ||
            throw(ArgumentError("compatible specular PEC requires its contact interval witness"))
        _pyee_validate_wall_receipt(st, interval.wall, species)
    end
    interval = _pyee_pec_opening_interval(interval)
    interval isa _PyeePECInterval{T} &&
        isfinite(interval.opening_time) &&
        0 <= interval.opening_time < time &&
        isequal(interval.opening_time + h, time) &&
        (step == 1 ? iszero(interval.opening_time) : interval.opening_time > 0) ||
        throw(ArgumentError("compatible PEC opening clock differs from its completed interval"))
    count = foldl((n, ps) -> Base.checked_add(n, nparticles(ps)), species; init = 0)
    length(interval.opening) == count &&
        all(x -> 0 <= x <= st.g.L[1], interval.opening) &&
        all(a -> length(a) == count && all(isfinite, a), interval.velocity) &&
        length(interval.solution) == _pyee_dimension(st.g, count) &&
        all(isfinite, interval.solution) || throw(
        ArgumentError("compatible PEC opening particles or nonlinear solution differ in layout"),
    )
    _pyee_field_values(interval.fields, st.g)
    return nothing
end

function _pyee_validate_wall_receipt(st, wall, species)
    counts, impulse = _pyee_specular_contact_totals(st, wall.contacts, species)
    counts == wall.counts &&
        impulse == wall.wall_impulse &&
        all(isfinite, (wall.lorentz_impulse..., wall.residual_impulse...)) ||
        throw(ArgumentError("compatible PEC reflected wall receipt differs from its contact list"))
    return nothing
end

function _pyee_replay_pec!(st, interval::_PyeePECInterval, species, saved)
    _pyee_reserve!(st, species)
    w = st.work
    foreach(copyto!, _pyee_fields(w.old_fields), _pyee_fields(interval.fields))
    i = 0
    for ps in w.old_species, p in eachindex(ps.weight)
        i += 1
        ps.x[1][p] = interval.opening[i]
        for c = 1:3
            ps.v[c][p] = interval.velocity[c][i]
        end
    end
    _pyee_replay_accepted_trial!(st, interval, species, saved)
    return nothing
end

function _pyee_replay_pec!(st, interval::_PyeePECReflectionInterval, species, saved)
    _pyee_replay_pec!(st, interval.opening, species, saved)
    isequal(st.work.specular.ledger, interval.wall) ||
        throw(ArgumentError("compatible PEC wall contacts or momentum differ on replay"))
    return nothing
end

function _pyee_pec_constraints(st, fields, current, charge0, charge1, dt, continuity, scale)
    # Closed electrical incidence carries no charge out of the domain.
    # The two end-node Gauss rows instead define induced conductor charge.
    sum(charge0) == sum(charge1) ||
        throw(ArgumentError("compatible PEC source-free interval changed total deposited charge"))
    Q = _exact_rational
    C = G = zero(_PyeeRational)
    tau = Q(dt)
    for i in eachindex(charge1)
        if i != 1 && i != lastindex(charge1)
            G = max(G, abs(_pyee_pec_incidence(fields.E[1], i) - charge1[i]))
        end
        if continuity
            defect = charge1[i] - charge0[i] + tau * _pyee_pec_incidence(current[1], i)
            C = max(C, abs(defect))
        end
    end
    values = (C / scale, G / scale)
    tolerance = Q(st.constraint_tolerances[1]) + Q(st.constraint_tolerances[2])
    all(v -> v <= tolerance, values) || throw(_CompatibleYeeTrialError(:constraint_tolerance))
    return values
end

function _pyee_pec_current_bound(w)
    Q = _exact_rational
    error_bound(i) = abs(Q(w.current[1][i]) - w.exact_current[1][i])
    n = length(w.current[1])
    current_bound = left = zero(_PyeeRational)
    for i in eachindex(w.charge1)
        right = i <= n ? error_bound(i) : zero(_PyeeRational)
        bound = w.tau * (left + right)
        defect = w.charge1[i] - w.charge0[i] + w.tau * _pyee_pec_incidence(w.current[1], i)
        abs(defect) <= w.kinematic_bound[i] + bound ||
            error("compatible PEC exact closed-node continuity bound failed")
        w.orbits === nothing ||
            iszero(
                w.charge1[i] - w.charge0[i] + w.tau * _pyee_pec_incidence(w.exact_current[1], i),
            ) ||
            error("compatible PEC subcycles violate exact macro continuity")
        current_bound = max(current_bound, bound)
        left = right
    end
    return current_bound
end

function _pyee_pec_diagnostics(st)
    source = st.charge_np1
    surfaces = _pyee_pec_surfaces(st.fields, source)
    phase = st.orbit_phase
    opening = _pyee_pec_opening_fields(phase)
    before = opening === nothing ? surfaces : _pyee_pec_surfaces(opening, st.charge_n)
    result = (
        field_boundary = :homogeneous_pec,
        surface_charge = surfaces,
        surface_charge_change = map(-, surfaces, before),
        conductor_charge_balance = sum(surfaces) + sum(source),
    )
    st.work.specular === nothing && return result
    z = zero(_PyeeRational)
    wall = _pyee_wall_ledger(phase)
    opening === nothing ||
        wall !== nothing ||
        throw(ArgumentError("specular Yee diagnostics require a reflection interval"))
    receipt = wall === nothing ? nothing : deepcopy(merge(wall, (wall_work = (z, z),)))
    return merge(result, (specular_wall = receipt,))
end
