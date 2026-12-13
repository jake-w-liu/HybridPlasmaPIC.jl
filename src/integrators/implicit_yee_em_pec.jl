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
    Q = _exact_rational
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

# Use the original closed-cloud charge, including the clamped nodal end tails.
# The longitudinal derivative belongs to the real edges and both endpoint
# divergence rows. PEC tangential shape rows contribute only at interior
# nodes. The same rational orbit averages scatter current and gather fields.
function _pyee_couple_pec!(w, g::YeeGrid{1}, shape)
    Q = _exact_rational
    h, a = Q(g.dx[1]), Q(shape.half_width)
    n = g.n[1]
    z = zero(_PyeeRational)
    foreach(row -> fill!(row, z), (w.exact_current..., w.Ep..., w.Bp..., w.kinematic_bound))
    offset = 0
    for ps in w.old_species
        for p in eachindex(ps.weight)
            marker = offset + p
            x, y = Q(ps.x[1][p]), w.lift[1][marker]
            charge = Q(ps.q) * Q(ps.weight[p])
            Vx, Vy, Vz = ntuple(c -> w.average_velocity[c][marker], 3)
            defect = abs(charge * w.path_error[1][marker])
            for edge in _yee_cloud_edge_span(x, y, h, a, n)
                lower = edge * h
                coefficient = if x == y
                    last(_yee_cloud_edge(x, lower, h, a))
                else
                    (first(_yee_cloud_edge(y, lower, h, a)) - first(_yee_cloud_edge(x, lower, h, a))) / (y - x)
                end
                i = edge + 1
                w.exact_current[1][i] += charge * Vx * coefficient
                gather = h * coefficient
                w.Ep[1][marker] += gather * w.mean_E[1][i]
                w.Bp[2][marker] += gather * w.mean_B[2][i]
                w.Bp[3][marker] += gather * w.mean_B[3][i]
                bound = defect * coefficient
                w.kinematic_bound[i] += bound
                w.kinematic_bound[i+1] += bound
            end
            for node in _yee_cloud_node_span(x, y, h, a, n)
                coefficient = _yee_cloud_node_path(x, y, node, h, a)
                i = node + 1
                w.exact_current[2][i] += charge * Vy * coefficient / h
                w.exact_current[3][i] += charge * Vz * coefficient / h
                w.Ep[2][marker] += coefficient * w.mean_E[2][i]
                w.Ep[3][marker] += coefficient * w.mean_E[3][i]
            end
        end
        offset += nparticles(ps)
    end
    return nothing
end

_pyee_orbit_arrays(i::_PyeePECInterval) =
    (i.opening, i.velocity..., _pyee_fields(i.fields)..., i.solution)
_pyee_orbit_arrays(i::_PyeePECReflectionInterval) =
    (_pyee_orbit_arrays(i.opening)..., i.wall.contacts)
_pyee_pec_opening_interval(interval::_PyeePECInterval) = interval
_pyee_pec_opening_interval(interval::_PyeePECReflectionInterval) = interval.opening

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
        wall = interval.wall
        counts, impulse = _pyee_specular_contact_totals(st, wall.contacts, species)
        counts == wall.counts &&
            impulse == wall.wall_impulse &&
            all(isfinite, (wall.lorentz_impulse..., wall.residual_impulse...)) || throw(
            ArgumentError("compatible PEC reflected wall receipt differs from its contact list"),
        )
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
        current_bound = max(current_bound, bound)
        left = right
    end
    return current_bound
end

function _pyee_pec_diagnostics(st)
    source = st.charge_np1
    surfaces = _pyee_pec_surfaces(st.fields, source)
    interval = st.orbit_phase
    interval === nothing ||
        interval isa _PyeePECPhase ||
        throw(ArgumentError("PEC diagnostics require a plate interval"))
    before =
        interval === nothing ? surfaces :
        _pyee_pec_surfaces(_pyee_pec_opening_interval(interval).fields, st.charge_n)
    result = (
        field_boundary = :homogeneous_pec,
        surface_charge = surfaces,
        surface_charge_change = map(-, surfaces, before),
        conductor_charge_balance = sum(surfaces) + sum(source),
    )
    st.work.specular === nothing && return result
    z = zero(_PyeeRational)
    interval === nothing ||
        interval isa _PyeePECReflectionInterval ||
        throw(ArgumentError("specular Yee diagnostics require a reflection interval"))
    wall = interval === nothing ? nothing : deepcopy(merge(interval.wall, (wall_work = (z, z),)))
    return merge(result, (specular_wall = wall,))
end
