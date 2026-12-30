# All exact report/source values are known numeric records, not opaque metadata.
function _pyee_finite(x::Rational{BigInt})
    denominator(x) > 0 || throw(ArgumentError("compatible Yee exact scalar must be finite"))
    return nothing
end
function _pyee_finite(x::Real)
    isfinite(x) || throw(ArgumentError("compatible Yee scalar must be finite"))
    return nothing
end
_pyee_finite(x::Tuple) = foreach(_pyee_finite, x)
_pyee_finite(x::AbstractArray{Rational{BigInt}}) = foreach(_pyee_finite, x)
function _pyee_finite(report::CompatibleYeeSolveReport)
    for i = 1:fieldcount(typeof(report))
        _pyee_finite(getfield(report, i))
    end
    return nothing
end
function _pyee_validate_relativistic_report(report)
    before, after = report.kinetic_before, report.kinetic_after
    bound = report.kinetic_change_error_bound
    _pyee_finite((before, after, bound))
    0 <= before[1] <= before[2] && 0 <= after[1] <= after[2] && bound >= 0 ||
        throw(ArgumentError("compatible Yee relativistic kinetic enclosure is invalid"))
    delta = report.solve.delta_kinetic
    after[1] - before[2] <= delta + bound && delta - bound <= after[2] - before[1] ||
        throw(ArgumentError("compatible Yee relativistic kinetic enclosures disagree"))
    return nothing
end

function _pyee_validate_report(st::ImplicitYeeEMPICStepper{T}, r, time, step, h) where {T}
    if _pyee_is_relativistic(st)
        r isa RelativisticYeeSolveReport{T} ||
            throw(ArgumentError("compatible Yee requires its relativistic kinetic report"))
        _pyee_validate_relativistic_report(r)
        r = r.solve
    end
    r isa CompatibleYeeSolveReport{T} &&
        r.step == step &&
        isequal(r.time, time) &&
        isequal(r.dt, h) ||
        throw(ArgumentError("compatible Yee report must match completed clock/history"))
    _pyee_finite(r)
    Q, c = _exact_rational, st.controls
    r.initial_residual >= 0 &&
        r.tolerance >= 0 &&
        r.tolerance == _from_exact(T, Q(c.atol) + Q(c.rtol) * Q(r.initial_residual)) &&
        all(>=(one(T)), r.scales) &&
        all(x -> 0 <= x <= Q(r.tolerance), r.exact_residuals) &&
        r.residuals == map(x -> _from_exact(T, x), r.exact_residuals) ||
        throw(ArgumentError("compatible Yee report residual/scale policy differs"))
    _implicit_pic_counters_valid(r, c, _pyee_dimension(st.g, 0)) ||
        throw(ArgumentError("compatible Yee report counters differ from fixed policy"))
    tolerance = Q(st.constraint_tolerances[1]) + Q(st.constraint_tolerances[2])
    r.charge_scale >= 1 &&
        0 <= r.continuity <= tolerance &&
        0 <= r.gauss <= tolerance &&
        r.kinematic_bound >= 0 &&
        r.current_rounding_bound >= 0 &&
        r.continuity <= r.kinematic_bound + r.current_rounding_bound &&
        0 <= r.path_error < maximum(_pyee_period(st.g)) ||
        throw(ArgumentError("compatible Yee report constraint/bound values differ"))
    r.defects == (
            r.delta_kinetic - r.particle_work,
            r.particle_work - r.exact_current_work,
            r.exact_current_work - r.current_work,
            r.delta_field + r.current_work,
        ) &&
        r.defects[1] == r.particle_residual_work &&
        iszero(r.defects[2]) &&
        iszero(r.curl_adjoint_work) &&
        r.defects[4] == r.field_residual_work + r.curl_adjoint_work &&
        r.energy_change == r.delta_kinetic + r.delta_field == sum(r.defects) ||
        throw(ArgumentError("compatible Yee complete signed work identities differ"))
    st.orbit_schedule === nothing ||
        (iszero(r.kinematic_bound) && iszero(r.path_error)) ||
        throw(
            ArgumentError(
                "compatible Yee subcycle report carries coordinate-rounding error in the exact path",
            ),
        )
    return nothing
end

_pyee_magnetic_gauss(fields, g::YeeGrid{1}) = zero(Rational{BigInt})
function _pyee_magnetic_gauss(fields, g::YeeGrid)
    Q = _exact_rational
    h = map(Q, g.dx)
    volume = prod(h)
    flux_scale = maximum(eachindex(h)) do d
        return (volume / h[d]) * maximum(x -> abs(Q(x)), fields.B[d])
    end
    scale = max(one(volume), flux_scale)
    return maximum(
        i -> volume * abs(_pyee_divergence(fields.B, i, g, true)) / scale,
        CartesianIndices(fields.B[1]),
    )
end
function _pyee_constraints(
    st,
    fields,
    current,
    charge0,
    charge1,
    h;
    continuity::Bool = true,
    scale = st.work.charge_scale,
)
    _pyee_field_values(fields, st.g)
    foreach(_pyee_finite, (charge0, charge1))
    _pyee_current_values(current, st.g)
    if _pyee_pec(st.g)
        return _pyee_pec_constraints(st, fields, current, charge0, charge1, h, continuity, scale)
    end
    iszero(sum(charge0)) && iszero(sum(charge1)) ||
        throw(ArgumentError("compatible Yee source snapshots must be exactly neutral"))
    Q, g = _exact_rational, st.g
    volume = prod(Q, g.dx)
    C = G = zero(Rational{BigInt})
    for i in CartesianIndices(charge1)
        incidence = volume * _pyee_divergence(fields.E, i, g, false)
        G = max(G, abs(incidence - charge1[i]))
        if continuity
            flux = volume * _pyee_divergence(current, i, g, false)
            C = max(C, abs(charge1[i] - charge0[i] + Q(h) * flux))
        end
    end
    values = (C / scale, G / scale)
    tolerance = Q(st.constraint_tolerances[1]) + Q(st.constraint_tolerances[2])
    all(x -> x <= tolerance, values) || throw(_CompatibleYeeTrialError(:constraint_tolerance))
    _pyee_magnetic_gauss(fields, g) <= tolerance ||
        throw(_CompatibleYeeTrialError(:magnetic_gauss_tolerance))
    return values
end

# The interval report uses the frozen opening scale. The conditioned
# endpoint must also satisfy Gauss at its own scale before publication.
function _pyee_final_constraints(st; continuity = true)
    w = st.work
    values = _pyee_constraints(st, w.endpoint, w.current, w.charge0, w.charge1, w.h; continuity)
    tolerance = sum(_exact_rational, st.constraint_tolerances)
    defect = values[2] * w.charge_scale
    # All endpoint scales are at least one.
    if defect > tolerance
        scale = _pyee_charge_scale(st, w.endpoint, w.endpoint_species, w.charge1)
        defect <= tolerance * scale || throw(_CompatibleYeeTrialError(:constraint_tolerance))
    end
    return values
end

# Each leg starts with the opening velocity. When that iterate passes,
# a component with no motion of weighted charge cannot carry current.
function _pyee_resting_component(species, c)
    for ps in species
        iszero(ps.q) && continue
        for i in eachindex(ps.weight)
            iszero(ps.weight[i]) || iszero(ps.v[c][i]) || return false
        end
    end
    return true
end

function _pyee_check_initial_motion(species, current, report)
    for c = 1:3
        _pyee_resting_component(species, c) &&
            any(!iszero, current[c]) &&
            throw(ArgumentError("compatible Yee current has no motion along its axis"))
    end
    iszero(report.delta_kinetic) && all(iszero, report.momentum_change) ||
        throw(ArgumentError("compatible Yee particle moments changed without a Newton update"))
    return nothing
end

function _pyee_check_static_sources(species, opening, closing, current, report)
    if ndims(closing) > 1 && iszero(report.newton_iterations)
        # All tensor meshes are periodic. Magnetic conditioning can change
        # a local curl, but every component still sums to zero exactly.
        # The raw electric iterate is the opening field at every edge.
        h = _exact_rational(report.dt)
        limit = report.exact_residuals[2] * _exact_rational(report.scales[2])
        for c = 1:3
            a = current[c]
            h * abs(_exact_float_sum(a)) <= length(a) * limit ||
                throw(ArgumentError("compatible Yee mean current violates the Ampère residual"))
        end
        _pyee_check_initial_motion(species, current, report)
    end
    _implicit_em_no_mobile_charge(species) || return nothing
    # A neutral marker can exchange momentum with a reflecting wall. Only
    # the electric sources and their work must vanish for every such orbit.
    _implicit_em_static_sources(opening, closing, current, report) &&
        iszero(report.exact_current_work) ||
        throw(ArgumentError("compatible Yee has source changes without mobile charge"))
    return nothing
end

function _pyee_check_opening_moments(st, species, report, fields, current)
    if report isa RelativisticYeeSolveReport
        # A marker with kinetic energy k has |p|^2 = k (2m + k/c^2).
        # Sum by Cauchy-Schwarz and take the upper energy enclosure.
        lo, hi = report.kinetic_before
        mass = _implicit_em_mobile_mass(species)
        p2_max = hi * (2mass + hi / _exact_rational(st.c)^2)
        _implicit_em_check_opening_moments(
            report.solve,
            mass,
            lo,
            p2_max,
            _momentum_rational(species),
        )
    else
        _implicit_em_check_opening_moments(report, _implicit_em_particle_moments(species))
    end
    energy = _pyee_field_energy(st.g, fields, _exact_rational(st.c)^2)
    solve = _pyee_common_report(report)
    opening2 = _implicit_em_check_opening_field(st, solve, energy)
    # The Yee midpoint is exact, so 2Emid - E1 is the opening field.
    projection = _pyee_metric_pair(st.g, fields.E, current, true)
    norm2 = _pyee_metric_pair(st.g, current, current, true)
    _implicit_em_check_current(
        _exact_rational(solve.dt),
        solve.current_work,
        projection,
        norm2,
        opening2,
    )
    _pyee_check_initial_current(st, species, solve, fields, current)
    return energy
end

function _pyee_check_initial_current(st, species, solve, fields, current)
    iszero(solve.newton_iterations) && !_pyee_pec(st.g) || return nothing
    Q, g = _exact_rational, st.g
    h, light2 = Q(solve.dt), Q(st.c)^2
    electric = solve.exact_residuals[2] * Q(solve.scales[2])
    magnetic = solve.exact_residuals[3] * Q(solve.scales[3])
    # The raw unknowns equal the opening fields. Subtract the raw and
    # conditioned Faraday rows to bound |Bmid - B1| by the magnetic defect.
    # A line leaves B unchanged. Each tensor curl difference uses two nodes.
    for c = 1:3
        limit = electric
        if !(g isa YeeGrid{1}) && !iszero(magnetic)
            for d in eachindex(g.n)
                d == c || (limit += 2 * h * light2 * magnetic / Q(g.dx[d]))
            end
        end
        for i in CartesianIndices(current[c])
            curl = _yee_curl_exact(fields.B, i, c, g, false)
            abs(h * (light2 * curl - Q(current[c][i]))) <= limit ||
                throw(ArgumentError("compatible Yee current violates the recorded Ampère residual"))
        end
    end
    g isa YeeGrid{1} && _pyee_check_initial_motion(species, current, solve)
    return nothing
end

function _pyee_ready!(st::ImplicitYeeEMPICStepper)
    isequal(st.work.charge0, st.charge_np1) ||
        throw(ArgumentError("compatible Yee cached endpoint charge differs from its sources"))
    _, gauss = _pyee_constraints(
        st,
        st.work.old_fields,
        st.J,
        st.work.charge0,
        st.work.charge0,
        zero(st.c);
        continuity = false,
    )
    bounds = if _pyee_is_relativistic(st)
        _pyee_relativistic_kinetic_bounds(st, st.owners, st.last_report, st.work.relativity.before)
    else
        nothing
    end
    energy = if st.last_report !== nothing && st.orbit_phase === nothing
        _pyee_check_opening_moments(st, st.owners, st.last_report, st.fields, st.J)
    end
    return gauss, bounds, energy
end
function _pyee_accumulate_kinetic(bounds, gamma, scaled_u2, ::Type{T}) where {T}
    lo = _pyee_reciprocal_gamma(1 + gamma[2], T, RoundDown)
    hi = _pyee_reciprocal_gamma(1 + gamma[1], T, RoundUp)
    return (bounds[1] + scaled_u2 * lo, bounds[2] + scaled_u2 * hi)
end

function _pyee_relativistic_kinetic_bounds(
    st::ImplicitYeeEMPICStepper{T},
    species,
    report,
    cached = nothing,
) where {T}
    Q = _exact_rational
    light2 = Q(st.c)^2
    z = zero(Rational{BigInt})
    bounds = (z, z)
    offset = 0
    schedule = st.orbit_schedule
    for (s, ps) in enumerate(species)
        for p in eachindex(ps.weight)
            mass = Q(ps.m) * Q(ps.weight[p])
            iszero(mass) && continue
            u2 = sum(abs2, _pyee_proper_velocity(ps, p))
            gamma = cached === nothing ? _pyee_gamma_bounds(u2, light2, T) : cached[offset+p]
            bounds = _pyee_accumulate_kinetic(bounds, gamma, mass * u2, T)
        end
        count = schedule === nothing ? 1 : schedule[s]
        offset += count * nparticles(ps)
    end
    report === nothing ||
        bounds == report.kinetic_after ||
        throw(ArgumentError("saved proper momenta differ from the compatible Yee kinetic report"))
    return bounds
end

function _pyee_relativistic_delta_bounds(difference, gamma0, gamma1, ::Type{T}) where {T}
    lo = _pyee_reciprocal_gamma(gamma0[2] + gamma1[2], T, RoundDown)
    hi = _pyee_reciprocal_gamma(gamma0[1] + gamma1[1], T, RoundUp)
    return difference * lo, abs(difference) * (hi - lo)
end

function _pyee_relativistic_kinetic_change(w, ::Type{T}) where {T}
    Q = _exact_rational
    z = zero(Rational{BigInt})
    delta = error_bound = z
    before = after = (z, z)
    relativity = w.relativity::_CompatibleYeeRelativisticWork
    gamma0, gamma1 = relativity.before, relativity.after
    index = 0
    for (old, endpoint) in zip(w.old_species, w.endpoint_species), p in eachindex(old.weight)
        index += 1
        mass = Q(old.m) * Q(old.weight[p])
        iszero(mass) && continue
        kinetic_input0 = mass * sum(abs2, _pyee_proper_velocity(old, p))
        kinetic_input1 = mass * sum(abs2, _pyee_proper_velocity(endpoint, p))
        g0, g1 = gamma0[index], gamma1[index]
        before = _pyee_accumulate_kinetic(before, g0, kinetic_input0, T)
        after = _pyee_accumulate_kinetic(after, g1, kinetic_input1, T)
        change, uncertainty =
            _pyee_relativistic_delta_bounds(kinetic_input1 - kinetic_input0, g0, g1, T)
        delta += change
        error_bound += uncertainty
    end
    return (; delta, before, after, error_bound)
end

function _pyee_orbit_relativistic_kinetic_change(st::ImplicitYeeEMPICStepper{T}) where {T}
    w, Q = st.work, _exact_rational
    relativity = w.relativity::_CompatibleYeeRelativisticWork
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    z = zero(_PyeeRational)
    delta = error_bound = z
    before = after = (z, z)
    offset = 0
    for (s, old) in enumerate(w.old_species)
        n, count = nparticles(old), counts[s]
        for p = 1:n
            mass = Q(old.m) * Q(old.weight[p])
            iszero(mass) && continue
            previous = mass * sum(abs2, _pyee_proper_velocity(old, p))
            before = _pyee_accumulate_kinetic(before, relativity.before[offset+p], previous, T)
            for k = 1:count
                start = offset + (k - 1) * n
                slot = start + p
                block = 3start
                next = mass * sum(c -> abs2(Q(w.z[block+(c-1)*n+p])), 1:3)
                change, uncertainty = _pyee_relativistic_delta_bounds(
                    next - previous,
                    relativity.before[slot],
                    relativity.after[slot],
                    T,
                )
                delta += change
                error_bound += uncertainty
                previous = next
            end
            last_slot = offset + (count - 1) * n + p
            after = _pyee_accumulate_kinetic(after, relativity.after[last_slot], previous, T)
        end
        offset += count * n
    end
    return (; delta, before, after, error_bound)
end

function _pyee_single_orbit_work(w)
    Q = _exact_rational
    work = particle_residual = zero(Rational{BigInt})
    offset = 0
    for old in w.old_species
        moved = resisted = zero(Rational{BigInt})
        for p in eachindex(old.weight)
            index = offset + p
            power(a) = sum(c -> w.average_velocity[c][index] * a[c][index], 1:3)
            weight = Q(old.weight[p])
            moved += weight * power(w.Ep)
            resisted += weight * power(w.force_residual)
        end
        work += Q(old.q) * moved
        particle_residual += Q(old.m) * resisted
        offset += nparticles(old)
    end
    return w.tau * work, particle_residual
end

_pyee_metric_pair(g::YeeGrid, a, b, electric) = prod(_exact_rational, g.dx) * _exact_array_dot(a, b)

function _pyee_metric_pair(g::NonuniformYeeGrid, a, b, electric)
    Q = _exact_rational
    result = zero(_PyeeRational)
    for c = 1:3
        weights = _yee_node(electric, c, 1) ? g._dual : g._width
        for i in eachindex(a[c])
            result += weights[i] * Q(a[c][i]) * Q(b[c][i])
        end
    end
    return result
end

_pyee_field_energy(g::YeeGrid, fields, light2) =
    _field_energy_rational(fields.E, fields.B, light2, g.dx)

function _pyee_field_energy(g::NonuniformYeeGrid, fields, light2)
    return (
        _pyee_metric_pair(g, fields.E, fields.E, true) +
        light2 * _pyee_metric_pair(g, fields.B, fields.B, false)
    ) / 2
end

_pyee_field_measure(::YeeGrid, electric, c, i) = 1
_pyee_global_measure(g::YeeGrid) = prod(_exact_rational, g.dx)
_pyee_global_measure(::NonuniformYeeGrid) = 1
_pyee_field_measure(g::NonuniformYeeGrid, electric, c, i) =
    _yee_node(electric, c, 1) ? g._dual[i[1]] : g._width[i[1]]

function _pyee_curl_work(g, w, light2)
    power = zero(_PyeeRational)
    for c = 1:3
        for i in CartesianIndices(w.mean_E[c])
            power +=
                _pyee_field_measure(g, true, c, i) *
                w.mean_E[c][i] *
                _yee_curl_exact(w.mean_B, i, c, g, false)
        end
        for i in CartesianIndices(w.mean_B[c])
            power -=
                _pyee_field_measure(g, false, c, i) *
                w.mean_B[c][i] *
                _yee_curl_exact(w.mean_E, i, c, g, true)
        end
    end
    return power * w.tau * _pyee_global_measure(g) * light2
end

function _pyee_report(st::ImplicitYeeEMPICStepper{T}, time::T, step::Int) where {T}
    w, Q = st.work, _exact_rational
    # The charge prefix can change the published longitudinal field even on
    # a periodic line with one orbit. Test the physical and Newton rows together.
    physical_e = maximum(a -> maximum(abs, a), w.exact_electric_residual) / Q(w.electric_scale)
    physical_b = maximum(a -> maximum(abs, a), w.exact_magnetic_residual) / Q(w.magnetic_scale)
    v, e, b = w.exact_residuals
    w.exact_residuals = (v, max(e, physical_e), max(b, physical_b))
    w.electric_residual = _from_exact(T, w.exact_residuals[2])
    w.magnetic_residual = _from_exact(T, w.exact_residuals[3])
    all(x -> x <= Q(w.tolerance), w.exact_residuals) ||
        throw(_CompatibleYeeTrialError(:exact_final_residual))
    continuity, gauss = _pyee_final_constraints(st)
    relativity = if _pyee_is_relativistic(st)
        w.orbits === nothing ? _pyee_relativistic_kinetic_change(w, T) :
        _pyee_orbit_relativistic_kinetic_change(st)
    else
        nothing
    end
    DK = if relativity === nothing
        _kinetic_energy_rational(w.endpoint_species) - _kinetic_energy_rational(w.old_species)
    else
        relativity.delta
    end
    g, light2 = st.g, Q(st.c)^2
    DU = _pyee_field_energy(g, w.endpoint, light2) - _pyee_field_energy(g, w.old_fields, light2)
    Wp, particle_residual = w.orbits === nothing ? _pyee_single_orbit_work(w) : _pyee_orbit_work(st)
    Wstar = w.tau * _pyee_metric_pair(g, w.mean_E, w.exact_current, true)
    W = w.tau * _pyee_metric_pair(g, w.mean_E, w.current, true)
    field_residual =
        _pyee_metric_pair(g, w.mean_E, w.exact_electric_residual, true) +
        light2 * _pyee_metric_pair(g, w.mean_B, w.exact_magnetic_residual, false)
    curl_work = _pyee_curl_work(g, w, light2)
    current_bound = if _pyee_pec(st.g)
        _pyee_pec_current_bound(w)
    else
        volume = prod(Q, st.g.dx)
        face_areas = map(h -> volume / Q(h), st.g.dx)
        _pyee_periodic_current_bound(st, w, volume, face_areas)
    end
    p0, p1 = _momentum_rational(w.old_species), _momentum_rational(w.endpoint_species)
    momentum_change = ntuple(c -> p1[c] - p0[c], 3)
    _pyee_finish_specular!(st, momentum_change)
    report = CompatibleYeeSolveReport(
        step,
        time,
        w.h,
        w.initial_residual,
        w.tolerance,
        (w.velocity_scale, w.electric_scale, w.magnetic_scale),
        (w.velocity_residual, w.electric_residual, w.magnetic_residual),
        w.exact_residuals,
        w.newton_iterations,
        w.linear_iterations,
        w.residual_evaluations,
        w.backtracks,
        w.charge_scale,
        continuity,
        gauss,
        maximum(w.kinematic_bound) / w.charge_scale,
        current_bound / w.charge_scale,
        maximum(a -> maximum(abs, a; init = zero(Rational{BigInt})), w.path_error),
        DK,
        DU,
        Wp,
        Wstar,
        W,
        particle_residual,
        field_residual,
        curl_work,
        (DK - Wp, Wp - Wstar, Wstar - W, DU + W),
        DK + DU,
        momentum_change,
    )
    if relativity !== nothing
        report = RelativisticYeeSolveReport(
            report,
            relativity.before,
            relativity.after,
            relativity.error_bound,
        )
    end
    _pyee_validate_report(st, report, time, step, w.h)
    return report
end

function _pyee_periodic_current_bound(st, w, volume, face_areas)
    Q = _exact_rational
    current_bound = zero(_PyeeRational)
    for i in CartesianIndices(w.charge1)
        bound = zero(Rational{BigInt})
        for d in eachindex(st.g.n)
            positive, negative = _yee_difference_indices(i, d, st.g, false)
            bound +=
                w.tau *
                face_areas[d] *
                (
                    abs(Q(w.current[d][positive]) - w.exact_current[d][positive]) +
                    abs(Q(w.current[d][negative]) - w.exact_current[d][negative])
                )
        end
        defect =
            w.charge1[i] - w.charge0[i] +
            w.tau * volume * _pyee_divergence(w.current, i, st.g, false)
        if w.orbits !== nothing
            exact_defect =
                w.charge1[i] - w.charge0[i] +
                w.tau * volume * _pyee_divergence(w.exact_current, i, st.g, false)
            iszero(exact_defect) || error("compatible Yee subcycles violate exact macro continuity")
        end
        abs(defect) <= w.kinematic_bound[i] + bound ||
            error("compatible Yee exact continuity bound identity failed")
        current_bound = max(current_bound, bound)
    end
    return current_bound
end

"""
    implicit_yee_em_diagnostics(st, species=st.owners)

Synchronous physical K/U/H, particle momentum, exact extensive source/Gauss
metrics and detached last solve/work report. True displayed overflow is Inf;
complete signed work uses original-Q endpoints. Relativistic diagnostics also
return exact bounds enclosing the physical endpoint kinetic and total energy.
"""
function implicit_yee_em_diagnostics(st::ImplicitYeeEMPICStepper{T}, species = st.owners) where {T}
    _acquire_pyee!(st)
    try
        _pyee_binding(st, species)
        _pyee_boundary(st)
        _pyee_stage!(st, species, zero(T))
        gauss, bounds, energy = _pyee_ready!(st)
        K = bounds === nothing ? _kinetic_energy_rational(species) : (bounds[1] + bounds[2]) / 2
        U =
            energy === nothing ? _pyee_field_energy(st.g, st.fields, _exact_rational(st.c)^2) :
            energy
        result = (
            kinetic = _from_exact(T, K),
            field = _from_exact(T, U),
            total = _from_exact(T, K + U),
            momentum = map(x -> _from_exact(T, x), _momentum_rational(species)),
            charge = sum(st.charge_np1),
            gauss = gauss,
            velocity_time_offset = zero(T),
            magnetic_time_offset = zero(T),
            current_time_offset = st.step[] == 0 ? zero(T) : -st.last_dt[] / 2,
            last_report = deepcopy(st.last_report),
        )
        if st._background !== nothing
            background = _pyee_background_total(st._background)
            result = merge(
                result,
                (
                    background_charge = deepcopy(background),
                    mobile_charge = result.charge - background,
                ),
            )
        end
        if !_pyee_1d(st.g)
            result = merge(result, (magnetic_gauss = _pyee_magnetic_gauss(st.fields, st.g),))
        elseif _pyee_pec(st.g)
            result = merge(result, _pyee_pec_diagnostics(st))
        end
        schedule = st.orbit_schedule
        schedule === nothing || (result = merge(result, (orbit_subcycles = schedule,)))
        bounds === nothing && return result
        return merge(
            result,
            (
                kinematics = :relativistic_proper_velocity,
                kinetic_bounds = bounds,
                total_bounds = map(k -> k + U, bounds),
            ),
        )
    finally
        _release_pyee!(st)
    end
end
