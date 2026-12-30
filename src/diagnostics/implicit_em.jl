# Actual represented constraints and complete signed work, not a conservation
# assertion inferred from the nonlinear tolerance.
function _implicit_em_finite_scalar(value::Rational{BigInt})
    denominator(value) > 0 || throw(ArgumentError("implicit EM exact report scalar must be finite"))
    return nothing
end
function _implicit_em_finite_scalar(value::Real)
    isfinite(value) || throw(ArgumentError("implicit EM report scalar must be finite"))
    return nothing
end
_implicit_em_finite_scalar(values::Tuple) = foreach(_implicit_em_finite_scalar, values)
function _implicit_em_finite_scalar(report::ImplicitEMSolveReport)
    for i = 1:fieldcount(typeof(report))
        _implicit_em_finite_scalar(getfield(report, i))
    end
    return nothing
end
function _implicit_em_validate_report(st::_AbstractImplicitEM{D,T}, r, time, step, h) where {D,T}
    r isa ImplicitEMSolveReport{T} && r.step == step && isequal(r.time, time) && isequal(r.dt, h) ||
        throw(ArgumentError("implicit EM report must match actual completed clock/history"))
    _implicit_em_finite_scalar(r)
    c = st.controls
    Q = _exact_rational
    r.initial_residual >= 0 &&
        r.tolerance >= 0 &&
        r.tolerance == _from_exact(T, Q(c.atol) + Q(c.rtol) * Q(r.initial_residual)) &&
        all(
            x -> 0 <= x <= r.tolerance,
            (r.velocity_residual, r.electric_residual, r.magnetic_residual),
        ) &&
        all(>=(one(T)), r.scales) ||
        throw(ArgumentError("implicit EM report residual/scale policy differs"))
    _implicit_pic_counters_valid(r, c, _implicit_em_dimension(st.g, 0)) ||
        throw(ArgumentError("implicit EM report counters differ from fixed solver policy"))
    # Exact physical gates below compare before conversion. Their report values
    # are rounded once; monotonic rounding permits that same rounded boundary.
    tolerance = _from_exact(T, Q(st.constraint_tolerances[1]) + Q(st.constraint_tolerances[2]))
    all(x -> 0 <= x <= tolerance, (r.continuity, r.gauss, r.magnetic_divergence)) &&
        all(>(0), r.constraint_scales) ||
        throw(ArgumentError("implicit EM report constraint metrics are invalid"))
    r.defects == (
        r.delta_kinetic - r.particle_work,
        r.particle_work - r.raw_work,
        r.raw_work - r.current_work,
        r.delta_field + r.current_work,
    ) && r.energy_change == r.delta_kinetic + r.delta_field == sum(r.defects) ||
        throw(ArgumentError("implicit EM complete signed work ledger is inconsistent"))
    return nothing
end
# Use the divergence just computed for these fields, before reusing the
# FFT scratch for any subsequent trial.
function _implicit_em_set_constraint_scales!(st::ImplicitEMPICStepper, fields, species)
    charges = _pic_collection_charges(st.g, zero(st.c), species)
    return _implicit_em_reference_scales!(st, fields, charges.scale)
end
function _implicit_em_charge_scale(st)
    divE = _implicit_pic_max(st, maximum(abs, st.work.divergence[1]))
    return max(st.work.charge_floor, _exact_rational(divE))
end
function _implicit_em_magnetic_scale(st, fields)
    magnetic = _implicit_pic_max(st, maximum(a -> maximum(abs, parent(a)), fields.B))
    return max(one(Rational{BigInt}), _exact_rational(magnetic) / minimum(_exact_rational, st.g.dx))
end
function _implicit_em_reference_scales!(st, fields, absolute_charge)
    w = st.work
    w.charge_floor = max(one(Rational{BigInt}), absolute_charge / prod(_exact_rational, st.g.dx))
    w.charge_scale = _implicit_em_charge_scale(st)
    w.divergence_scale = _implicit_em_magnetic_scale(st, fields)
    return w.charge_floor
end
# The derivative along d ignores any level independent of x_d. A large
# transverse wave can otherwise leak into div E or hide a weak longitudinal
# perturbation on an odd axis. Shift each nearly uniform line exactly and
# leave the physical samples intact for the force and signed work checks.
@inline _implicit_em_divergence_shift(lo::T, hi::T) where {T} =
    !iszero(hi) && hi - lo <= sqrt(eps(T)) * abs(hi)

function _implicit_em_divergence_input!(scratch, field::Array{T}, lo, hi) where {T}
    _implicit_em_divergence_shift(lo, hi) || return field
    @. scratch = field - hi
    return scratch
end

@inline _implicit_em_lines(field, ::Val{d}) where {d} =
    CartesianIndices(Base.setindex(size(field), 1, d))
@inline _implicit_em_line(field, I, ::Val{d}) where {d} =
    view(field, Base.setindex(Tuple(I), Colon(), d)...)

# With zero source and a constant value on every derivative line the
# projection is the identity. An FFT round trip can introduce a
# longitudinal field even if every input line is exact.
function _implicit_em_flat_lines(field, axis)
    for I in _implicit_em_lines(field, axis)
        line = _implicit_em_line(field, I, axis)
        all(==(first(line)), line) || return false
    end
    return true
end
_implicit_em_flat_vector(fields, D) = all(d -> _implicit_em_flat_lines(fields[d], Val(d)), 1:D)
_implicit_em_transverse_seed(fields, rho) =
    all(iszero, rho) && _implicit_em_flat_vector(fields, ndims(rho))

function _implicit_em_divergence_lines!(
    scratch,
    field,
    axis,
    bounds = nothing,
    j = 1,
    shift = _implicit_em_divergence_shift,
)
    input = field
    for (i, I) in enumerate(_implicit_em_lines(field, axis))
        lo, hi = if bounds === nothing
            extrema(_implicit_em_line(field, I, axis))
        else
            -bounds[1, i, j], bounds[2, i, j]
        end
        shift(lo, hi) || continue
        input === field && (input = copyto!(scratch, field))
        _implicit_em_line(input, I, axis) .-= hi
    end
    return input
end

function _implicit_em_divergence!(out, fields, g::FourierGrid{D}, scratch) where {D}
    reduced = ntuple(Val(D)) do d
        field = fields[d]
        D == 1 && return _implicit_em_divergence_input!(scratch[d], field, extrema(field)...)
        _implicit_em_divergence_lines!(scratch[d], field, Val(d))
    end
    return divergence!(out, reduced, g)
end

function _implicit_em_field_defects!(st::ImplicitEMPICStepper, fields, h)
    w = st.work
    continuity = !iszero(h)
    all(a -> all(isfinite, a), _implicit_em_field_arrays(fields)) ||
        throw(_ImplicitEMTrialError(:field_range))
    _implicit_em_divergence!(w.divergence[1], fields.E, st.g, w.curlE)
    _implicit_em_divergence!(w.divergence[2], fields.B, st.g, w.curlE)
    continuity && _implicit_em_divergence!(w.divergence[3], fields.J, st.g, w.curlE)
    all(a -> all(isfinite, a), continuity ? w.divergence : (w.divergence[1], w.divergence[2])) ||
        throw(_ImplicitEMTrialError(:constraint_range))
    return _implicit_em_constraint_defects(w, fields, fields.rho_n, h, continuity)
end

function _implicit_em_constraint_defects(w, fields, rho0, h, continuity)
    Q = _exact_rational
    # Select the largest magnitude and the largest two-sum difference
    # before converting to rationals.
    G = _exact_max_difference(w.divergence[1], fields.rho_np1)
    M = Q(maximum(abs, w.divergence[2]))
    C = zero(Rational{BigInt})
    if continuity
        interval = Q(h)
        filtered, rounded = _boris_accuracy_mode(), zero(h)
        for I in eachindex(rho0)
            before, after, rate = rho0[I], fields.rho_np1[I], w.divergence[3][I]
            before == after && iszero(rate) && continue
            # A lossless density difference lets one FMA round the whole
            # residual. Rounding preserves order, so a smaller rounded row
            # cannot win. Keep ties, overflows and inexact differences exact.
            if filtered
                delta, tail = _eft_two_sum(after, -before)
                if isfinite(delta) && iszero(tail)
                    value = abs(fma(h, rate, delta))
                    value < rounded && continue
                    rounded = value
                end
            end
            C = max(C, abs(Q(after) - Q(before) + interval * Q(rate)))
        end
    end
    return C, G, M
end

function _implicit_em_gate(::Type{T}, tolerances, defects, scales) where {T}
    C, G, M = defects
    charge, magnetic = scales
    exact = (C / charge, G / charge, M / magnetic)
    tolerance = _exact_rational(tolerances[1]) + _exact_rational(tolerances[2])
    all(x -> x <= tolerance, exact) || throw(_ImplicitEMTrialError(:constraint_tolerance))
    values = map(x -> _from_exact(T, x), exact)
    all(isfinite, values) || throw(_ImplicitEMTrialError(:constraint_range))
    return values
end

# Keep the opening scales for the interval report. A field can shrink in a
# step, so diagnostics and restart can impose a tighter gate on its endpoint.
# The floors and defects are global, even on pencils. Only reduce a new field
# maximum when the floor alone cannot certify its constraint.
function _implicit_em_endpoint_gate(st::_AbstractImplicitEM{D,T}, defects) where {D,T}
    w = st.work
    scales = (w.charge_scale, w.divergence_scale)
    values = _implicit_em_gate(T, st.constraint_tolerances, defects, scales)
    _, gauss, magnetic = defects
    tolerance = sum(_exact_rational, st.constraint_tolerances)
    if w.charge_scale > w.charge_floor && gauss > tolerance * w.charge_floor
        gauss <= tolerance * _implicit_em_charge_scale(st) ||
            throw(_ImplicitEMTrialError(:constraint_tolerance))
    end
    if magnetic > tolerance
        magnetic <= tolerance * _implicit_em_magnetic_scale(st, w.endpoint) ||
            throw(_ImplicitEMTrialError(:constraint_tolerance))
    end
    return values
end
function _implicit_em_initial_constraints!(st::ImplicitEMPICStepper, fields, species)
    defects = _implicit_em_field_defects!(st, fields, zero(st.c))
    _implicit_em_set_constraint_scales!(st, fields, species)
    scales = (st.work.charge_scale, st.work.divergence_scale)
    return _implicit_em_gate(typeof(st.c), st.constraint_tolerances, defects, scales)
end

# Periodic records without an opening particle snapshot still determine
# the opening momentum and (for classical motion) the opening energy.
# Charge-only markers stay at rest and cannot carry any of that momentum.
function _implicit_em_mobile_mass(species, mobile = nothing)
    mass = zero(Rational{BigInt})
    for (s, ps) in enumerate(species)
        mobile === nothing || mobile[s] || continue
        mass += _exact_rational(ps.m) * _exact_float_sum(ps.weight)
    end
    return mass
end

function _implicit_em_particle_moments(species, mobile = nothing)
    mass = _implicit_em_mobile_mass(species, mobile)
    return (mass, _kinetic_energy_rational(species), _momentum_rational(species)...)
end

function _implicit_em_check_opening_moments(report, totals)
    mass, closing = totals[1], totals[2]
    kinetic = closing - report.delta_kinetic
    # Weighted Cauchy-Schwarz gives |P|^2 <= 2 M K.
    _implicit_em_check_opening_moments(report, mass, kinetic, 2mass * kinetic, totals[3:5])
end

function _implicit_em_check_opening_moments(report, mass, kinetic_min, p2_max, closing)
    scale = _exact_rational(report.scales[1])
    opening = map(-, closing, report.momentum_change)
    0 <= 2kinetic_min <= 3mass * scale^2 &&
        all(p -> abs(p) <= mass * scale, opening) &&
        sum(abs2, opening) <= p2_max ||
        throw(ArgumentError("implicit EM opening kinetic energy and momentum are inconsistent"))
    return nothing
end

# A periodic record without opening fields still fixes their total energy.
# Each of E and B has 3N components. A scale above one is the exact peak
# of at least one component and hence supplies a lower bound as well.
function _implicit_em_check_opening_field(st, report, closing)
    Q = _exact_rational
    e2 = Q(report.scales[2])^2
    b2 = Q(report.scales[3])^2
    c2 = Q(st.c)^2
    volume = prod(Q, st.g.dx)
    required_b2 = b2 > 1 ? b2 : zero(b2)
    if report isa ImplicitEMSolveReport
        # The spectral divergence scale also constrains subunit B.
        divergence = report.constraint_scales[2]
        b2 = min(b2, (divergence * minimum(Q, st.g.dx))^2)
        divergence > 1 && (required_b2 = b2)
    end
    lower = (e2 > 1 ? e2 : zero(e2)) + c2 * required_b2
    upper = (e2 + c2 * b2) * 3 * prod(st.g.n)
    twice = 2 * (closing - report.delta_field)
    volume * lower <= twice <= volume * upper ||
        throw(ArgumentError("implicit EM opening field energy is inconsistent with its scales"))
    return twice
end

# Work W = h <Emid,J> determines <2Emid - E1,J>. Cauchy-Schwarz
# bounds that projection even when the file has no opening fields.
function _implicit_em_check_current(h, work, projection, norm2, limit)
    value = 2work - h * projection
    margin = h^2 * norm2 * limit - value^2
    margin >= 0 || throw(ArgumentError("implicit EM current differs from the reported grid work"))
    return value, margin
end

function _implicit_em_field_moments(st, fields)
    Q = _exact_rational
    volume = prod(Q, st.g.dx)
    E, B = map(parent, fields.E), map(parent, fields.B)
    closing = _field_energy_rational(E, B, Q(st.c)^2, st.g.dx)
    function pair(J)
        norm2 = volume * _field_square_sum_exact(J)
        projection = iszero(norm2) ? zero(norm2) : volume * _exact_array_dot(E, J)
        return projection, norm2
    end
    J, raw = map(parent, fields.J), map(parent, fields.Jraw)
    current = pair(J)
    raw == J && return (closing, current..., current..., current[2])
    uncorrected = pair(raw)
    overlap = volume * _exact_array_dot(J, raw)
    return (closing, current..., uncorrected..., overlap)
end

function _implicit_em_check_field_history(st, report, totals)
    closing, projection, norm2, raw_projection, raw_norm2, overlap = totals
    opening2 = _implicit_em_check_opening_field(st, report, closing)
    if iszero(opening2) && iszero(closing)
        # The positive energy weights force both fields to be identically
        # zero at both endpoints. No midpoint rounding or gather error
        # can then contribute to any of the three electric work sums.
        iszero(report.particle_work) && iszero(report.raw_work) && iszero(report.current_work) ||
            throw(ArgumentError("implicit EM electric work on zero endpoint fields"))
        if iszero(report.newton_iterations)
            # The raw trial is the opening vector. Both the Boris kick
            # and the Faraday row vanish, even with a nonzero current.
            iszero(report.velocity_residual) && iszero(report.magnetic_residual) ||
                throw(ArgumentError("implicit EM velocity or Faraday defect on zero fields"))
        end
        return closing
    end
    # The spectral mean rounds once. Per component the resulting error
    # in 2Emid is at most eps(T) * max(1, |E0|, |E1|), also for underflow.
    # Use ||a+b||² <= 2(||a||² + ||b||²) for E0 plus that error.
    Q = _exact_rational
    volume = prod(Q, st.g.dx)
    error2 = Q(eps(typeof(st.c)))^2 * (volume * 3 * prod(st.g.n) + opening2 + 2closing)
    limit = 2 * (opening2 + error2)
    h = Q(report.dt)
    x, margin = _implicit_em_check_current(h, report.current_work, projection, norm2, limit)
    y, raw_margin = _implicit_em_check_current(h, report.raw_work, raw_projection, raw_norm2, limit)
    # Both works use the same rounded midpoint. Cauchy-Schwarz must hold
    # for every linear combination of J and Jraw. The two margins are the
    # diagonal entries of that quadratic form. Check its determinant too,
    # without dividing by a norm that may vanish.
    (h^2 * limit * overlap - x * y)^2 <= margin * raw_margin || throw(
        ArgumentError(
            "implicit EM current differs from the reported grid work at a common midpoint",
        ),
    )
    return closing
end

function _implicit_em_history_gate(st, report, defects, charge_floor, opening)
    if iszero(report.newton_iterations)
        iszero(report.delta_kinetic) && all(iszero, report.momentum_change) ||
            throw(ArgumentError("implicit EM particle moments changed without a Newton update"))
    end
    Q = _exact_rational
    tolerance = sum(Q, st.constraint_tolerances)
    # The particle charge floor is unchanged over the interval. A higher
    # scale S must equal max|div E_n|. The opening Gauss gate then gives
    # S <= max|rho_n| + tolerance*S, even though E_n is no longer stored.
    charge, magnetic = report.constraint_scales
    charge >= charge_floor && (charge == charge_floor || (1 - tolerance) * charge <= Q(opening)) ||
        throw(ArgumentError("implicit EM opening charge scale differs"))
    # max(1, max|B_n|) determines the opening divergence scale exactly
    # unless the field maximum was below one.
    limit = max(one(magnetic), Q(report.scales[3]) / minimum(Q, st.g.dx))
    1 <= magnetic <= limit && (report.scales[3] == 1 || magnetic == limit) ||
        throw(ArgumentError("implicit EM opening magnetic scale differs"))
    return _implicit_em_gate(
        typeof(st.c),
        st.constraint_tolerances,
        defects,
        report.constraint_scales,
    )
end

# Live and restored boundaries must both satisfy the completed interval
# before the opening density is replaced by the next step's source.
function _implicit_em_boundary_constraints!(
    st::ImplicitEMPICStepper{D,T},
    fields,
    species,
    report;
    checkpoint = false,
) where {D,T}
    w = st.work
    defects = _implicit_em_field_defects!(st, fields, report === nothing ? zero(T) : report.dt)
    floor = _implicit_em_set_constraint_scales!(st, fields, species)
    density = w.midpoint.rho_np1
    _implicit_em_charge!(density, st, species)
    mismatch = _exact_max_difference(density, fields.rho_np1)
    if mismatch / w.charge_scale > sum(_exact_rational, st.constraint_tolerances)
        checkpoint && throw(
            ArgumentError("implicit EM checkpoint endpoint charge differs from its particles"),
        )
        throw(ArgumentError("implicit EM cached charge differs from current particles"))
    end
    if report !== nothing
        _implicit_em_history_gate(st, report, defects, floor, maximum(abs, fields.rho_n))
        _implicit_em_check_opening_moments(report, _implicit_em_particle_moments(species, w.mobile))
    end
    # The next solve uses the redeposited charge. Gate both forms when
    # they differ by an admitted rounding error.
    scales = (w.charge_scale, w.divergence_scale)
    _, gauss, magnetic = defects
    if !iszero(mismatch)
        _implicit_em_gate(T, st.constraint_tolerances, (zero(gauss), gauss, magnetic), scales)
        gauss = _exact_max_difference(w.divergence[1], density)
    end
    constraints =
        _implicit_em_gate(T, st.constraint_tolerances, (zero(gauss), gauss, magnetic), scales)
    energy = if report !== nothing
        _implicit_em_check_field_history(st, report, _implicit_em_field_moments(st, fields))
    end
    return constraints, energy
end
function _implicit_em_ready_constraints!(st::ImplicitEMPICStepper)
    w = st.work
    result = _implicit_em_boundary_constraints!(st, w.old, w.old_species, st.last_report)
    copyto!(w.old.rho_n, w.midpoint.rho_np1)
    return result
end
_implicit_em_trial_defects!(st::ImplicitEMPICStepper) =
    _implicit_em_field_defects!(st, st.work.endpoint, st.work.h)
function _implicit_em_report(st::ImplicitEMPICStepper{D,T}, time::T, step::Int) where {D,T}
    defects = _implicit_em_trial_defects!(st)
    constraints = _implicit_em_endpoint_gate(st, defects)
    return _implicit_em_finish_report(st, time, step, constraints, _implicit_em_work(st))
end

function _implicit_em_work(st::_AbstractImplicitEM)
    w, Q = st.work, _exact_rational
    DK = _kinetic_energy_rational(w.endpoint_species) - _kinetic_energy_rational(w.old_species)
    DU =
        _field_energy_rational(w.endpoint.E, w.endpoint.B, Q(st.c)^2, st.g.dx) -
        _field_energy_rational(w.old.E, w.old.B, Q(st.c)^2, st.g.dx)
    Wp = zero(Rational{BigInt})
    offset = 0
    for (s, (old, endpoint)) in enumerate(zip(w.old_species, w.endpoint_species))
        w.mobile[s] || continue
        work = _ExactTripleSum()
        for p in eachindex(old.weight), c = 1:3
            force = w.Ep[c][offset+p]
            _add_product!(work, old.weight[p], old.v[c][p], force)
            _add_product!(work, old.weight[p], endpoint.v[c][p], force)
        end
        Wp += Q(w.h) * Q(old.q) * _exact_rational(work) / 2
        offset += nparticles(old)
    end
    volume = prod(Q, st.g.dx)
    Wraw = Q(w.h) * volume * _exact_array_dot(w.midpoint.E, w.endpoint.Jraw)
    W = Q(w.h) * volume * _exact_array_dot(w.midpoint.E, w.endpoint.J)
    p0, p1 = _momentum_rational(w.old_species), _momentum_rational(w.endpoint_species)
    return DK, DU, Wp, Wraw, W, ntuple(c -> p1[c] - p0[c], 3)
end

function _implicit_em_finish_report(st::_AbstractImplicitEM, time, step, constraints, work)
    w = st.work
    DK, DU, Wp, Wraw, W, momentum = work
    r = ImplicitEMSolveReport(
        step,
        time,
        w.h,
        w.initial_residual,
        w.tolerance,
        w.velocity_residual,
        w.electric_residual,
        w.magnetic_residual,
        (w.velocity_scale, w.electric_scale, w.magnetic_scale),
        w.newton_iterations,
        w.linear_iterations,
        w.residual_evaluations,
        w.backtracks,
        constraints...,
        (w.charge_scale, w.divergence_scale),
        DK,
        DU,
        Wp,
        Wraw,
        W,
        (DK - Wp, Wp - Wraw, Wraw - W, DU + W),
        DK + DU,
        momentum,
    )
    _implicit_em_validate_report(st, r, time, step, w.h)
    return r
end

"""
    implicit_em_diagnostics(st, species=st.owners)

Synchronous physical K/U/H and momentum, actual represented constraints and the
last detached solve/work report. The signed energy defect uses complete exact
endpoint reservoirs; continuity-correction work is distinct from solver error.
Rounded diagnostic overflow remains visible. This is not an energy theorem.
"""
function implicit_em_diagnostics(st::ImplicitEMPICStepper{D,T}, species = st.owners) where {D,T}
    _acquire_implicit_em!(st)
    try
        _implicit_em_binding(st, species)
        _implicit_em_boundary(st)
        _implicit_em_stage!(st, species, zero(T))
        constraints, energy = _implicit_em_ready_constraints!(st)
        K = _kinetic_energy_rational(species)
        U =
            energy === nothing ?
            _field_energy_rational(st.fields.E, st.fields.B, _exact_rational(st.c)^2, st.g.dx) :
            energy
        result = (
            kinetic = _from_exact(T, K),
            field = _from_exact(T, U),
            total = _from_exact(T, K + U),
            momentum = map(p -> _from_exact(T, p), _momentum_rational(species)),
            particle_charge = _pic_collection_charges(st.g, zero(T), species).particle,
            gauss = constraints[2],
            magnetic_divergence = constraints[3],
            velocity_time_offset = zero(T),
            magnetic_time_offset = zero(T),
            current_time_offset = st.step[] == 0 ? zero(T) : -st.last_dt[] / 2,
            last_report = deepcopy(st.last_report),
        )
        return all(st.work.mobile) ? result : merge(result, (mobile = Tuple(st.work.mobile),))
    finally
        st.busy = false
    end
end
