# Exactly three synchronous PIC families share the existing bounded nonlinear
# algorithm. Physics residuals, scales, trial-domain errors and reports stay in
# their owning models; this is not a public solver callback interface.
_implicit_pic_residual!(out, st::ImplicitHybridStepper, z) = _implicit_hybrid_residual!(out, st, z)
_implicit_pic_final_residual!(out, st, z) = _implicit_pic_residual!(out, st, z)
_implicit_pic_failure(st::ImplicitHybridStepper, reason, cause = nothing) =
    _implicit_hybrid_failure(st, reason, cause)
_implicit_pic_trial(::ImplicitHybridStepper, reason) = _ImplicitHybridTrialError(reason)
_implicit_pic_trial_error(::ImplicitHybridStepper, err) = err isa _ImplicitHybridTrialError
_implicit_pic_scale(st::ImplicitHybridStepper, i, nv) =
    i <= nv ? st.work.velocity_scale :
    (st.model.closure isa _ImplicitHybridIndependentPressure && i > nv + 3length(st.work.old.n)) ?
    st.work.pressure_scale : st.work.magnetic_scale
_implicit_pic_set_metrics!(st::ImplicitHybridStepper, metrics) =
    _implicit_hybrid_set_metrics!(st, metrics)

function _implicit_pic_set_metrics!(st::Union{_AbstractImplicitEM,ImplicitYeeEMPICStepper}, metrics)
    metrics isa Tuple{Any,Any,Any} || throw(
        DimensionMismatch("implicit EMPIC requires particle, electric and magnetic residuals"),
    )
    velocity, electric, magnetic = metrics
    st.work.velocity_residual = velocity
    st.work.electric_residual = electric
    st.work.magnetic_residual = magnetic
    return max(velocity, electric, magnetic)
end

# A partitioned solve needs one decision even when all local directions or
# updates on a rank vanish. Serial methods reduce to the original predicates.
_implicit_pic_all(st, ok) = ok
_implicit_pic_any(st, changed) = changed
_implicit_pic_max(st, value) = value

function _implicit_pic_probe_length(A, p::Vector{T}, resolve_velocity, correction) where {T}
    st, w = A.state, A.state.work
    _implicit_pic_all(st, all(isfinite, p)) ||
        throw(_implicit_pic_failure(st, :nonfinite_jv_direction))
    _implicit_pic_all(st, all(iszero, p)) && return zero(T)
    pnorm = _gmres_norm(A, p)
    isfinite(pnorm) || throw(_implicit_pic_failure(st, :jv_scale))
    nv = 3length(w.Ep[1])
    zscale = one(T)
    for i in eachindex(w.z)
        scale = _implicit_pic_scale(st, i, nv)
        zscale = max(zscale, abs(w.z[i] / scale))
    end
    peak = largest = zero(T)
    if resolve_velocity || (correction && st isa _AbstractImplicitEM)
        velocity = maximum(abs, view(p, 1:nv); init = zero(T))
        field = maximum(abs, view(p, (nv+1):length(p)); init = zero(T))
        zscale, peak, largest = _implicit_pic_max(st, (zscale, velocity, max(velocity, field)))
    else
        zscale = _implicit_pic_max(st, zscale)
    end
    Q = _exact_rational
    epsilon = _from_exact(T, Q(sqrt(eps(T))) * Q(zscale) / Q(pnorm))
    isfinite(epsilon) && epsilon > zero(T) || throw(_implicit_pic_failure(st, :jv_scale))
    if !iszero(peak)
        fraction = sqrt(sqrt(eps(T)))
        # At a CIC knot the length of the probe changes the rounded
        # midpoint velocity and its deposited charge. Probe the actual
        # correction when it moves a velocity beyond tolerance or
        # retries a Boris kick. Bound the largest scaled displacement
        # between eps^(3/4) and eps^(1/4) times the iterate scale.
        if (resolve_velocity || peak > w.tolerance) &&
           sqrt(eps(T)) * fraction * zscale <= largest <= fraction * zscale
            epsilon = one(T)
        elseif resolve_velocity
            # Aim for a square-root-epsilon change of a scaled
            # velocity. Cap the whole probe at a fourth root of
            # epsilon times the iterate scale, as before.
            needed = sqrt(eps(T)) / peak
            epsilon = max(epsilon, min(needed, epsilon / fraction, floatmax(T)))
        end
    end
    return epsilon
end

function _implicit_pic_quotients!(out, st, probe, epsilon, nearest)
    valid = true
    for i in eachindex(out)
        value = _implicit_pic_quotient(probe[i], st.work.residual[i], epsilon, nearest)
        valid &= isfinite(value)
        out[i] = value
    end
    _implicit_pic_all(st, valid) || throw(_implicit_pic_failure(st, :jv_action_range))
    return out
end

function _implicit_pic_jv!(
    out::Vector{T},
    A::_ImplicitHybridJacobian,
    p::Vector{T},
    resolve_velocity = false,
    correction = false,
) where {T}
    st, w = A.state, A.state.work
    epsilon = _implicit_pic_probe_length(A, p, resolve_velocity, correction)
    iszero(epsilon) && return fill!(out, zero(T))
    nearest = _boris_accuracy_mode()
    cause = nothing
    for _ = 0:st.controls.max_jv_shrink
        changed, valid = false, true
        try
            for i in eachindex(w.z)
                value = _implicit_pic_shifted(w.z[i], epsilon, A.scale[i], p[i], nearest)
                valid &= isfinite(value)
                changed |= value != w.z[i]
                w.probe[i] = value
            end
            _implicit_pic_all(st, valid) || throw(_implicit_pic_trial(st, :probe_range))
            _implicit_pic_any(st, changed) || throw(_implicit_pic_failure(st, :unresolved_jv))
            # A failed linear solve reports its last completed probe.
            metrics = _implicit_pic_residual!(w.probe_residual, st, w.probe)
            _implicit_pic_set_metrics!(st, metrics)
            return _implicit_pic_quotients!(out, st, w.probe_residual, epsilon, nearest)
        catch err
            _implicit_pic_trial_error(st, err) || rethrow()
            cause = CapturedException(err, catch_backtrace())
        end
        epsilon /= 2
    end
    throw(_implicit_pic_failure(st, :jv_domain, cause))
end

# Each of these values is rounded once from its exact formula.
@inline function _implicit_pic_shifted(z::T, step::T, scale::T, direction::T, nearest) where {T}
    return _round_once(T, nearest) do number
        number(z) + number(step) * number(scale) * number(direction)
    end
end
@inline function _implicit_pic_quotient(a::T, b::T, scale::T, nearest) where {T}
    return _round_once(number -> (number(a) - number(b)) / number(scale), T, nearest)
end
# The defect of `after = before + step * rate`.
@inline function _implicit_pic_defect(
    after::T,
    before::T,
    step::T,
    rate::T,
    scale::T,
    nearest,
) where {T}
    return _round_once(T, nearest) do number
        (number(after) - number(before) - number(step) * number(rate)) / number(scale)
    end
end

# `previous` is the preconditioner of the last Newton iteration of this step, or `I`.
_implicit_pic_right_preconditioner(st, previous = I) = I
_implicit_pic_refresh_preconditioner(st) = false
_implicit_pic_refresh_preconditioner(st::ImplicitHybridStepper) =
    _implicit_hybrid_preconditioned(st.work)

# Every linear solution leaves a part of the residual. The first one may leave a quarter. A later
# one leaves the part by which the last linearization missed the residual, because a better
# solution of a worse model gains nothing (Eisenstat and Walker, SIAM J. Sci. Comput. 17, 16
# (1996), choice 1). The quotients carry half of the digits, and half of those are left for the
# condition of the matrix. No solution has to be better than the tolerance of the step.
const _IMPLICIT_PIC_LARGEST_REST = 1 // 4
_implicit_pic_rest(missed::T) where {T} =
    clamp(missed, sqrt(sqrt(eps(T))), T(_IMPLICIT_PIC_LARGEST_REST))
_implicit_pic_linear_target(rest::T, size::T, tolerance::T) where {T} =
    min(max(rest * size, tolerance / 2), T(_IMPLICIT_PIC_LARGEST_REST) * size)

# All three families add one macro interval to a zero-based clock, even
# when particles are subcycled. Matching the report alone cannot establish
# that any strictly earlier represented time could have produced this one.
function _implicit_pic_check_clock(time, step, h)
    _resolved_step_clock_interval(time, step, h) ||
        throw(ArgumentError("implicit PIC clock cannot follow from the last interval"))
    return nothing
end

# The replay of a completed interval can check the work of a solve without
# repeating its iterations. Count only the accepted solve, including when Yee
# restarted the whole attempt in exact arithmetic. Use wide products because
# both the limits and the saved counters may be as large as typemax(Int).
function _implicit_pic_counters_valid(report, controls, field_rows)
    updates = BigInt(report.newton_iterations)
    linear = BigInt(report.linear_iterations)
    0 <= updates <= controls.max_newton &&
        updates <= linear <= updates * controls.max_linear &&
        0 <= report.backtracks <= updates * controls.max_backtrack || return false
    if iszero(updates)
        return report.initial_residual <= report.tolerance && report.residual_evaluations == 2
    end
    report.initial_residual > report.tolerance > 0 || return false
    # Every nonzero Arnoldi direction needs a probe. A zero preconditioned
    # direction skips the probe but causes immediate breakdown, at most once
    # per Newton update. A successful update still needs a nonzero direction,
    # a fresh action on the correction and an accepted trial. Rejected line
    # trials can fail their range check before evaluating the residual.
    least = 2 + 2updates + max(updates, linear - updates)
    # A restart requires a full pass and remaining iterations. Its residual
    # can be exactly zero, ending the solve without another Arnoldi iteration.
    # The field rows give a lower bound on the pass length even on restore
    # into a stepper with a different number of particles.
    pass = min(controls.memory, field_rows)
    restarts = min(linear ÷ pass, updates * ((controls.max_linear - 1) ÷ pass))
    # Each action may shrink its probe, and each line trial costs at most one call.
    probes = (linear + restarts + updates) * (1 + BigInt(controls.max_jv_shrink))
    most = 2 + probes + updates + report.backtracks
    return least <= report.residual_evaluations <= most
end

function _implicit_pic_linear_residual!(st, A, delta, resolve_velocity = false)
    w = st.work
    _implicit_pic_all(st, all(isfinite, delta)) ||
        throw(_implicit_pic_failure(st, :nonfinite_linear_solution))
    _implicit_pic_jv!(w.action, A, delta, resolve_velocity, true)
    return _implicit_pic_action_norm!(A)
end
function _implicit_pic_action_norm!(A)
    w = A.state.work
    for i in eachindex(w.action)
        w.action[i] += w.residual[i]
    end
    return _gmres_norm(A, w.action)
end

# Krylov vectors on opposite sides of a CIC node can sample different
# slopes. At fixed velocities the field rows have the vacuum Jacobian.
# If that correction still fails, take the current Boris kick as the
# velocity update, then correct the fields once more if necessary.
# Each refinement spends one linear iteration and probes the full action.
function _implicit_em_refine!(st, A, N, delta, nv, start, residual, limit)
    w = st.work
    for pass = 1:3
        isfinite(residual) && residual > limit || break
        w.linear_iterations - start < st.controls.max_linear || break
        if pass == 2
            _implicit_pic_any(st, !all(iszero, view(w.rhs, 1:nv))) || break
            copyto!(delta, 1, w.rhs, 1, nv)
        else
            _implicit_pic_any(st, !all(iszero, delta)) || break
            mul!(w.trial, N, w.action)
            for i = (nv+1):length(delta)
                delta[i] -= w.trial[i]
            end
        end
        _implicit_hybrid_linear_tick!(st)
        residual = _implicit_pic_linear_residual!(st, A, delta, pass >= 2)
    end
    if isfinite(residual) &&
       residual > limit &&
       w.linear_iterations - start < st.controls.max_linear
        fixed = _implicit_em_fixed_velocity!(st, A, N, delta, nv, limit)
        fixed === nothing || return fixed
    end
    return residual
end

# Even a one-ulp velocity change can move the deposited charge by more
# than the field residual. If the particle rows already pass, try a
# vacuum update at fixed velocities before rejecting a linear solve
# or halving a rejected full step. The full coupled probe still has
# to satisfy the original linear bound.
function _implicit_em_fixed_velocity!(st, A, N, delta, nv, limit)
    w = st.work
    _implicit_pic_all(st, all(x -> abs(x) <= w.tolerance, view(w.residual, 1:nv))) || return
    _implicit_pic_any(st, !all(iszero, view(delta, 1:nv))) || return
    mul!(w.trial, N, w.rhs)
    fill!(view(w.trial, 1:nv), zero(eltype(delta)))
    _implicit_pic_any(st, !all(iszero, w.trial)) || return
    _implicit_hybrid_linear_tick!(st)
    residual = _implicit_pic_linear_residual!(st, A, w.trial)
    isfinite(residual) && residual <= limit || return
    copyto!(delta, w.trial)
    return residual
end

# Compare the represented trial defect with the defect of leaving the
# streaming velocity fixed. This includes a reversed impulse, a missed
# one and an overshoot at least as large as the entire impulse.
function _implicit_em_missed_response(w, trial, residual, retry = false)
    i = 0
    for (s, ps) in enumerate(w.old_species)
        w.mobile[s] || continue
        for component in ps.v, v in component
            i += 1
            iszero(v) && continue
            t = trial[i]
            goal = fma(-w.velocity_scale, residual[i], t)
            if goal == v
                # Both native half kicks can round away even when the full
                # impulse is representable. Retry a moving line trial with
                # the once-rounded kick. That proposal may itself move.
                retry && t != v && return true
            elseif abs(t - goal) >= abs(v - goal)
                return true
            end
        end
    end
    return false
end

# For this proposal only, round the full kick once to avoid doubling a
# half-kick rounding error. Keep the native direction if the two disagree.
# The residual and all gates still use the original CPU Boris policy.
function _implicit_em_target!(u, w)
    offset = i = 0
    for (s, ps) in enumerate(w.old_species)
        w.mobile[s] || continue
        n = nparticles(ps)
        factor = _validated_boris_factor(ps)
        qm = _bounded(ps.q) / _bounded(ps.m)
        for j in eachindex(ps.weight)
            v = map(a -> a[j], ps.v)
            e = map(a -> a[j+offset], w.Ep)
            b = map(a -> a[j+offset], w.Bp)
            kicked = _boris_certified_kick(v, map(_bounded, e), map(_bounded, b), qm, _bounded(w.h))
            if kicked === nothing
                kicked = _boris_kick_repair(v, v..., e..., b..., factor, w.h)
            end
            for d = 1:3
                k = i + (d - 1) * n + j
                native = fma(-w.velocity_scale, w.trial_residual[k], w.trial[k])
                u[k] = if native < v[d] <= kicked[d] || kicked[d] <= v[d] < native
                    native
                else
                    kicked[d]
                end
            end
        end
        offset += n
        i += 3n
    end
end

# With fixed velocities the axial current is independent of the fields.
# If even the nearest representable Ampere target fails, further field
# updates at those velocities cannot succeed.
function _implicit_em_axial_blocked(st, nearest)
    w = st.work
    j = w.endpoint.J[1]
    return any(eachindex(j)) do i
        opening = w.old.E[1][i]
        target = fma(-w.h, j[i], opening)
        isfinite(target) || return false
        defect = _implicit_em_ampere_defect(
            target,
            opening,
            zero(w.h),
            j[i],
            w.h,
            st.c,
            w.electric_scale,
            nearest,
            false,
            w.tolerance,
        )
        return abs(defect) > w.tolerance
    end
end

function _implicit_em_axial_direction!(st, A, delta, nearest, negative_mean, rounded)
    w = st.work
    # The shift is less than half the resolved kick and cannot reverse it.
    spacing = eps(w.velocity_scale)
    i = 0
    changed = false
    for (s, ps) in enumerate(w.old_species)
        w.mobile[s] || continue
        shift = signbit(ps.q) == negative_mean ? -spacing : spacing
        for marker in eachindex(ps.weight)
            i += 1
            t = w.trial[i]
            if !iszero(ps.weight[marker]) && !iszero(w.z[i]) && abs(t - w.z[i]) > 2spacing
                target = if rounded === nothing
                    t + shift
                else
                    # The neighboring value of the full kick avoids carrying
                    # both half-kick errors into the alternate direction.
                    neighbor = signbit(shift) ? nextfloat(rounded[i]) : prevfloat(rounded[i])
                    gap = neighbor - t
                    abs(gap) <= spacing && signbit(gap) != signbit(shift) ? neighbor : t
                end
                isfinite(target) || return false
                delta[i] = _implicit_pic_quotient(target, w.z[i], A.scale[i], nearest)
                changed |= target != t
            end
        end
        i += 2nparticles(ps)
    end
    return changed
end

# For h = m*2^b, m odd, the possible E+hJ in these binades are
# multiples of min(eps(E), 2^b*eps(J)). For Float32 inputs both this
# spacing and the full tolerance product fit exactly in Float64.
# This check prunes only the optional one-spacing search.
function _implicit_em_axial_binades(w)
    _, exponent = _dyadic_parts(w.h)
    bound = Float64(w.electric_scale) * Float64(w.tolerance)
    for i in eachindex(w.endpoint.J[1])
        e = Float64(eps(w.endpoint.E[1][i]))
        d = min(e, ldexp(Float64(eps(w.endpoint.J[1][i])), exponent))
        abs(rem(Float64(w.old.E[1][i]), d, RoundNearest)) > bound && return false
    end
    return true
end

# The nearest raw axial field can pass while its projection misses.
# The current fixes the raw targets, and their mean is the only raw
# mode retained by the Float32 longitudinal projection. Forecast the
# projected miss to try a beam shift before the next Newton update.
# This estimate only selects a proposal. The solve checks both rows.
function _implicit_em_axial_projection_miss(w)
    w.longitudinal === nothing && return false
    j, opening = w.endpoint.J[1], w.old.E[1]
    h = Float64(w.h)
    h * maximum(abs, j) >= 64.0 * w.electric_scale || return false
    center = sum(i -> Float64(fma(-w.h, j[i], opening[i])), eachindex(j)) / length(j)
    bound = Float64(w.electric_scale) * w.tolerance
    for i in eachindex(j)
        e = Float32(center + real(w.longitudinal.modes[i, 2]))
        abs(Float64(e) - opening[i] + h * j[i]) > bound && return true
    end
    return false
end

# Two equal-weight markers with opposite opening and predicted velocities
# can move together at the boundary of the one-spacing search. For a common
# displacement d from ±u, their combined kinetic change relative to the
# prediction is m*w*d². An independent shift would retain a term in u*d.
function _implicit_em_opposite_pair(ps, peak, native, offset, spacing)
    a = b = 0
    for p in eachindex(ps.weight)
        ps.weight[p] == peak || continue
        if iszero(a)
            a = p
        elseif iszero(b)
            b = p
        else
            return nothing
        end
    end
    iszero(b) && return nothing
    v, u = ps.v[1][a], native[offset+a]
    !iszero(v) && ps.v[1][b] == -v && native[offset+b] == -u || return nothing
    # At this magnitude subtracting the shifted and original predictions
    # is exact, so two rounded differences cannot conceal unequal shifts.
    abs(u) >= 2spacing && abs(u - v) == 2spacing || return nothing
    return (offset + a, offset + b)
end

# For two counterstreaming clouds a coherent shift can miss a change
# in the charge distribution that enters the nonuniform current.
# Try the two signs of motion independently at the highest weight in
# a population. A shift never exceeds one spacing of the velocity scale.
function _implicit_em_axial_beams!(
    st::ImplicitEMPICStepper{1},
    A,
    delta,
    nv,
    start,
    limit,
    nearest,
    opening = false,
)
    w = st.work
    T = eltype(delta)
    T === Float32 && !_implicit_em_axial_binades(w) && return
    u, f, native = w.solver.update, w.solver.w, w.solver.p
    spacing = eps(w.velocity_scale)
    try_native = false
    if opening
        # With no opening field use just the once-rounded kick. Shifting
        # it to reach another field binade is unnecessary at this stage.
        _implicit_em_target!(native, w)
        view(native, 1:nv) != view(w.trial, 1:nv) || return
        try_native = true
    else
        for i = 1:nv
            native[i] = fma(-w.velocity_scale, w.trial_residual[i], w.trial[i])
            try_native |= native[i] != w.trial[i]
        end
    end
    # A shift dv changes momentum by m*w*dv and the integrated raw
    # current by q*w*dv/2 before rounding the mean. Try the largest
    # |q/m| first to perturb the momentum least per unit current.
    preferred = (s = 0, offset = 0, charge = zero(T), mass = one(T))
    offset = 0
    for (s, ps) in enumerate(w.old_species)
        w.mobile[s] || continue
        charge = abs(ps.q)
        if !iszero(charge) &&
           _quotient_less(preferred.charge, preferred.mass, charge, ps.m) &&
           any(!iszero, ps.weight)
            preferred = (s = s, offset = offset, charge = charge, mass = ps.m)
        end
        offset += 3nparticles(ps)
    end
    iszero(preferred.s) && return
    offset = probes = 0
    for pass = 0:length(w.old_species)
        s = iszero(pass) ? preferred.s : pass
        w.mobile[s] || continue
        ps = w.old_species[s]
        k = iszero(pass) ? preferred.offset : offset
        iszero(pass) || (offset += 3nparticles(ps))
        (pass == preferred.s || iszero(ps.q)) && continue
        peak = maximum(ps.weight; init = zero(T))
        iszero(peak) && continue
        # Skip unresolved populations before copying the full state.
        active =
            try_native || any(eachindex(ps.weight)) do p
                old = ps.v[1][p]
                ps.weight[p] == peak && !iszero(old) && abs(native[k+p] - old) > 2spacing
            end
        # Keep the independent shifts for resolved streams. At exactly
        # two spacings only an equal displacement of a balanced pair is tried.
        pair =
            !active && T === Float32 ? _implicit_em_opposite_pair(ps, peak, native, k, spacing) :
            nothing
        active || pair !== nothing || continue
        # Equal shifts first. Opposite streams of equal weight and speed
        # then cancel the leading change in kinetic energy.
        directions = ((0, 0), (1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
        for (left, right) in directions
            opening && !try_native && return
            pair !== nothing && left != right && continue
            st.controls.max_linear - (w.linear_iterations - start) >= 3 || return
            probes < 16 || return
            if left == right == 0
                try_native || continue
                try_native = false
            end
            copyto!(u, w.trial)
            copyto!(u, 1, native, 1, nv)
            forward = backward = false
            for p in eachindex(ps.weight)
                ps.weight[p] == peak || continue
                i = k + p
                old, t = ps.v[1][p], native[i]
                pair !== nothing || (!iszero(old) && abs(t - old) > 2spacing) || continue
                target = t + (old > 0 ? right : left) * spacing
                isfinite(target) && 0 < abs(target - t) <= spacing || continue
                mean = _implicit_pic_mean_value(old, target)
                mean != _implicit_pic_mean_value(old, t) || continue
                # A smaller endpoint displacement can give the identical
                # represented mean and hence the same two source deposits.
                closer = target > t ? prevfloat(target) : nextfloat(target)
                if closer != t && _implicit_pic_mean_value(old, closer) == mean
                    target = closer
                end
                backward |= old < 0
                forward |= old > 0
                u[i] = target
            end
            (backward == !iszero(left) && forward == !iszero(right)) || continue
            # The velocity proposal, its field correction and the verified
            # directional derivative each spend a linear iteration.
            probes += 1
            for i in eachindex(u)
                delta[i] = _implicit_pic_quotient(u[i], w.z[i], A.scale[i], nearest)
                u[i] = _implicit_pic_shifted(w.z[i], one(T), A.scale[i], delta[i], nearest)
            end
            all(isfinite, u) && all(isfinite, delta) || continue
            if pair !== nothing
                a, b = pair
                u[a] - native[a] == u[b] - native[b] == left * spacing || continue
            end
            _implicit_hybrid_linear_tick!(st)
            _implicit_pic_residual!(f, st, u)
            _implicit_em_axial_blocked(st, nearest) && continue
            # Reconstruct the field direction at the new current and
            # verify the result of applying the scaled direction.
            for i in eachindex(w.endpoint.J[1])
                j = nv + i
                e = fma(-w.h, w.endpoint.J[1][i], w.old.E[1][i])
                delta[j] = _implicit_pic_quotient(e, w.z[j], A.scale[j], nearest)
                u[j] = _implicit_pic_shifted(w.z[j], one(T), A.scale[j], delta[j], nearest)
            end
            all(isfinite, u) && all(isfinite, delta) && u != w.z || continue
            _implicit_hybrid_linear_tick!(st)
            candidate = _implicit_pic_final_residual!(f, st, u)
            maximum(candidate) <= w.tolerance && candidate[1] <= eps(T) || continue
            _implicit_em_missed_response(w, u, f) && continue
            copyto!(w.endpoint.rho_n, w.old.rho_n)
            _implicit_em_endpoint_gate(st, _implicit_em_trial_defects!(st))
            _implicit_hybrid_linear_tick!(st)
            residual = _implicit_pic_linear_residual!(st, A, delta)
            residual <= limit || continue
            copyto!(w.trial, u)
            copyto!(w.trial_residual, f)
            return candidate
        end
    end
    return nothing
end

# A full Armijo trial can pass on the raw fields and miss after projection.
# A converged line trial can hide a missed or reversed velocity change.
# Keep the accepted trial intact until an alternate direction passes the
# linear, nonlinear, projection and endpoint gates.
function _implicit_em_correct_response!(st, A, N, delta, nv, start, limit, metrics)
    w = st.work
    remaining = st.controls.max_linear - (w.linear_iterations - start)
    remaining > 0 || return
    projected = maximum(metrics) > w.tolerance
    axial = beams = false
    if projected
        metrics[1] <= w.tolerance || return
        axial = !_implicit_pic_all(st, all(x -> abs(x) <= w.tolerance, w.trial_residual))
        if axial
            st isa ImplicitEMPICStepper{1} && remaining >= 3 && !all(iszero, w.old.E[1]) || return
            if st isa ImplicitEMPICStepper{1,Float64}
                _implicit_em_single_mode(w) || return
                beams = true
            elseif !iszero(w.newton_iterations) || !iszero(metrics[1])
                # A later update can first resolve the native particle rows.
                w.newton_iterations == 1 &&
                    iszero(metrics[1]) &&
                    view(w.trial, 1:nv) != view(w.z, 1:nv) || return
                beams = true
            end
        end
    elseif st isa ImplicitEMPICStepper{1,Float64} &&
           length(w.old.E[1]) == 3 &&
           all(iszero, w.old.E[1]) &&
           _boris_accuracy_mode() &&
           maximum(abs, w.endpoint.Jraw[1]) > 64maximum(abs, w.endpoint.J[1])
        # A cancelling pair can leave a small physical current with an
        # appreciable error from an otherwise converged velocity. A later
        # strongly driven step then sees a different opening field on the
        # Ampere lattice. Resolve the full kick before publishing the pair.
        beams = true
    else
        iszero(metrics[1]) && return
        _implicit_pic_any(st, _implicit_em_missed_response(w, w.trial, w.trial_residual, true)) ||
            return
    end
    T = eltype(delta)
    nearest = _boris_accuracy_mode()
    # GMRES is finished for this update. Its scratch holds the alternate trial.
    u, f, update = w.solver.update, w.solver.w, w.solver.p
    negative_mean = false
    # An admissible raw field at the line velocity does not imply an
    # admissible one after resolving a multi-spacing velocity defect.
    if axial &&
       !_implicit_em_axial_blocked(st, nearest) &&
       !(st isa ImplicitEMPICStepper{1,Float64} && metrics[1] > eps(T))
        !beams && _implicit_em_axial_projection_miss(w) || return
        beams = true
    end
    if beams
        copyto!(w.solver.V[1], w.action)
    elseif axial
        mean = only(_implicit_em_dc((w.endpoint.Jraw[1],)))
        iszero(mean) && return
        negative_mean = signbit(mean)
        _implicit_em_axial_direction!(st, A, delta, nearest, negative_mean, nothing) || return
        # Save the full kick at the same gather before probing either side.
        _implicit_em_target!(update, w)
        copyto!(w.solver.V[1], w.action)
    elseif projected
        # One spacing of a large endpoint field can exceed the tolerance.
        # Offset the observed projection displacement in the full direction
        # and verify it against the same opening linear residual.
        # Save the predicted action for the next Newton forcing term in
        # case this alternative fails and the original trial continues.
        copyto!(w.solver.V[1], w.action)
        i = nv
        for fields in (w.endpoint.E, w.endpoint.B), field in fields, value in field
            i += 1
            delta[i] += _implicit_pic_quotient(w.trial[i], value, A.scale[i], nearest)
        end
    else
        _implicit_em_target!(u, w)
        _implicit_pic_all(st, all(isfinite, view(u, 1:nv))) || return
        for i in eachindex(u)
            target = i <= nv ? u[i] : w.trial[i]
            delta[i] = _implicit_pic_quotient(target, w.z[i], A.scale[i], nearest)
        end
    end
    try
        beams &&
            return _implicit_em_axial_beams!(st, A, delta, nv, start, limit, nearest, !projected)
        for pass = 1:4
            w.linear_iterations - start < st.controls.max_linear || return
            _implicit_pic_all(st, all(isfinite, delta)) || return
            for i in eachindex(u)
                u[i] = _implicit_pic_shifted(w.z[i], one(T), A.scale[i], delta[i], nearest)
            end
            _implicit_pic_all(st, all(isfinite, u)) || return
            _implicit_pic_any(st, u != w.z) || return
            _implicit_hybrid_linear_tick!(st)
            candidate = _implicit_pic_final_residual!(f, st, u)
            if maximum(candidate) <= w.tolerance
                candidate[1] <= (axial ? eps(T) : metrics[1]) || return
                _implicit_pic_any(st, _implicit_em_missed_response(w, u, f)) && return
                copyto!(w.endpoint.rho_n, w.old.rho_n)
                _implicit_em_endpoint_gate(st, _implicit_em_trial_defects!(st))
                # A unit probe is exactly the candidate evaluated above.
                # Other probe lengths require a separate budgeted action.
                epsilon = _implicit_pic_probe_length(A, delta, !projected, true)
                residual = if isone(epsilon)
                    _implicit_pic_quotients!(w.action, st, f, epsilon, nearest)
                    _implicit_pic_action_norm!(A)
                else
                    w.linear_iterations - start < st.controls.max_linear || return
                    _implicit_hybrid_linear_tick!(st)
                    _implicit_pic_linear_residual!(st, A, delta, !projected)
                end
                if !projected && residual > limit && pass <= 2 && epsilon < one(T)
                    # At a knot a single midpoint velocity spacing can move
                    # enough charge for a shorter probe to see another slope.
                    # Try a velocity one spacing closer to the line trial.
                    for i = 1:nv
                        gap = w.trial[i] - u[i]
                        reduced = u[i] + copysign(min(eps(w.velocity_scale), abs(gap) / 2), gap)
                        delta[i] = _implicit_pic_quotient(reduced, w.z[i], A.scale[i], nearest)
                    end
                    continue
                end
                residual <= limit || return
                copyto!(w.trial, u)
                copyto!(w.trial_residual, f)
                return candidate
            end
            if (axial && (pass == 4 || (pass == 2 && _implicit_em_axial_blocked(st, nearest)))) || (
                projected &&
                !axial &&
                st isa ImplicitEMPICStepper{1,Float32} &&
                iszero(metrics[1]) &&
                w.longitudinal !== nothing &&
                Float64(w.h) * maximum(abs, w.endpoint.J[1]) >= 64.0 * w.electric_scale &&
                !all(iszero, w.old.E[1])
            )
                return _implicit_em_axial_beams!(st, A, delta, nv, start, limit, nearest)
            end
            ((projected && !axial) || pass == 4) && return
            if axial && pass == 1 && _implicit_em_axial_blocked(st, nearest)
                # The first spacing toward zero mean current still has no
                # representable field. Try the other side of the original
                # kick before spending the remaining passes on the fields.
                _implicit_em_axial_direction!(st, A, delta, nearest, negative_mean, update) ||
                    return
                continue
            end
            mul!(update, N, f)
            for i = (nv+1):length(delta)
                delta[i] -= update[i]
            end
        end
    catch err
        probe_failure =
            err isa ImplicitEMConvergenceError && err.reason in
            (:nonfinite_jv_direction, :jv_scale, :jv_domain, :unresolved_jv, :jv_action_range)
        _implicit_pic_trial_error(st, err) || probe_failure || rethrow()
    finally
        projected && copyto!(w.action, w.solver.V[1])
    end
    return
end

# Rounding the permitted residual upward can admit a trial outside
# the Armijo bound, including an unchanged residual after many halvings.
function _implicit_pic_armijo(trial, rho, alpha)
    Q = _exact_rational
    return Q(trial) <= (1 - Q(alpha) / 4) * Q(rho)
end

function _implicit_pic_solve!(
    st::Union{ImplicitHybridStepper,_AbstractImplicitEM,ImplicitYeeEMPICStepper},
    ::Type{T},
) where {T}
    w, controls = st.work, st.controls
    initial = try
        _implicit_pic_residual!(w.residual, st, w.z)
    catch err
        _implicit_pic_trial_error(st, err) || rethrow()
        throw(_implicit_pic_failure(st, :initial_domain, CapturedException(err, catch_backtrace())))
    end
    rho = _implicit_pic_set_metrics!(st, initial)
    w.initial_residual = rho
    Q = _exact_rational
    w.tolerance = _from_exact(T, Q(controls.atol) + Q(controls.rtol) * Q(rho))
    isfinite(w.tolerance) && (iszero(rho) || w.tolerance > zero(T)) ||
        throw(_implicit_pic_failure(st, :tolerance_range))
    A = _ImplicitHybridJacobian(st)
    nv = 3length(w.Ep[1])
    for i in eachindex(w.z)
        A.scale[i] = _implicit_pic_scale(st, i, nv)
    end
    nearest = _boris_accuracy_mode()
    N, rest = I, T(_IMPLICIT_PIC_LARGEST_REST)
    for iteration = 0:controls.max_newton
        rho <= w.tolerance && break
        iteration == controls.max_newton && throw(_implicit_pic_failure(st, :nonlinear_limit))
        for i in eachindex(w.rhs)
            w.rhs[i] = -w.residual[i]
        end
        rhsnorm = _gmres_norm(A, w.rhs)
        target = _implicit_pic_linear_target(rest, rhsnorm, w.tolerance)
        # The line search compares component maxima. A large number of
        # similar particle residuals can make the Euclidean forcing term
        # larger than the largest row, leaving the field block unresolved.
        if st isa _AbstractImplicitEM && _implicit_em_component_forcing(st)
            target = min(target, T(_IMPLICIT_PIC_LARGEST_REST) * rho)
        end
        isfinite(rhsnorm) && target > zero(T) ||
            throw(_implicit_pic_failure(st, :linear_tolerance_range))
        if iteration == 0 || _implicit_pic_refresh_preconditioner(st)
            N = _implicit_pic_right_preconditioner(st, N)
        end
        tick = () -> _implicit_hybrid_linear_tick!(st)
        start = w.linear_iterations
        delta = _gmres!(w.solver, A, w.rhs; N, atol = target, itmax = controls.max_linear, tick)
        linear_residual = _implicit_pic_linear_residual!(st, A, delta)
        if st isa _AbstractImplicitEM && linear_residual > rhsnorm / 2
            linear_residual =
                _implicit_em_refine!(st, A, N, delta, nv, start, linear_residual, rhsnorm / 2)
        end
        isfinite(linear_residual) && linear_residual <= rhsnorm / 2 ||
            throw(_implicit_pic_failure(st, :linear_residual))
        accepted = false
        cause = nothing
        alpha = one(T)
        for attempt = 0:controls.max_backtrack
            changed, valid = false, true
            try
                for i in eachindex(w.z)
                    value = _implicit_pic_shifted(w.z[i], alpha, A.scale[i], delta[i], nearest)
                    valid &= isfinite(value)
                    changed |= value != w.z[i]
                    w.trial[i] = value
                end
                _implicit_pic_all(st, valid) || throw(_implicit_pic_trial(st, :line_range))
                _implicit_pic_any(st, changed) ||
                    throw(_implicit_pic_failure(st, :unresolved_line_search))
                metrics = _implicit_pic_residual!(w.trial_residual, st, w.trial)
                trial_rho = _implicit_pic_set_metrics!(st, metrics)
                if trial_rho <= w.tolerance || _implicit_pic_armijo(trial_rho, rho, alpha)
                    if st isa _AbstractImplicitEM && (trial_rho <= w.tolerance || isone(alpha))
                        candidate = _implicit_em_correct_response!(
                            st,
                            A,
                            N,
                            delta,
                            nv,
                            start,
                            rhsnorm / 2,
                            metrics,
                        )
                        trial_rho = _implicit_pic_set_metrics!(st, something(candidate, metrics))
                    end
                    copyto!(w.z, w.trial)
                    copyto!(w.residual, w.trial_residual)
                    rho = trial_rho
                    w.newton_iterations = Base.checked_add(w.newton_iterations, 1)
                    accepted = true
                    break
                end
            catch err
                _implicit_pic_trial_error(st, err) || rethrow()
                cause = CapturedException(err, catch_backtrace())
            end
            attempt == controls.max_backtrack && break
            if st isa _AbstractImplicitEM &&
               alpha == one(T) &&
               w.linear_iterations - start < controls.max_linear
                _implicit_em_fixed_velocity!(st, A, N, delta, nv, rhsnorm / 2)
            end
            w.backtracks = Base.checked_add(w.backtracks, 1)
            alpha /= 2
        end
        accepted || throw(_implicit_pic_failure(st, :backtrack_limit, cause))
        rest = if alpha < one(T)
            T(_IMPLICIT_PIC_LARGEST_REST)
        else
            for i in eachindex(w.action)
                w.action[i] = w.residual[i] - w.action[i]
            end
            _implicit_pic_rest(_gmres_norm(A, w.action) / rhsnorm)
        end
    end
    # Reconstruct every coupled quantity from immutable old snapshots and z.
    # GMRES's action/probe and the accepted trial cache are not acceptance data.
    final = try
        _implicit_pic_final_residual!(w.residual, st, w.z)
    catch err
        _implicit_pic_trial_error(st, err) || rethrow()
        throw(_implicit_pic_failure(st, :final_domain, CapturedException(err, catch_backtrace())))
    end
    _implicit_pic_set_metrics!(st, final) <= w.tolerance ||
        throw(_implicit_pic_failure(st, :final_residual))
    return nothing
end


function _implicit_pic_controls(
    ::Type{T},
    rtol,
    atol,
    max_newton,
    max_linear,
    memory,
    max_backtrack,
    max_jv_shrink,
    context,
) where {T}
    r = _require_finite_nonnegative_real("nonlinear_rtol", rtol, T)
    a = _require_finite_nonnegative_real("nonlinear_atol", atol, T)
    r < one(T) && (r > zero(T) || a > zero(T)) ||
        throw(ArgumentError("$context requires rtol < 1 and a positive tolerance"))
    (iszero(rtol) || !iszero(r)) && (iszero(atol) || !iszero(a)) ||
        throw(ArgumentError("$context positive tolerances must survive conversion"))
    return _ImplicitHybridControls(
        r,
        a,
        _implicit_hybrid_nonnegative_limit("max_newton", max_newton),
        _require_positive_intlike("max_linear", max_linear),
        _require_positive_intlike("memory", memory),
        _implicit_hybrid_nonnegative_limit("max_backtrack", max_backtrack),
        _implicit_hybrid_nonnegative_limit("max_jv_shrink", max_jv_shrink),
    )
end

function _implicit_pic_mean_value(a::T, b::T) where {T}
    total = a + b
    if _boris_accuracy_mode()
        # Both operands are multiples of the least subnormal. A zero sum
        # is exact and its rational mean is +0, even for two negative zeros.
        iszero(total) && return zero(T)
        # Halving such a sum is exact, so the mean is rounded once.
        4 * floatmin(T) <= abs(total) <= floatmax(T) && return total / 2
    end
    return _from_exact(T, (_exact_rational(a) + _exact_rational(b)) / 2)
end
