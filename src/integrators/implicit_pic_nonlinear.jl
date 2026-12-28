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

function _implicit_pic_jv!(
    out::Vector{T},
    A::_ImplicitHybridJacobian,
    p::Vector{T},
    resolve_velocity = false,
    correction = false,
) where {T}
    st, w = A.state, A.state.work
    _implicit_pic_all(st, all(isfinite, p)) ||
        throw(_implicit_pic_failure(st, :nonfinite_jv_direction))
    _implicit_pic_all(st, all(iszero, p)) && return fill!(out, zero(T))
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
            for i in eachindex(out)
                value = _implicit_pic_quotient(w.probe_residual[i], w.residual[i], epsilon, nearest)
                valid &= isfinite(value)
                out[i] = value
            end
            _implicit_pic_all(st, valid) || throw(_implicit_pic_failure(st, :jv_action_range))
            return out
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
    previous = nothing
    for pass = 1:5
        pass > 3 && previous === nothing && break
        remaining = st.controls.max_linear - (w.linear_iterations - start)
        isfinite(residual) && remaining > 0 || break
        if residual <= limit && (previous === nothing || residual <= previous)
            # The first field correction leaves the velocity direction
            # unchanged. It can meet both tolerances while reversing an
            # entire weak acceleration. Try the Boris correction in that
            # case. GMRES no longer uses these two buffers. Preserve the
            # verified direction and action. Up to two additional vacuum
            # corrections can remove roundoff in the new field rows. Keep
            # the retry only if it matches or improves the original norm.
            pass == 2 && remaining >= 2 || break
            _implicit_pic_all(st, all(x -> abs(x) <= w.tolerance, w.action)) || break
            _implicit_pic_any(st, _implicit_em_missed_kick(w, delta)) || break
            previous = residual
            copyto!(w.solver.update, delta)
            copyto!(w.solver.w, w.action)
        end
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
    if previous !== nothing && !(residual <= previous)
        copyto!(delta, w.solver.update)
        copyto!(w.action, w.solver.w)
        return previous
    end
    return residual
end

function _implicit_em_missed_kick(w, delta)
    i = 0
    for (s, ps) in enumerate(w.old_species)
        w.mobile[s] || continue
        for component in ps.v, v in component
            i += 1
            dv = w.rhs[i]
            if !iszero(v) && w.z[i] == v && !iszero(dv)
                (iszero(delta[i]) || signbit(dv) != signbit(delta[i])) && return true
            end
        end
    end
    return false
end

# Even a one-ulp velocity change can move the deposited charge by more
# than the field residual. If the particle rows already pass, try the
# vacuum update with those velocities fixed on the next halved trial.
function _implicit_em_backtrack!(st, A, N, delta, nv, limit)
    w = st.work
    _implicit_pic_all(st, all(x -> abs(x) <= w.tolerance, view(w.residual, 1:nv))) || return
    _implicit_pic_any(st, !all(iszero, view(delta, 1:nv))) || return
    mul!(w.trial, N, w.rhs)
    fill!(view(w.trial, 1:nv), zero(eltype(delta)))
    _implicit_pic_any(st, !all(iszero, w.trial)) || return
    _implicit_hybrid_linear_tick!(st)
    residual = _implicit_pic_linear_residual!(st, A, w.trial)
    isfinite(residual) && residual <= limit && copyto!(delta, w.trial)
    return nothing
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
                armijo = _from_exact(T, (1 - Q(alpha) / 4) * Q(rho))
                if trial_rho <= w.tolerance || trial_rho <= armijo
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
                _implicit_em_backtrack!(st, A, N, delta, nv, rhsnorm / 2)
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
    # Halving such a sum is exact, so the mean is rounded once.
    4 * floatmin(T) <= abs(total) <= floatmax(T) && _boris_accuracy_mode() && return total / 2
    return _from_exact(T, (_exact_rational(a) + _exact_rational(b)) / 2)
end
