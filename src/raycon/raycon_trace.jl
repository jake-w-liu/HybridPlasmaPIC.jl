# raycon_trace.jl — adaptive Dormand–Prince 4(5) ray integration with the
# RAYCON conversion-monitor event logic (port of trajectory.m + the ode45 call
# in ray.m 'propagate').
#
# The upstream code integrates dz/dσ = J∇U with MATLAB ode45 (RelTol 1e-6,
# AbsTol 1e-7 for 'Con', InitialStep 1e-7·span) and records the conversion
# monitor mon2 along the ray. For kφ = 0 the incoming and reflected
# equatorial rays can have the same monitor. Resolve the first minimum
# on the incoming leg. The oblique calculation keeps the upstream
# sampled minimum and divided differences used by the paper controls.

# Old annulus receipts require both the former conversion timing and
# the former Maslov switches throughout the complete trace.
const _legacy_monitor_replay = Base.ScopedValues.ScopedValue(false)
_legacy_monitors() = _legacy_monitor_replay[] || _legacy_conversion_basis()

# Preserve the first slope-based monitor and its restart convention
# when replaying a complete deposited feedback record.
const _rounded_monitor_replay = Base.ScopedValues.ScopedValue(false)
_old_ray_intervals() = _rounded_monitor_replay[] || _legacy_monitors()

# A short tail after a conversion can contain millions of representable
# σ values even if 1e-7 of that tail is below the integrator's step floor.
# Preserve explicit initial steps and successful historical step sequences.
function _ray_initial_step(sigma0, sigma_end)
    a, b = Float64(sigma0), Float64(sigma_end)
    h = 1e-7 * (b - a)
    hmin = 16 * eps(max(abs(a), abs(b)))
    return h <= hmin && !_old_ray_intervals() ? min(b - a, 2hmin) : h
end

# Dormand–Prince 4(5) coefficients
const _DP_A = (
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
const _DP_E = (71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)

# The stages of one step from `y`, whose rate is `ks[1]`. Return the end of the step, whose rate
# is `ks[7]`, or `nothing` if a stage leaves the plasma.
function _dp_step!(ks, f::F, y, h) where {F}
    ynew = y
    for i = 1:6
        ynew = copy(y)
        a = _DP_A[i]
        for j = 1:i
            ynew .+= (h * a[j]) .* ks[j]
        end
        ks[i+1] = try
            f(ynew)
        catch e
            e isa DomainError || rethrow()
            return nothing
        end
    end
    return ynew
end

# The error of a step in units of its tolerance.
function _dp_error(ks, y, ynew, h, rtol, atol)
    errv = zeros(length(y))
    for j = 1:7
        _DP_E[j] == 0 && continue
        errv .+= (h * _DP_E[j]) .* ks[j]
    end
    sc = atol .+ rtol .* max.(abs.(y), abs.(ynew))
    return sqrt(sum((errv ./ sc) .^ 2) / length(y))
end

# A trial stage can leave the plasma although the ray does not. The ray itself is at the edge
# when a step that leaves would move its place and wave number by less than their tolerance.
_dp_at_edge(rate, y, h, rtol, atol) =
    sum(i -> (h * rate[i] / (atol + rtol * abs(y[i])))^2, 1:4) <= 4

# The monitor is an invariant of the cold tensor. Put q = |N|² and
# a = N∥². Differentiate along the actual ray, including rotation of
# the field, to bracket the minimum within an accepted DP step.
function _monitored_rhs(prob, y, sample)
    c = _disp_core(prob, y[1], y[2], y[3], y[4]; need1st = true)
    dU = c.dU_vec
    v = [dU[4], dU[5], -dU[2], -dU[3]]
    g, st = c.geo, c.st
    ds = g.dsdr * v[1] + g.dsdz * v[2]
    dt = g.dtdr * v[1] + g.dtdz * v[2]
    dS = st.dSds * ds + st.dSdt * dt
    scale = prob.cnst.c / prob.omega
    q = c.Nn^2 + c.Nb^2 + c.Np^2
    dq = 2 * scale^2 * (y[3] * v[3] + y[4] * v[4])
    a = c.Np^2
    da = 2 * c.Np * (c.dNpdr * v[1] + c.dNpdz * v[2] + scale * (g.eper * v[3] + g.epez * v[4]))
    M = q + a - 2 * st.S
    dM = dq + da - 2 * dS
    if prob.model === :cld3x3
        # Align one transverse axis with k⊥. The signed sum of principal
        # minors is (a−S)(q−S)−D² + (q−a−P)M − a(q−a).
        dP = st.dPds * ds + st.dPdt * dt
        dD = st.dDds * ds + st.dDdt * dt
        dM =
            (2q - 3st.S - st.P) * dq + (st.S - st.P) * da + (2 * (st.S + st.P) - 3q + a) * dS -
            M * dP - 2 * st.D * dD
        M = q^2 - (3st.S + st.P) * q + (st.S - st.P) * a + st.S^2 + 2 * st.S * st.P - st.D^2
    end
    sample[] = (c.mon2, sign(M) * dM)
    return v
end

# Very close to the minimum, the change of the monitor is quadratic in
# the distance and can disappear in roundoff of the absolute ordinates.
# Integrate the change itself from the stationary point to the endpoint.
# Require an outward rise at every stage and in both embedded formulas.
function _monitor_rises(point, v, slope, h, f, sample, rtol, atol)
    iszero(h) && return false
    stages = Vector{Vector{Float64}}(undef, 7)
    stages[1] = v
    changes = Float64[h*slope]
    function rate(y)
        velocity = f(y)
        push!(changes, h * sample[][2])
        return velocity
    end
    endpoint = _dp_step!(stages, rate, point, h)
    endpoint === nothing && return false
    _dp_error(stages, point, endpoint, h, rtol, atol) <= 1 || return false
    all(x -> isfinite(x) && x > 0, @view changes[2:end]) || return false
    rise = sum(i -> _DP_A[6][i] * changes[i], 1:6)
    error = sum(i -> _DP_E[i] * changes[i], 1:7)
    return isfinite(rise) && rise > abs(error)
end

function _bracketed_event(prob, y, k1, h, f, sample, left, right, rtol, atol)
    stages = Vector{Vector{Float64}}(undef, 7)
    stages[1] = k1
    function slope(x)
        iszero(x) && return left[2]
        isone(x) && return right[2]
        _dp_step!(stages, f, y, h * x) === nothing && throw(DomainError(x))
        return sample[][2]
    end
    local fraction
    try
        fraction = _brent(slope, 0.0, 1.0)
    catch err
        err isa Union{DomainError,ArgumentError} || rethrow()
        return nothing
    end
    dt = h * fraction
    point = _dp_step!(stages, f, y, dt)
    point === nothing && return nothing
    m, slope_at_point = sample[]
    isfinite(m) && isfinite(slope_at_point) || return nothing
    _dp_error(stages, y, point, dt, rtol, atol) <= 1 || return nothing
    # The bracket can be very narrow. Hamilton's equations give the
    # acceleration J∇²U·v without subtracting nearby coordinates.
    v = stages[7]
    if m > min(left[1], right[1])
        _rounded_monitor_replay[] && return nothing
        for offset in (-dt, h - dt)
            _monitor_rises(point, v, slope_at_point, offset, f, sample, rtol, atol) ||
                return nothing
        end
    end
    H = _disp_core(prob, point...; need1st = true, need2nd = true).dU_mat
    b = H * v
    all(isfinite, b) || return nothing
    return (; dt, point, m, v, a = [b[3], b[4], -b[1], -b[2]])
end

"""
    RayconTrace

One integrated ray segment: ray parameter values `sigma`, states `y` (4×N:
r, z, kr, kz), the recorded monitors, the stop `status`
(`:end_of_span`, `:conversion_event`, `:left_domain`, `:step_underflow`,
`:max_steps`, `:nonfinite_rhs`, `:nonfinite_monitor`), and — when a conversion event fired — the detection state with
the velocity and acceleration needed by
[`analyze_conversion`](@ref).
"""
struct RayconTrace
    sigma::Vector{Float64}
    y::Matrix{Float64}
    mon2::Vector{Float64}
    status::Symbol
    zdot::Vector{Float64}      # empty unless status == :conversion_event
    zddot::Vector{Float64}
end

function _event_derivatives(sigmas::Vector{Float64}, ys::Vector{Float64}, idx::Integer)
    idx >= 3 || throw(ArgumentError("event derivatives require at least two previous states"))
    t0 = sigmas[idx]
    tm1 = sigmas[idx-1]
    tm2 = sigmas[idx-2]
    state(i) = view(ys, (4i-3):4i)
    zv0, zm1, zm2 = state(idx), state(idx - 1), state(idx - 2)
    dm2 = (tm2 - tm1) * (tm2 - t0)
    dm1 = (tm1 - tm2) * (tm1 - t0)
    d0d = (t0 - tm2) * (t0 - tm1)
    zdot =
        zm2 ./ dm2 .* (t0 - tm1) .+ zm1 ./ dm1 .* (t0 - tm2) .+ zv0 ./ d0d .* (2 * t0 - tm1 - tm2)
    zddot = 2 .* (zm2 ./ dm2 .+ zm1 ./ dm1 .+ zv0 ./ d0d)
    return zdot, zddot
end

"""
    integrate_ray(prob, y0, sigma0, sigma_end; rtol=1e-6, atol=1e-7,
                  initial_step=_ray_initial_step(sigma0, sigma_end), detect_conversion=true,
                  warmup=15, leaving_conversion=false, max_steps=200_000) -> RayconTrace

Integrate one ray with adaptive DP4(5) from `sigma0` to `sigma_end`, recording
the conversion monitor and stopping at a bracketed local minimum after
`warmup` samples. For `kphi = 0` the solver subdivides an early bracket
and locates the minimum using the monitor slope. Restarted branches
set `leaving_conversion` to wait for a rise before another descent.
The default initial step is `1e-7` of the span, raised above the step
floor when that fraction is too small to resume after a conversion.
A ray that reaches the edge of the plasma (`s = 1`) within the tolerance ends
with `:left_domain`.
"""
function integrate_ray(
    prob::RayconProblem,
    y0::AbstractVector{<:Real},
    sigma0::Real,
    sigma_end::Real;
    rtol::Real = 1e-6,
    atol::Real = 1e-7,
    initial_step::Real = _ray_initial_step(sigma0, sigma_end),
    detect_conversion::Bool = true,
    warmup::Integer = 15,
    leaving_conversion::Bool = false,
    max_steps::Integer = 200_000,
)
    length(y0) == 4 || throw(ArgumentError("state must be (r, z, kr, kz)"))
    all(isfinite, y0) || throw(ArgumentError("state must be finite"))
    σ0 = Float64(sigma0)
    σe = Float64(sigma_end)
    isfinite(σ0) && isfinite(σe) && σe > σ0 ||
        throw(ArgumentError("sigma_end must exceed sigma0 with both finite in Float64"))
    (isfinite(rtol) && rtol > 0 && isfinite(atol) && atol > 0) ||
        throw(ArgumentError("rtol and atol must be positive"))
    h = Float64(initial_step)
    (isfinite(h) && h > 0) || throw(ArgumentError("initial_step must be positive"))

    y = Float64.(collect(y0))
    all(isfinite, y) || throw(ArgumentError("represented initial ray state must be finite"))
    σ = σ0
    sigmas = [σ]
    ys = copy(y)
    mons = Float64[]
    status = :end_of_span
    zdot = Float64[]
    zddot = Float64[]

    required = max(2, warmup)
    localize =
        detect_conversion && iszero(prob.kphi) && !_legacy_monitors() && required <= max_steps
    cap = Inf
    sample = Ref((0.0, 0.0))
    f = yy -> localize ? _monitored_rhs(prob, yy, sample) : trajectory_rhs(prob, yy)
    local k1
    try
        k1 = f(y)
        push!(mons, localize ? sample[][1] : conversion_monitors(prob, y).mon2)
    catch e
        e isa DomainError &&
            return RayconTrace(sigmas, reshape(ys, 4, 1), mons, :left_domain, zdot, zddot)
        rethrow()
    end

    all(isfinite, k1) ||
        return RayconTrace(sigmas, reshape(ys, 4, 1), mons, :nonfinite_rhs, zdot, zddot)
    isfinite(only(mons)) && isfinite(sample[][2]) ||
        return RayconTrace(sigmas, reshape(ys, 4, 1), Float64[], :nonfinite_monitor, zdot, zddot)
    left = sample[]
    leaving = localize && leaving_conversion && left[2] <= 0
    nacc = 1
    ks = Vector{Vector{Float64}}(undef, 7)
    # step-underflow scale follows the σ-SPAN (a span of 1e-8 uses steps far
    # below eps(1.0); an absolute threshold would abort tiny spans immediately)
    hmin = 16 * eps(max(abs(σ0), abs(σe)))
    status = :max_steps             # overwritten on every regular exit path
    growth = 5.0
    for step = 1:max_steps
        h = min(h, σe - σ)
        localize && nacc < required && (h = min(h, cap))
        if h <= hmin
            status = σe - σ <= hmin ? :end_of_span : :step_underflow
            break
        end
        ks[1] = k1
        ynew = _dp_step!(ks, f, y, h)
        if ynew === nothing
            if h <= 5hmin || _dp_at_edge(k1, y, h, rtol, atol)
                status = :left_domain
                break
            end
            h /= 5
            growth = 1.0
            continue
        end
        err = _dp_error(ks, y, ynew, h, rtol, atol)
        if !isfinite(err) || !all(isfinite, ynew) || !all(isfinite, ks[7])
            h /= 5
            continue
        end
        if err > 1.0
            h *= max(0.2, 0.9 * err^(-0.2))
            continue
        end
        # A represented point and its monitor form one accepted sample.
        right = sample[]
        monitor = localize ? right[1] : conversion_monitors(prob, ynew).mon2
        if !isfinite(monitor) || !isfinite(right[2])
            status = :nonfinite_monitor
            break
        end
        if localize && !leaving && left[2] < 0 <= right[2]
            event = _bracketed_event(prob, y, k1, h, f, sample, left, right, rtol, atol)
            if event !== nothing && σ < σ + event.dt < σe
                if nacc >= required
                    push!(sigmas, σ + event.dt)
                    append!(ys, event.point)
                    push!(mons, event.m)
                    zdot, zddot = event.v, event.a
                    status = :conversion_event
                    break
                end
                # An early bracket still needs enough incoming samples.
                # Resolve it by taking shorter, error-controlled steps.
                cap = event.dt / Float64(required - nacc + 1)
                if cap > hmin
                    h = cap
                    continue
                end
                cap = Inf
            end
        end
        leaving && right[2] > 0 && (leaving = false)
        left = right
        σ += h
        y = ynew
        k1 = ks[7]
        h *= min(growth, max(0.2, err > 0 ? 0.9 * err^(-0.2) : 5.0))
        growth = 5.0
        nacc += 1
        push!(sigmas, σ)
        append!(ys, y)
        push!(mons, monitor)

        # ---- conversion event: bracketed minimum of the conversion monitor ----
        if detect_conversion && !localize && nacc > warmup && length(mons) >= 4
            event_idx = length(mons) - 1
            if event_idx >= 3 &&
               event_idx > warmup &&
               mons[event_idx] <= mons[event_idx-1] &&
               mons[event_idx] <= mons[event_idx+1]
                zdot, zddot = _event_derivatives(sigmas, ys, event_idx)
                resize!(sigmas, event_idx)
                resize!(mons, event_idx)
                resize!(ys, Base.checked_mul(4, event_idx))
                status = :conversion_event
                break
            end
        end
        if σ >= σe
            status = :end_of_span
            break
        end
    end
    return RayconTrace(sigmas, reshape(ys, 4, length(sigmas)), mons, status, zdot, zddot)
end
