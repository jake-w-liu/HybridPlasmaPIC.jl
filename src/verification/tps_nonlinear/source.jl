# The source is restricted to the P3 fall/short post-fall continuation of a
# fully populated plateau, not turn-on dynamics. ReflectedBeam checks the
# maximum retarded time against the rise at the *end* of fall; check it here too.
@inline cut_speed(b, t, q) =
    t <= 0 ? 0.0 : 2t * q^2 / (b.delay_scale + hypot(b.delay_scale, 2t * q))

"""Density and signed *number* current of incident + delayed reflected beam.
`dt` is collision time since start of fall; the imposed ambient charge current
is this signed beam number current (the beam charge is negative)."""
function source_moments(b::ReflectedBeam, dt, pitch::LegendreRule)
    isfinite(dt) && dt >= 0 || throw(ArgumentError("expected fall or post-fall time"))
    density = current = 0.0
    f = max(1 - dt / b.fall, 0.0)
    half = log(b.emax / b.emin) / 2
    for j in eachindex(b.rule.x)
        e = b.emin * exp((1 + b.rule.x[j]) * half)
        q = speed_ratio(e, b.beta0)
        ew = b.amplitude * b.norm * half * b.rule.w[j] * e^(1 - b.index)
        xl = min(q * b.muc, cut_speed(b, dt - b.fall, q))
        xr = min(q * b.muc, cut_speed(b, dt, q))
        n = q * b.muc - xr
        u = -(q^2 * b.muc^2 - xr^2) / 2
        for k in eachindex(pitch.x)
            x = (xr + xl + (xr - xl) * pitch.x[k]) / 2
            delay = b.delay_scale * x / (q^2 - x^2)
            p = (xr - xl) * pitch.w[k] / 2 * (1 + (delay - dt) / b.fall)
            n += p
            u -= p * x
        end
        density += 2ew * (q * f + n) / q^2
        current += ew * (f + 2u / q^2)
    end
    return (; density, current)
end

function marginal_panel(b, x, lo, hi, dt, ramp)
    hi <= lo && return 0.0
    half = log(hi / lo) / 2
    area = 0.0
    for j in eachindex(b.rule.x)
        e = lo * exp((1 + b.rule.x[j]) * half)
        q = speed_ratio(e, b.beta0)
        f = ramp ? 1 + (b.delay_scale * x / (q^2 - x^2) - dt) / b.fall : 1.0
        area += b.rule.w[j] * e^(1 - b.index) * f / (q^2 * (1 + e / REST_ENERGY))
    end
    return area * (2 * b.amplitude * b.norm * half * (1 - (x * b.beta0)^2))
end

"""Continuous relativistic response marginal H (not number marginal F)."""
function response_marginal(b::ReflectedBeam, w, dt)
    isfinite(w) && isfinite(dt) && dt >= 0 || throw(ArgumentError("invalid beam argument"))
    x = abs(w)
    if w >= 0
        return max(1 - dt / b.fall, 0.0) *
               marginal_panel(b, x, clipped_energy(b, x), b.emax, dt, false)
    end
    lo = clipped_energy(b, x / b.muc)
    dt == 0 && return marginal_panel(b, x, lo, b.emax, dt, false)
    e1 = max(lo, clipped_energy(b, sqrt(x^2 + b.delay_scale * x / dt)))
    e2 = dt <= b.fall ? b.emax : clipped_energy(b, sqrt(x^2 + b.delay_scale * x / (dt - b.fall)))
    return marginal_panel(b, x, lo, e1, dt, false) + marginal_panel(b, x, e1, e2, dt, true)
end

# Shape-preserving cubic interpolation of H on a grid extending beyond all
# support. PCHIP endpoint slopes are exactly zero in the exterior constant panels.
function weighted_derivative(knots, values, v, weights)
    n = length(knots)
    length(values) == n >= 4 &&
        issorted(v) &&
        length(v) == length(weights) > 0 &&
        first(knots) <= first(v) <= last(v) <= last(knots) &&
        all(isfinite, values) &&
        all(w -> isfinite(w) && w > 0, weights) || throw(ArgumentError("invalid beam table"))
    h = diff(knots)
    all(x -> isfinite(x) && x > 0, h) &&
        values[1] == values[2] == values[end-1] == values[end] == 0 ||
        throw(ArgumentError("grid must be increasing and extend beyond beam support"))
    s = diff(values) ./ h
    d = zeros(n)
    for j = 2:n-1
        a, b = s[j-1], s[j]
        if !iszero(a) && !iszero(b) && signbit(a) == signbit(b)
            p, q = 2h[j] + h[j-1], h[j] + 2h[j-1]
            d[j] = (p + q) / (p / a + q / b)
        end
    end
    return map(v, weights) do x, w
        j = min(searchsortedlast(knots, x), n - 1)
        u = (x - knots[j]) / h[j]
        w * (6u * (1 - u) * s[j] + (1 - u) * (1 - 3u) * d[j] + u * (3u - 2) * d[j+1])
    end
end

"""Conditional Gaussian projection ½⟨g⊥²/|g|³⟩, before density and mass factors."""
function projected_diffusion(A, B, u, rule = LegendreRule(160))
    all(x -> isfinite(x) && x > 0, (A, B)) && isfinite(u) ||
        throw(ArgumentError("invalid covariance"))
    # Laplace transform of |g|⁻³; x=tan(angle)² resolves the narrow
    # endpoint layer when the ion parallel variance is much smaller than A.
    area = 0.0
    for j in eachindex(rule.x)
        angle = (1 + rule.x[j]) * pi / 4
        y, c = sincos(angle)
        z = c^2
        r = z + 2B / A * y^2
        area += rule.w[j] * (pi / 2) * c * y^2 / ((1 + y^2)^2 * sqrt(r)) * exp(-u^2 / A * y^2 / r)
    end
    return 2area / sqrt(pi * A)
end
