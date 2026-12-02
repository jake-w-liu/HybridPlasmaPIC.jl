"""
Prospective, forced core ion-acoustic forecast. Only the measured initial state and
prescribed beam enter the advance. Smooth collisions and escape are frozen during the
forecast; the phase criterion is a Penrose margin, not a temporal growth rate.
"""
module TPSForecast

using ..TPSOnset: TPSOnset, FrozenState, GaussianMixture, LegendreRule

export FallDriver,
    beam_moments,
    core_beam_response,
    Forecast,
    forecast_state,
    core_minimum,
    forecast_crossing,
    forecast_moments,
    electron_slope,
    snapshot_core

"""Energy and pitch quadrature of the populated mirror during and after the imposed fall."""
struct FallDriver
    beam::TPSOnset.ReflectedBeam
    cutoff::Float64
    earliest::Float64
    q::Vector{Float64}
    number::Vector{Float64}
    response::Vector{Float64}
    ipitch::LegendreRule
    ions::Float64
    core_slope::Float64
    function FallDriver(b::TPSOnset.ReflectedBeam; cutoff, rise, npitch = 16)
        cutoff, rise = Float64.((cutoff, rise))
        0 < rise <= cutoff && cutoff + b.fall == b.t ||
            throw(ArgumentError("driver times must match the frozen beam"))
        l0, l1 = log(b.emin), log(b.emax)
        E = exp.((l1 + l0) / 2 .+ (l1 - l0) / 2 .* b.rule.x)
        q = TPSOnset.speed_ratio.(E, b.beta0)
        ew = (l1 - l0) / 2 .* b.rule.w .* b.norm .* E .^ (1 - b.index)
        number = 2b.amplitude .* ew ./ q .^ 2
        response = number ./ (1 .+ E ./ TPSOnset.REST_ENERGY)
        maxdelay = b.delay_scale * b.muc / (TPSOnset.speed_ratio(b.emin, b.beta0) * (1 - b.muc^2))
        return new(
            b,
            cutoff,
            max(cutoff, rise + maxdelay),
            q,
            number,
            response,
            LegendreRule(npitch),
            1 + (1 + b.muc) * sum(number .* q),
            -2 * b.beta0^2 * sum(response),
        )
    end
end

function age(d::FallDriver, t)
    isfinite(t) && t >= d.earliest ||
        throw(DomainError(t, "forecast beam requires the fully populated, post-cutoff mirror"))
    return t - d.cutoff
end

incident(f, T) = clamp(1 - T / f, 0.0, 1.0)
cut(D, q, mu, s) = s <= 0 ? 0.0 : min(q * mu, 2q^2 / (D / s + hypot(D / s, 2q)))

"""Ambient density and signed *particle* current. The longitudinal response uses different weights."""
function beam_moments(d::FallDriver, t::Real)
    T = age(d, t)
    b = d.beam
    f = incident(b.fall, T)
    n = j = 0.0
    for i in eachindex(d.q)
        q = d.q[i]
        xmax = q * b.muc
        lo = cut(b.delay_scale, q, b.muc, T - b.fall)
        hi = cut(b.delay_scale, q, b.muc, T)
        # Integrate pitch x=|v_parallel|/v0: constant incident and reflected intervals
        # are analytic; the linear-in-flight-time reflected interval has negative velocity.
        ni = f * q + (xmax - hi)
        ji = (f * q^2 - (xmax - hi) * (xmax + hi)) / 2
        h = (hi - lo) / 2
        if h > 0
            for k in eachindex(d.ipitch.x)
                x = lo + h * (1 + d.ipitch.x[k])
                delay = b.delay_scale * x / (q^2 - x^2)
                add = h * d.ipitch.w[k] * incident(b.fall, T - delay)
                ni += add
                ji -= x * add
            end
        end
        n += d.number[i] * ni
        j += d.number[i] * ji
    end
    isfinite(n) && isfinite(j) && n >= 0 || error("invalid beam density/current quadrature")
    return (; beam_number = n, ambient_density = d.ions - n, current = j)
end

# Incident positive phases can be resonant. Integrate the quadratic pitch weight
# analytically with log(w-z) on the upper-side Landau branch. In the reflected
# ramp there is no positive-phase singularity; quadrature and geometric panels
# avoid subtracting nearly equal primitives across a short piece of the ramp.
function base_interval(a, b, z, alpha)
    a == b && return 0.0 + 0.0im
    return (1 - alpha * z^2) * (b - a) / ((b - z) * (a - z)) - alpha * (b - a) -
           2alpha * z * (log(b - z) - log(a - z))
end

function core_beam_response(d::FallDriver, t::Real, z::Complex)
    T = age(d, t)
    b = d.beam
    f = incident(b.fall, T)
    a = b.beta0^2
    0 < real(z) < TPSOnset.speed_ratio(b.emin, b.beta0) && imag(z) > 0 && isfinite(z) ||
        throw(DomainError(z, "beam core response needs a finite upper-side positive core phase"))
    v = 0.0 + 0.0im
    for i in eachindex(d.q)
        q = d.q[i]
        xmax = q * b.muc
        lo = cut(b.delay_scale, q, b.muc, T - b.fall)
        hi = cut(b.delay_scale, q, b.muc, T)
        val = f * base_interval(0.0, q, z, a) + base_interval(-xmax, -hi, z, a)
        while lo < hi
            top = min(hi, 2lo + real(z))
            h = (top - lo) / 2
            for k in eachindex(d.ipitch.x)
                x = lo + h * (1 + d.ipitch.x[k])
                delay = b.delay_scale * x / (q^2 - x^2)
                val += h * d.ipitch.w[k] * incident(b.fall, T - delay) * (1 - a * x^2) / (x + z)^2
            end
            lo = top
        end
        v += d.response[i] * val
    end
    isfinite(v) || error("nonfinite beam susceptibility")
    return v
end

struct Forecast
    initial::FrozenState
    gaussian::GaussianMixture
    driver::FallDriver
    birth_width::Float64
    start_current::Float64
    start_number::Float64
    steps_per_tenth::Int
    function Forecast(
        initial::FrozenState,
        driver::FallDriver,
        birth_theta::Real;
        steps_per_tenth::Integer = 500,
    )
        isfinite(birth_theta) && birth_theta > 0 && steps_per_tenth > 0 ||
            throw(ArgumentError("positive source temperature and resolution required"))
        b = beam_moments(driver, initial.t)
        em = TPSOnset.moments(initial.electron)
        g = GaussianMixture([em.mean], [1.0], sqrt(em.variance))
        return new(
            initial,
            g,
            driver,
            sqrt(birth_theta / 2),
            b.current,
            b.beam_number,
            steps_per_tenth,
        )
    end
end

# A thermal electron born within a source interval sees only the remaining
# impulse. Its interval-averaged birth impulse uses log1p, not an endpoint kick.
birth_fraction(x) =
    abs(x) < 1e-3 ? evalpoly(x, (1 / 2, -1 / 6, 1 / 12, -1 / 20, 1 / 30)) :
    ((1 + x) * log1p(x) - x) / x^2

"""Advance the forcing and zero-drift inflow once; `shape` need not be chosen yet."""
function forecast_state(m::Forecast, t::Real)
    s = m.initial
    t = Float64(t)
    isfinite(t) && t >= s.t || throw(ArgumentError("forecast is forward from its initial state"))
    nstep = max(2, round(Int, m.steps_per_tenth * (t - s.t) / 0.1))
    oldn = s.ne
    oldj = m.start_current
    impulse = 0.0
    births = Float64[]
    weights = Float64[]
    for j = 1:nstep
        tt = j == nstep ? t : s.t + (t - s.t) * j / nstep
        b = beam_moments(m.driver, tt)
        n = s.ne + (m.start_number - b.beam_number)
        dn = n - oldn
        db = b.current - oldj
        a = oldn + s.ni / s.mass_ratio
        dn >= 0 || throw(DomainError(dn, "thermal-source forecast cannot remove electrons"))
        x = dn / a
        if dn > 0
            push!(weights, dn)
            push!(births, impulse + (db / a) * birth_fraction(x))
        end
        impulse += (db / a) * (iszero(x) ? 1.0 : log1p(x) / x)
        oldn = n
        oldj = b.current
    end
    added = sum(weights)
    isapprox(s.ne + added, oldn; rtol = 4eps()) && isfinite(impulse) ||
        error("inflow quadrature failed")
    source =
        isempty(weights) ? nothing :
        GaussianMixture(births .- impulse, weights ./ added, m.birth_width)
    return (; model = m, t, ne = oldn, current = oldj, impulse, source, added)
end

function fractions(p, shape)
    isfinite(shape) && 0 <= shape <= 1 || throw(ArgumentError("shape must be in [0,1]"))
    return (shape * p.model.initial.ne, (1 - shape) * p.model.initial.ne)
end

function forecast_moments(p; shape = 1.0)
    m = p.model
    s = m.initial
    rk, rg = fractions(p, shape)
    k = TPSOnset.moments(s.electron)
    g = TPSOnset.moments(m.gaussian)
    i = TPSOnset.moments(s.ion)
    src = isnothing(p.source) ? (mean = 0.0, variance = 0.0) : TPSOnset.moments(p.source)
    uk = k.mean - p.impulse
    ug = g.mean - p.impulse
    u = (rk * uk + rg * ug + p.added * src.mean) / p.ne
    var =
        (
            rk * (k.variance + (uk - u)^2) +
            rg * (g.variance + (ug - u)^2) +
            p.added * (src.variance + (src.mean - u)^2)
        ) / p.ne
    ui = i.mean + p.impulse / s.mass_ratio
    r = s.ni * ui - p.ne * u - p.current
    initial = s.ni * i.mean - s.ne * k.mean - m.start_current
    abs(r - initial) <= 2e-11 || error("prescribed current increment not conserved: $(r-initial)")
    return (;
        electron_mean = u,
        electron_variance = var,
        ion_mean = ui,
        ion_variance = i.variance,
        current_residual = r,
        increment_error = r - initial,
    )
end

@inline function slope(g::GaussianMixture, w)
    v = 0.0
    isig = inv(g.sigma)
    for j in eachindex(g.centers)
        x = (w - g.centers[j]) * isig
        v -= g.weights[j] * x * exp(-x^2 / 2)
    end
    return v * isig^2 / sqrt(2pi)
end

# Real-axis Faddeeva from Dawson(x)=x∫₀¹ exp[-x²(1-v²)]dv. Outside |x|=8,
# the asymptotic series reaches roundoff before its least term. The small fixed
# positive imaginary displacement is included to first order about the real axis.
const DAWSON_RULE = LegendreRule(48)
function dawson(x)
    if abs(x) >= 8
        t = 1.0
        v = 1.0
        for j = 1:64
            t *= (2j - 1) / (2x^2)
            v += t
            t <= eps() * v && break
        end
        return v / (2x)
    end
    u = 0.0
    for i in eachindex(DAWSON_RULE.x)
        a = (1 - DAWSON_RULE.x[i]) / 2
        u += DAWSON_RULE.w[i] * exp(-x^2 * a * (2 - a))
    end
    return (x / 2) * u
end

const UPPER_SHIFT = 1e-10
function real_gaussian_term(x, sigma; skew = 0.0)
    y = UPPER_SHIFT / (sqrt(2) * sigma)
    y <= 1e-6 || throw(DomainError(sigma, "width too narrow for real-axis regulator"))
    Z = complex(-2 * dawson(x), sqrt(pi) * exp(-x^2))
    d1 = -2 * (1 + x * Z)
    d2 = -2 * (Z + x * d1)
    first = real(d1) - y * imag(d2)
    iszero(skew) && return first / (2sigma^2)
    d3 = -2 * (2d1 + x * d2)
    d4 = -2 * (3d2 + x * d3)
    d5 = -2 * (4d3 + x * d4)
    return (first / 2 - skew * (real(d4) - y * imag(d5)) / (6 * 2^2.5)) / sigma^2
end
function susceptibility(g::GaussianMixture, w)
    v = 0.0
    a = inv(sqrt(2) * g.sigma)
    for i in eachindex(g.centers)
        v += g.weights[i] * real_gaussian_term((w - g.centers[i]) * a, g.sigma)
    end
    return v
end

function bisect(f, lo, hi; xtol)
    a, b = f(lo), f(hi)
    isfinite(a) && isfinite(b) || error("nonfinite endpoint")
    iszero(a) && return lo
    iszero(b) && return hi
    signbit(a) != signbit(b) || error("unbracketed zero")
    for _ = 1:80
        x = lo + (hi - lo) / 2
        c = f(x)
        isfinite(c) || error("nonfinite value in a root bracket")
        (iszero(c) || hi - lo <= xtol || x == lo || x == hi) && return x
        if signbit(c) == signbit(a)
            lo = x
            a = c
        else
            hi = x
        end
    end
    error("bisection did not converge")
end

function dominant_minimum(derivative, terms; points, lo, hi)
    points >= 3 && isfinite(lo) && isfinite(hi) && lo < hi ||
        throw(ArgumentError("invalid phase-search grid"))
    previous = nothing
    best = nothing
    for w in range(lo, hi; length = points)
        d = derivative(w)
        isfinite(d) || error("nonfinite distribution derivative at phase $w")
        iszero(d) && continue
        if !isnothing(previous) && previous[2] < 0 < d
            u = bisect(derivative, previous[1], w; xtol = 5e-14)
            parts = terms(u)
            P = sum(parts)
            isfinite(P) || error("nonfinite Penrose margin")
            if isnothing(best) || P > best.P
                best = (; phase = u, P, terms = parts)
            end
        end
        previous = (w, d)
    end
    return best
end

function weighted_electron(p, rk, rg, f, u)
    s = p.model.initial
    v = iszero(rk) ? 0.0 : rk * f(s.electron, u + p.impulse)
    iszero(rg) || (v += rg * f(p.model.gaussian, u + p.impulse))
    isnothing(p.source) || (v += p.added * f(p.source, u))
    return v
end

"""Slope of the normalized forecast electron distribution at laboratory velocity `w`."""
function electron_slope(p, w; shape = 1.0)
    rk, rg = fractions(p, shape)
    return weighted_electron(p, rk, rg, slope, w) / p.ne
end

function find_core(ed, ei, s, di, driver, t; points, lo, hi)
    0 < lo < hi < TPSOnset.speed_ratio(driver.beam.emin, driver.beam.beta0) ||
        throw(DomainError((lo, hi), "phase range must lie inside positive core"))
    wi = s.ni / s.mass_ratio
    bg = driver.core_slope * incident(driver.beam.fall, age(driver, t))
    grad(u) = ed(u) + wi * slope(s.ion, u - di) + u * bg
    terms(u) = (
        electron = ei(u),
        ion = wi * susceptibility(s.ion, u - di),
        beam = real(core_beam_response(driver, t, complex(u, UPPER_SHIFT))),
    )
    return dominant_minimum(grad, terms; points, lo, hi)
end

"""Largest Penrose margin among positive ion-acoustic minima, or `nothing` if absent."""
function core_minimum(p; shape = 1.0, points = 301, lo = 0.005, hi = 0.12)
    m = p.model
    s = m.initial
    rk, rg = fractions(p, shape)
    ed(u) = weighted_electron(p, rk, rg, slope, u)
    ei(u) = weighted_electron(p, rk, rg, susceptibility, u)
    return find_core(ed, ei, s, p.impulse / s.mass_ratio, m.driver, p.t; points, lo, hi)
end

"""Contemporaneous positive-phase diagnostic. `skew=nothing` uses the observed KDE;
`skew=0` uses the moment-matched Gaussian. Nonzero `skew` uses an unclipped, signed
third-order Gram–Charlier marginal. Neither closure forecasts the later distribution."""
function snapshot_core(
    s::FrozenState,
    driver::FallDriver;
    skew = nothing,
    points = 301,
    lo = 0.005,
    hi = 0.12,
)
    if isnothing(skew)
        return find_core(
            u -> s.ne * slope(s.electron, u),
            u -> s.ne * susceptibility(s.electron, u),
            s,
            0.0,
            driver,
            s.t;
            points,
            lo,
            hi,
        )
    end
    isfinite(skew) || throw(ArgumentError("parallel skewness must be finite"))
    m = TPSOnset.moments(s.electron)
    sig = sqrt(m.variance)
    function ed(u)
        x = (u - m.mean) / sig
        return -s.ne * exp(-x^2 / 2) * (x + skew * (x^4 - 6x^2 + 3) / 6) / (sqrt(2pi) * m.variance)
    end
    ei(u) = s.ne * real_gaussian_term((u - m.mean) / (sqrt(2) * sig), sig; skew)
    return find_core(ed, ei, s, 0.0, driver, s.t; points, lo, hi)
end

"""First bracketed stable-to-unstable margin crossing. A missing minimum breaks a bracket."""
function forecast_crossing(m::Forecast, stop; shape = 1.0, points = 301)
    isfinite(stop) && stop > m.initial.t ||
        throw(ArgumentError("the stop time must follow the observation"))
    previous = nothing
    for t in range(m.initial.t, stop; length = 9)
        state = forecast_state(m, t)
        cur = core_minimum(state; shape, points)
        if isnothing(cur)
            previous = nothing
        else
            if !isnothing(previous) && previous[2] <= 0 < cur.P
                f(tt) = begin
                    c = core_minimum(forecast_state(m, tt); shape, points)
                    isnothing(c) && error("minimum disappeared inside crossing bracket")
                    c.P
                end
                time = bisect(f, previous[1], t; xtol = 5e-12)
                crossing = forecast_state(m, time)
                return (;
                    time,
                    core = core_minimum(crossing; shape, points),
                    state = crossing,
                    moments = forecast_moments(crossing; shape),
                )
            end
            previous = (t, cur.P)
        end
    end
    return nothing
end

end # module
