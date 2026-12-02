"""Stationary trapped-electron source for the reference finite-source equilibrium (not a mode solver)."""
module TPSTrapped

# Table I: x in c/ωp, vx in c, h = (vx/vt)^2/2 − Φ, density in n0.
const VT = 1 / 52
const PHI0 = 110.0
const NINF = 0.002
const JOIN = 0.1
const HB = (0.22 / VT)^2 / 2 - PHI0
const DH = 25.0

struct Source
    corrugation::Float64
    core_density::Float64  # Maxwellian density at Φ0
    beam_amplitude::Float64  # coefficient of invariant-space bump
    atol::Float64
    function Source(corrugation, core_density, beam_amplitude, atol)
        all(isfinite, (corrugation, core_density, beam_amplitude, atol)) &&
            0 <= corrugation < PHI0 &&
            core_density > 0 &&
            beam_amplitude >= 0 &&
            atol > 0 || throw(ArgumentError("invalid trapped-source coefficients"))
        new(corrugation, core_density, beam_amplitude, atol)
    end
end

function _panel(f, a, b, fa, fm, fb, estimate, tolerance, depth)
    mid = (a + b) / 2
    f1, f2 = f((a + mid) / 2), f((mid + b) / 2)
    left = (mid - a) * (fa + 4 * f1 + fm) / 6
    right = (b - mid) * (fm + 4 * f2 + fb) / 6
    correction = (left + right - estimate) / 15
    abs(correction) <= tolerance && return left + right + correction
    depth > 0 || error("split velocity quadrature did not resolve [$a, $b]")
    return _panel(f, a, mid, fa, f1, fm, left, tolerance / 2, depth - 1) +
           _panel(f, mid, b, fm, f2, fb, right, tolerance / 2, depth - 1)
end

function _integrate(f, a, b, tolerance)
    a == b && return 0.0
    fa, fm, fb = f(a), f((a + b) / 2), f(b)
    return _panel(f, a, b, fa, fm, fb, (b - a) * (fa + 4fm + fb) / 6, tolerance, 26)
end

_bump(h) = max(1 - ((h - HB) / DH)^2, 0.0)^4
_exponent(h) = h >= 0 ? h : h <= -JOIN ? -JOIN / 2 : h + h^2 / (2JOIN)
_speed(phi, h) = sqrt(2 * max(0, phi + h))

function _ambient_density(phi, atol)
    # Below the join the plateau is constant. Split at both nonanalytic joins;
    # the remaining Gaussian tail beyond twelve additional thermal speeds is negligible.
    a, b = _speed(phi, -JOIN), _speed(phi, 0.0)
    shape(w) = exp(-_exponent(w^2 / 2 - phi))
    area =
        a * exp(JOIN / 2) +
        _integrate(shape, a, b, atol / 4) +
        _integrate(shape, b, b + 12, atol / 4)
    return (2NINF / sqrt(2pi)) * area
end

function _bump_area(phi, atol)
    a, b, c = _speed(phi, HB - DH), _speed(phi, HB), _speed(phi, HB + DH)
    f(w) = _bump(w^2 / 2 - phi)
    return 2 * (_integrate(f, a, b, atol / 4) + _integrate(f, b, c, atol / 4))
end

"""Calibrate the central cold and energetic populations at the nominal well depth, not at a sampled field point."""
function reference_source(; beam_fraction = 0.005, corrugation = 0.1, atol = 2e-11)
    all(isfinite, (beam_fraction, corrugation, atol)) &&
        0 <= beam_fraction < 1 &&
        0 <= corrugation < PHI0 &&
        0 < atol <= 1e-6 ||
        throw(ArgumentError("invalid beam fraction, corrugation or quadrature tolerance"))
    ambient = _ambient_density(PHI0, atol)
    return Source(
        corrugation,
        1 - beam_fraction - ambient,
        beam_fraction / _bump_area(PHI0, atol),
        atol,
    )
end

function _potential_term(x, amplitude, center, scale, power, k)
    z = (x - center) / scale
    g = amplitude * exp(-z^power / 2)
    iszero(g) && return (0.0, 0.0, 0.0)
    r = power / (2scale) * z^(power - 1)
    rp = power * (power - 1) / (2scale^2) * z^(power - 2)
    s, c = sincos(k * x)
    return (g * c, g * (-r * c - k * s), g * ((r^2 - rp - k^2) * c + 2r * k * s))
end

"""Potential, first derivative and curvature of the symmetric corrugated well."""
function potential(source::Source, x::Real)
    isfinite(Float64(x)) || throw(ArgumentError("x must be finite in the normalized coordinate"))
    x = Float64(x)
    a = source.corrugation
    broad = _potential_term(x, PHI0 - a, 0.0, 8.0, 6, 0.0)
    pos = _potential_term(x, 0.2, 4.0, 2 / 3, 2, 0.0)
    neg = _potential_term(x, 0.2, -4.0, 2 / 3, 2, 0.0)
    wave = _potential_term(x, a, 0.0, 16 / 3, 8, 3.2)
    return broad .+ (pos .+ neg) .+ wave
end

"""Parallel energetic distribution `c f_b/n₀` at laboratory `vx/c`; width is measured in invariant energy."""
function beam_parallel(source::Source, x::Real, vx::Real)
    isfinite(Float64(vx)) || throw(ArgumentError("vx must be finite in c units"))
    phi = first(potential(source, x))
    return source.beam_amplitude / VT * _bump((vx / VT)^2 / 2 - phi)
end

function densities(source::Source, x::Real)
    phi, gradient, curvature = potential(source, x)
    ne =
        source.core_density * exp(phi - PHI0) +
        _ambient_density(phi, source.atol) +
        source.beam_amplitude * _bump_area(phi, source.atol)
    return (; phi, electric = -VT^2 * gradient, electron = ne, ion = ne - VT^2 * curvature)
end

end
