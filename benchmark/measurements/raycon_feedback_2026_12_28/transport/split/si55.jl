# Independent SI power calculation for the 55.5 MHz deuterium problem.
# No package calls, adaptive stepper, polarization eigensolver or ray Hessian.
module RayconReference

const R0 = 0.67
const ELONGATION = 1.6
const FIELD = 7.9
const KPHI = 12.25
const OMEGA = 2pi * 55.5e6
const C = 2.9979e8
const E = 1.6022e-19
const MP = 1.6726e-27
const EPSILON = 8.8542e-12
const MASSES = (MP / 1836, 2MP)
const DENSITY = 1e20 * (1 - 0.9 * 0.4^2)
const TEMPERATURE = 3 * (1 - 0.9 * 0.4^2)

# One surface at s=.4 with quintic joins to s=.1 and .7.
function gains(ne = DENSITY, Te = TEMPERATURE, ni = DENSITY, Ti = TEMPERATURE)
    return log.((ne / DENSITY, ni / DENSITY, Te / TEMPERATURE, Ti / TEMPERATURE))
end

flux(R, Z) = sqrt(((R^2 - R0^2) / 2)^2 + (R * Z / ELONGATION)^2) / (0.22 * R0)

function local_plasma(R, Z, correction)
    # The Stix parallel convention has poloidal components (ψ_Z, −ψ_R)/R.
    f = FIELD * ELONGATION / (4 * R0^2)
    br = 2f * R * Z / ELONGATION^2
    bz = -f * (R^2 - R0^2 + 2Z^2 / ELONGATION^2)
    bphi = FIELD * R0 / R
    b = sqrt(br^2 + bphi^2 + bz^2)
    s = flux(R, Z)
    t = real(s) <= 0.4 ? (s - 0.1) / 0.3 : (0.7 - s) / 0.3
    shape = real(t) <= 0 ? zero(t) : 6t^5 - 15t^4 + 10t^3
    p = 1 - 0.9s^2
    ne, ni, Te, Ti = (1e20, 1e20, 3.5, 2.4) .* p .* exp.(shape .* correction)
    wp2 = (ne, ni) .* (E^2 / EPSILON) ./ MASSES
    cyclotron = (-E, E) .* b ./ MASSES
    return (; br, bphi, bz, b, wp2, cyclotron, T = (Te, Ti))
end

function dispersion(R, Z, kr, kz, w, correction)
    plasma = local_plasma(R, Z, correction)
    kp = (plasma.br * kr + plasma.bz * kz + plasma.bphi * KPHI) / plasma.b
    parallel = (C * kp / w)^2
    total = (C / w)^2 * (kr^2 + kz^2 + KPHI^2)
    we, wi = plasma.wp2
    electron, ion = plasma.cyclotron
    se = we / (electron^2 - w^2)
    de = se * electron / w
    # Transverse axis 1 is along k_perp. Clear H = Ωᵢ² − ω² in
    # det(D) and tr(D) before differentiation. The double pole drops
    # out since (1 − Ωᵢ²/ω²) / H = −1/ω².
    a, b = parallel - 1 - se, total - 1 - se
    H = ion^2 - w^2
    determinant = H * (a * b - de^2) - wi * (a + b + 2de * ion / w + wi / w^2)
    trace = H * (a + b) - 2wi
    ratio = (H * a - wi) / (H * de + ion * wi / w)
    return (; value = determinant / trace, plasma, kp, parallel, total, ratio)
end

function root(f, left, right)
    a = f(left)
    signbit(a) != signbit(f(right)) || error("reference root not bracketed")
    for _ = 1:64
        mid = (left + right) / 2
        if signbit(a) == signbit(f(mid))
            left = mid
        else
            right = mid
        end
    end
    return (left + right) / 2
end

function launch(correction)
    sr, sz = cos(0.037), -sin(0.037)
    rho = root(x -> flux(R0 + sr * x, sz * x) - 0.4, 0.0, 0.22)
    R, Z = R0 + rho * sr, rho * sz
    k = root(x -> dispersion(R, Z, sr * x, sz * x, OMEGA, correction).value, -100.0, 0.0)
    return R, Z, sr * k, sz * k
end

function absorption(local_wave, dtdsigma)
    (; plasma, kp, parallel, total, ratio) = local_wave
    perp = total - parallel
    kn = sqrt(perp) * (OMEGA / C)
    # e1 = a, e2 = −i b solves the first transverse row at U=0.
    a = 1 / hypot(1, ratio)
    b = ratio * a
    electrostatic = perp - 1 + sum(plasma.wp2) / OMEGA^2
    ep = kn * kp * (C / OMEGA)^2 * a / electrostatic
    mirror = kn * b
    return ntuple(2) do i
        v = sqrt(2000 * E * plasma.T[i] / MASSES[i])
        omega = plasma.cyclotron[i]
        width = abs(kp) * v
        finite_radius = (v / omega)^2
        cyclotron =
            (a - b)^2 * (
                exp(-((OMEGA - omega) / width)^2) +
                finite_radius * kn^2 * exp(-((OMEGA - 2omega) / width)^2)
            )
        landau = 2OMEGA * omega * ep / (kp * v^2) - mirror
        transit = finite_radius * exp(-(OMEGA / width)^2) * (mirror^2 + landau^2)
        2sqrt(pi) * dtdsigma * plasma.wp2[i] * (cyclotron + transit) / width
    end
end

function rhs(y, correction)
    R, Z, kr, kz, depth = y
    x = (R, Z, kr, kz, OMEGA)
    # On the dispersion surface dU = d(det D / tr D). Differentiate
    # the scalar determinant by complex steps in the five SI variables.
    gradient = ntuple(5) do i
        h = 1e-18 * max(abs(x[i]), 1)
        point = Base.setindex(x, x[i] + im * h, i)
        imag(dispersion(point..., correction).value) / h
    end
    wave = dispersion(x..., correction)
    rates = absorption(wave, abs(gradient[5]))
    e, d = exp(-depth) .* rates
    return gradient[3], gradient[4], -gradient[1], -gradient[2], sum(rates), e, d
end

function rk4(y, correction, h)
    a = rhs(y, correction)
    b = rhs(y .+ (h / 2) .* a, correction)
    c = rhs(y .+ (h / 2) .* b, correction)
    d = rhs(y .+ h .* c, correction)
    return y .+ (h / 6) .* (a .+ 2 .* (b .+ c) .+ d)
end

radius(y) = hypot(y[1] - R0, y[2] / ELONGATION)

function integrate(correction, steps)
    y = (launch(correction)..., 0.0, 0.0, 0.0)
    h = 0.008 / steps
    mapped_electron = mapped_ion = 0.0
    crossings = 0
    # The antenna and endpoint are inside the annulus. Independently
    # resolve the inward and outward crossing of its inner wall.
    inside = radius(y) >= 0.04
    inside || error("reference launch starts inside the hole")
    for _ = 1:steps
        old = y
        y = rk4(old, correction, h)
        radius(y) < 0.14 || error("reference left the outer wall")
        active = radius(y) >= 0.04
        if inside != active
            dt = root(t -> radius(rk4(old, correction, t)) - 0.04, 0.0, h)
            hit = rk4(old, correction, dt)
            start, stop = inside ? (old, hit) : (hit, y)
            crossings += 1
        elseif inside
            start, stop = old, y
        else
            continue
        end
        mapped_electron += stop[6] - start[6]
        mapped_ion += stop[7] - start[7]
        inside = active
    end
    crossings == 2 || error("unexpected number of inner wall crossings")
    R, Z, kr, kz, depth, electron, ion = y
    residual = dispersion(R, Z, kr, kz, OMEGA, correction).value
    return (;
        electron,
        ion,
        mapped_electron,
        mapped_ion,
        left = exp(-depth),
        R,
        Z,
        kr,
        kz,
        residual,
    )
end

end
