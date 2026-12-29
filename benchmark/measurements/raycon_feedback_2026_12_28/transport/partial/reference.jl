module IndependentRF

# The independent geometry uses cylindrical coordinates and an analytic
# expression for poloidal flux. No package routines in this module.
const radius0 = 0.67
const aspect = 0.22 / radius0
const kappa = 1.5
const B0 = 7.9
const q0 = 2.2
const theta = -0.046
const mode = 0.125
const launch_label = 0.4
const kphi = 11.5
const freq = 60.5e6
const span = 0.008
const light = 2.9979e8
const e = 1.6022e-19
const mp = 1.6726e-27
const epsilon = 8.8542e-12
const w = 2pi * freq
const masses = (4mp, mp / 1836, 2mp)
const n0 = (1.25e19, 1e20, 7.5e19)
const T0 = (5.75, 3.2, 2.25)
const neutral = (n = (0.0, 0.0, 0.0), T = (0.0, 0.0, 0.0), joint = false)
const alpha = 0.9
const source_n = n0 .* (1 - alpha * launch_label^2)
const source_T = T0 .* (1 - alpha * launch_label^2)
function corrected(n, T, joint)
    return (n = log.(n ./ source_n), T = log.(T ./ source_T), joint = joint)
end
function flux(R, Z)
    X = (R^2 - radius0^2) / 2
    Y = R * Z / kappa
    return sqrt(X^2 + Y^2) / (aspect * radius0^2)
end

# Choose the basis with k_parallel*k_perp confined to the (1,3)
# coupling. The radii and charge-to-mass ratios give a shared pole
# for D and He4. Multiplying det and the sum of principal minors
# by H cancels this pole before evaluating either quantity.
function cold(x, full, correction)
    R, Z, kr, kz, om = x
    scale = B0 * kappa / (2q0 * radius0^2)
    BR = scale * 2R * Z / kappa^2
    BZ = -scale * (R^2 - radius0^2 + 2 * (Z / kappa)^2)
    BT = B0 * radius0 / R
    field = sqrt(BR^2 + BZ^2 + BT^2)
    kp = (kr * BR + kphi * BT + kz * BZ) / field
    p2 = (light * kp / om)^2
    q2 = (light / om)^2 * (kr^2 + kz^2 + kphi^2)
    n2 = q2 - p2
    s = flux(R, Z)
    t = real(s) <= 0.4 ? (s - 0.1) / 0.3 : (0.7 - s) / 0.3
    f = real(t) <= 0 ? zero(t) : t^3 * (10 - 15t + 6t^2)
    shape = 1 - alpha * s^2
    n = n0 .* shape .* exp.(f .* correction.n)
    correction.joint && (n = Base.setindex(n, 2 * n[1] + n[3], 2))
    temperature = T0 .* shape .* exp.(f .* correction.T)
    plasma2 = n .* (e^2 / epsilon) .* (4, 1, 1) ./ masses
    Oe = -field * e / masses[2]
    Oi = field * e / masses[3]
    H = Oi^2 - om^2
    S0 = 1 + plasma2[2] / (Oe^2 - om^2)
    D0 = Oe / om * (S0 - 1)
    wi = plasma2[1] + plasma2[3]
    A = p2 - S0
    B = q2 - S0
    C = n2 - 1 + sum(plasma2) / om^2
    two = H * (A * B - D0^2) - wi * (A + B + 2 * Oi * D0 / om + wi / om^2)
    other = H * (A + B) - 2wi
    det = full ? two * C - n2 * p2 * (H * B - wi) : two
    minors = full ? two + C * other - H * n2 * p2 : other
    # The second row gives E_b / E_n = -i times this real ratio.
    ratio = (H * D0 + wi * Oi / om) / (H * B - wi)
    return (;
        det,
        value = det / minors,
        C,
        kp,
        kn = sqrt(n2) * om / light,
        ratio,
        plasma2,
        temperature,
        cyclotron = (Oi, Oe, Oi),
    )
end
function bisect(f, lo, hi)
    sign = signbit(f(lo))
    signbit(f(hi)) != sign || error("no bracket $lo, $hi")
    for _ = 1:72
        t = (lo + hi) / 2
        (t == lo || t == hi) && break
        if signbit(f(t)) == sign
            lo = t
        else
            hi = t
        end
    end
    return (lo + hi) / 2
end
function launch(full, corr)
    sn, cs = sincos(theta)
    rho = bisect(y -> flux(radius0 + cs * y, -sn * y) - launch_label, 0.0, 0.25)
    point(k) = (radius0 + cs * rho, -sn * rho, k * cs - mode * sn / rho, -k * sn - mode * cs / rho)
    k = bisect(t -> cold((point(t)..., w), full, corr).det, -90.0, 0.0)
    return point(k)
end
function rhs(y, full, corr)
    point = (y[1], y[2], y[3], y[4], w)
    # At a simple zero of one Hermitian eigenvalue the derivative
    # of det/minors equals the derivative of the zero eigenvalue.
    d = ntuple(5) do i
        x = point[i]
        h = 1e-18 * max(1.0, abs(x))
        imag(cold(Base.setindex(point, x + im * h, i), full, corr).value) / h
    end
    a = cold(point, full, corr)
    parallel = a.kn * a.kp * (light / w)^2 / a.C
    e1 = 1 / sqrt(1 + a.ratio^2 + (full ? parallel^2 : 0))
    e2im = -e1 * a.ratio
    ep = e1 * parallel
    mirror = -a.kn * e2im
    absorption = ntuple(3) do i
        v = sqrt(2000 * e * a.temperature[i] / masses[i])
        width = abs(a.kp) * v
        cyclotron = a.cyclotron[i]
        rho2 = (v / cyclotron)^2
        fundamental = exp(-((w - cyclotron) / width)^2)
        harmonic = exp(-((w - 2 * cyclotron) / width)^2)
        landau = 2 * w * cyclotron * ep / (a.kp * v^2) - mirror
        loss = (e1 + e2im)^2 * (fundamental + rho2 * harmonic * a.kn^2)
        loss += rho2 * exp(-(w / width)^2) * (mirror^2 + landau^2)
        return (2sqrt(pi) * abs(d[5]) * a.plasma2[i] / width) * loss
    end
    return (d[3], d[4], -d[1], -d[2], sum(absorption), (exp(-y[5]) .* absorption)...)
end
function advance(y, dt, full, corr)
    k1 = rhs(y, full, corr)
    k2 = rhs(y .+ (dt / 2) .* k1, full, corr)
    k3 = rhs(y .+ (dt / 2) .* k2, full, corr)
    k4 = rhs(y .+ dt .* k3, full, corr)
    return y .+ (dt / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end
radius(y) = hypot(y[1] - radius0, y[2] / kappa)
inside(y) = 0.04 <= radius(y) <= 0.14
function integrate(N, full, corr = neutral)
    y0 = launch(full, corr)
    y = (y0..., 0.0, 0.0, 0.0, 0.0)
    dt = span / N
    mapped = (0.0, 0.0, 0.0)
    crossings = 0
    for i = 1:N
        z = advance(y, dt, full, corr)
        if inside(y) != inside(z)
            wall = min(radius(y), radius(z)) < 0.04 ? 0.04 : 0.14
            t = bisect(h -> radius(advance(y, h, full, corr)) - wall, 0.0, dt)
            hit = advance(y, t, full, corr)
            a, b = inside(y) ? (y, hit) : (hit, z)
            mapped = mapped .+ (b[6:8] .- a[6:8])
            crossings += 1
        elseif inside(y)
            mapped = mapped .+ (z[6:8] .- y[6:8])
        end
        y = z
    end
    return (;
        y0,
        terminal = y[1:4],
        fractions = y[6:8],
        mapped,
        crossings,
        left = exp(-y[5]),
        residual = cold((y[1:4]..., w), full, corr).value,
    )
end
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    for full in (false, true), n in (16384, 32768, 65536, 131072)
        result = @timed integrate(n, full)
        println((; full, n, result.value, result.bytes, result.time))
        flush(stdout)
    end
end
end
