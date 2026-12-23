# Reflection of a PEC-backed ADE layer, solved without the time-domain owner.
#
# Insert exp(i ky y - i omega t) into magnetic(h/2), electric(h), magnetic(h/2).
# The trapezoid memories become algebraic and leave one scalar recurrence in x.
# Marching from the wall to the probe separates the two vacuum waves exactly.
# For vanishing dx and dt the power tends to
#
#   exp(-4 cos(theta) * integral(lambda omega² / (alpha² + omega²) dx)),
#
# which is the round trip through s = kappa + lambda / (alpha - i omega).
# The finite layer depth therefore sets a nonzero return on every grid.

const VACUUM_STRETCH = (0.0, 1.0, 0.0)

function layer_stretch(case, plan, x, peaks)
    eta = (x - plan.interface) / case.depth
    eta <= 0 && return VACUUM_STRETCH
    grade = eta^(case.profile === :cubic ? 3 : 2)
    kappa, alpha = peaks
    return (case.peak_rate * grade, 1 + (kappa - 1) * grade, alpha * (1 - eta))
end

# One frozen-curl substep: psi₁ = g psi₀ - q X and F₁ = F₀ - δ (f X + r psi₀).
function memory_step((lambda, kappa, alpha), duration)
    a = duration * (lambda / kappa + alpha) / 2
    b = duration * lambda / kappa^2
    return (1 - a) / (1 + a), b / (1 + a), inv(kappa) - b / (2 * (1 + a)), inv(1 + a)
end

# Midstep B per unit X at the opening time. The closing half uses z X.
function magnetic_response(stretch, z, dt)
    half = dt / 2
    g, q, f, r = memory_step(stretch, half)
    opening = -q * (g + z) / (z - g^2)
    middle = g * opening - q
    first, second = f + r * opening, z * f + r * middle
    return -half * (first + second) / (z - 1) - half * first
end

# Opening E per unit curl of the midstep B.
function electric_response(stretch, z, dt)
    g, q, f, r = memory_step(stretch, dt)
    return -dt * (f - r * q / (z - g)) / (z - 1)
end

# A wave multiplies by z in a step, and by `shift` from one cell to the next along x.
harmonic(plan, mode) =
    (; z = cis(-mode.omega * plan.dt), ky = mode.k[2], shift = cis(mode.k[1] * plan.dx))

# Rescale the march before it overflows. No propagating wave grows this far.
const MARCH_LIMIT = 1e100

# The reflected wave at the probe, divided by the incident one.
function discrete_reflection(case, plan, wave, peaks)
    (; dx, dt) = plan
    (; z, ky, shift) = wave
    transverse = (2 * sin(ky * dx / 2) / dx)^2
    vacuum = electric_response(VACUUM_STRETCH, z, dt) * magnetic_response(VACUUM_STRETCH, z, dt)
    electric(x) = electric_response(layer_stretch(case, plan, x, peaks), z, dt)
    magnetic(x) = magnetic_response(layer_stretch(case, plan, x, peaks), z, dt)
    # TE uses E on whole nodes and vanishes at the wall. TM uses midstep B on
    # half nodes, and its normal flux vanishes at the wall.
    te = case.polarization === :te
    own, flux = te ? (electric, magnetic) : (magnetic, electric)
    offset = te ? 0.0 : dx / 2
    outer, value = te ? (0.0im, 1.0 + 0.0im) : (1.0 + 0.0im, 1.0 + 0.0im)
    wall = first(plan.n)
    probe = round(Int, (plan.plane - offset) / dx)
    for i = (wall-1):-1:probe
        x = i * dx + offset
        right = !te && i == wall - 1 ? zero(z) : flux(x + dx / 2) * (outer - value)
        balance = value * (1 + vacuum * transverse) * dx^2 / own(x)
        inner = value - (right - balance) / flux(x - dx / 2)
        if i == probe
            incident = (value * shift - inner) / (shift - inv(shift))
            return (value - incident) / incident
        end
        outer, value = value, inner
        if abs(value) > MARCH_LIMIT
            outer, value = outer / MARCH_LIMIT, value / MARCH_LIMIT
        end
    end
    error("The probe is outside the layer recurrence")
end

function continuum_power(case, mode, peaks; samples = 4096)
    kappa, alpha = peaks
    exponent = case.profile === :cubic ? 3 : 2
    total = sum(1:samples) do j
        eta = (j - 0.5) / samples
        return case.peak_rate * eta^exponent * mode.omega^2 / ((alpha * (1 - eta))^2 + mode.omega^2)
    end
    return exp(-4 * case.depth * total / samples * mode.k[1] / hypot(mode.k...))
end

# The scalar layer multiplies E and B by q = (1-r)/(1+r), r = h lambda / 4,
# before and after the vacuum map. Eliminate both TE magnetic components to get
# one recurrence for E on whole nodes. Its limit has kx² = (omega + i lambda)² - ky².
function conductive_reflection(case, plan, wave)
    case.polarization === :te || throw(ArgumentError("the scalar recurrence covers TE only"))
    (; dx, dt) = plan
    (; z, ky, shift) = wave
    transverse = (2 * sin(ky * dx / 2) / dx)^2
    function damping(x)
        r = dt * first(layer_stretch(case, plan, x, CLASSICAL_PEAKS)) / 4
        return (1 - r) / (1 + r)
    end
    # Combine the opening and closing curls seen by one half node with factor b.
    weight(j, b) = damping(j * dx) + b^2 / damping(j * dx)
    response(b) = -(dt / 2) * z / (z - b^2)
    wall = first(plan.n)
    probe = round(Int, plan.plane / dx)
    value = 1.0 + 0.0im
    b = damping((wall - 1 / 2) * dx)
    magnetic = -response(b) * weight(wall - 1, b) * value / dx
    for i = (wall-1):-1:probe
        a = damping(i * dx)
        balance = z / a - a + dt^2 * z * transverse * a / (z - a^2)
        magnetic += dx / dt * value * balance
        b = damping((i - 1 / 2) * dx)
        inner = (weight(i, b) * value - magnetic * dx / response(b)) / weight(i - 1, b)
        if i == probe
            incident = (value * shift - inner) / (shift - inv(shift))
            return (value - incident) / incident
        end
        value = inner
        if abs(value) > MARCH_LIMIT
            value, magnetic = value / MARCH_LIMIT, magnetic / MARCH_LIMIT
        end
    end
    error("The probe is outside the layer recurrence")
end

function conductive_continuum_power(case, mode; samples = 4096)
    exponent = case.profile === :cubic ? 3 : 2
    total = sum(1:samples) do j
        rate = case.peak_rate * ((j - 0.5) / samples)^exponent
        return imag(sqrt(complex(mode.omega, rate)^2 - mode.k[2]^2))
    end
    return exp(-4 * case.depth * total / samples)
end

# The factor from one cell to the next of the vacuum wave that decays along x, for abs(z) > 1.
function decaying_shift(plan, z, ky)
    (; dx, dt) = plan
    transverse = (2 * sin(ky * dx / 2) / dx)^2
    vacuum = electric_response(VACUUM_STRETCH, z, dt) * magnetic_response(VACUUM_STRETCH, z, dt)
    half_sum = 1 + dx^2 * (1 + vacuum * transverse) / (2 * vacuum)
    root = sqrt(half_sum^2 - 1)
    return inv(argmax(abs, (half_sum + root, half_sum - root)))
end

# TE is odd and TM is even about a bare wall.
wall_sign(case) = case.polarization === :te ? -1 : 1

function bare_reflection(case, plan, wave)
    return wall_sign(case) * wave.shift^round(Int, 2 * (first(plan.n) - plan.plane / plan.dx))
end

# The complete signal that a reflecting layer adds at the probe to the vacuum wave `incident`.
# The packet starts between the lower wall and the probe, so each echo of the layer returns
# from that wall and meets the layer again. The sum over all echoes is
#
#   r (1 + e) / (1 - r e),   e = the round trip from the probe to the lower wall.
#
# A signal depends only on earlier ones. Discrete transforms on the circle abs(z) = growth
# therefore give every sample, whatever part of the packet has passed at the end of the record.
# Four times the length of the record keeps periodic images below 1e-10 and amplifies rounding
# by at most 10^2.5.
function causal_response(reflection, case, plan, incident)
    count = length(incident)
    total = 4 * count
    growth = exp10(10 / total)
    damping = [growth^(1 - j) for j = 1:count]
    spectrum = fft([incident .* damping; zeros(ComplexF64, total - count)])
    ky = plan.carrier.k[2]
    cells = round(Int, 2 * plan.plane / plan.dx)
    for j in eachindex(spectrum)
        z = growth * cispi(2 * (j - 1) / total)
        shift = decaying_shift(plan, z, ky)
        r = reflection((; z, ky, shift))
        echo = wall_sign(case) * shift^cells
        spectrum[j] *= r * (1 + echo) / (1 - r * echo)
    end
    return ifft(spectrum)[1:count] ./ damping
end
