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

function discrete_reflection(case, plan, mode, peaks)
    (; dx, dt) = plan
    kx, ky = mode.k
    z = cis(-mode.omega * dt)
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
            shift = cis(kx * dx)
            incident = (value * shift - inner) / (shift - inv(shift))
            return (value - incident) / incident
        end
        outer, value = value, inner
    end
    error("The probe is outside the layer recurrence")
end

function continuum_power(case, mode, peaks; samples = 4096)
    kappa, alpha = peaks
    exponent = case.profile === :cubic ? 3 : 2
    total = sum(1:samples) do j
        eta = (j - 0.5) / samples
        return case.peak_rate * eta^exponent * mode.omega^2 /
               ((alpha * (1 - eta))^2 + mode.omega^2)
    end
    return exp(-4 * case.depth * total / samples * mode.k[1] / hypot(mode.k...))
end
