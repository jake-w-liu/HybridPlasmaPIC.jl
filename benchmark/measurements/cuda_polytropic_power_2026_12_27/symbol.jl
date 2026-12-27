# Discrete linearized reference. No solver shapes, FFTs, derivatives
# or pushers are used here. A label a denotes a marker's phase in a cell.
function symbol(n, ppc, duration, steps, c; origin = 0.5)
    h = duration / steps
    k = 2pi
    angle = k / n
    S(x) = abs(x) < 1 / 2 ? 3 / 4 - x^2 : max(0, 1.5 - abs(x))^2 / 2
    dS(x) = abs(x) < 1 / 2 ? -2x : -sign(x) * max(0, 1.5 - abs(x))
    a = ((0:ppc-1) .+ origin) ./ ppc
    # D maps a particle displacement to a nodal density perturbation.
    # G maps a nodal force back to each phase.
    D = [n * sum(dS(l + x) * cis(angle * l) for l = -2:2) for x in a]
    G = [sum(S(l + x) * cis(-angle * l) for l = -2:2) for x in a]
    phase = cis.(angle .* a)
    F = real(im * sum(D .* phase) / ppc)
    response = real(sum(G .* conj.(phase)) / ppc)
    omega2 = real(im * k * c^2 * sum(D .* G) / ppc)
    phi = 2asin(h * sqrt(omega2) / 2)
    density = h * F * sin(steps * phi) / sin(phi)
    lag = sin(steps * phi / 2) * sin((steps - 1) * phi / 2) / (sin(phi / 2) * sin(phi))
    velocity = 1 - k * c^2 * response * h^2 * F * lag
    return (; density, pressure = c^2 * density, velocity, frequency = phi / h)
end
