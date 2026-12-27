# For four quiet TSC phases the signed offsets from the nearest node
# are ±1/8 and ±3/8. Average the derivative response and the product
# of the displacement and field responses in closed form.
function linear_density(m, steps, c = 1.0)
    q = 2pi / m
    h = 1 / (4steps)
    f(a) = sin(q) * cos(a * q) + 2a * (1 - cos(q)) * sin(a * q)
    F = m * (f(1 / 8) + f(3 / 8)) / 2
    omega = c * sqrt(2pi * m * sin(q) * (1 + (1 / 4 - 5 / 64) * (cos(q) - 1)))
    angle = 2asin(h * omega / 2)
    return h * F * sin(steps * angle) / sin(angle)
end
