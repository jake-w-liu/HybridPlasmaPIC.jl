# Linear modes exp(i(ky*y + kz*z - ω*t)) of a full-f gyrokinetic slab whose ion temperature varies
# along x. Nothing here comes from the simulated model.
#
# Units: ion charge and mass, guide field, mean ion density and mean ion temperature are one. The
# ions have the temperature T(x) = 1 + ε*cos(k0*x), and their guiding centres the uniform density
# one. The electrons respond to a mode with φ/Te, but not to the static potential, which depends
# on x only. That potential follows from the ring average of the ion density. It moves the guiding
# centres along y. Guiding centres feel the ring average ψ of the potential:
#
#     dX/dt = (-∂ψ/∂y, ∂ψ/∂x, v),   dv/dt = -∂ψ/∂z.
#
# Their Maxwellian f0 depends on x at fixed speed v and moment μ = u*T, so a mode ψ gives
#
#     δf/f0 = -[ky*(T'/T)*(v²/(2T) + u - 3/2) - kz*v/T] * ψ / (ω - ky*ψ0' - kz*v),
#
# and the field equation (k⊥² + 1/Te) φ = δn closes the problem. A mesh of quadratic particle
# shapes multiplies both the deposit and the force of each harmonic by the transform of the shape.
using LinearAlgebra

const _GRADIENT = (lengths = (12.0, 12.0, 300.0), variation = 0.8, Te = 4.0)
_gradient_temperature(x) = 1 + _GRADIENT.variation * cos(2π * x / _GRADIENT.lengths[1])

# The mean of exp(i*z*sin(θ)) over θ is the Bessel function J0. The midpoint rule with 64 points
# on the circle has the error J64(z), far below rounding for all rings that carry any weight.
_ring_mean(z) = sum(j -> cos(z * sinpi((j - 1 / 2) / 32)), 1:32) / 32

# Nodes and weights of the integral of exp(-u)*f(u) from 0 to ∞ (Golub and Welsch, 1969).
function _laguerre_rule(n)
    nodes, vectors = eigen(SymTridiagonal([2.0i - 1 for i = 1:n], [Float64(i) for i = 1:(n-1)]))
    return nodes, abs2.(vectors[1, :])
end

# Speeds in units of the local thermal speed, at the middle of equal intervals.
function _speed_rule(n, longest = 5.0)
    speeds = [(2j - 1) / n * longest - longest for j = 1:n]
    weights = @. exp(-speeds^2 / 2)
    return speeds, weights ./ sum(weights)
end

# The field equation of one pair (ky, kz) on a mesh, or without a mesh for `cells = nothing`.
function _gradient_equations(cells; positions = 96, speeds = 320, moments = 24, longest = 6.0)
    lengths = _GRADIENT.lengths
    k0, ky, kz = 2π ./ lengths
    top = cells === nothing ? 10 : cells[1] ÷ 2 - 1
    kx = [m * k0 for m = (-top):top] # with an exact zero in the middle
    transfer(k, axis) = cells === nothing ? 1.0 : sinc(k * lengths[axis] / cells[axis] / 2π)^3
    zonal_shape = transfer.(kx, 1)
    shape = zonal_shape .* (transfer(ky, 2) * transfer(kz, 3))
    nodes, node_weights = _laguerre_rule(moments)
    places = [((i - 1 / 2) * lengths[1] / positions, u) for i = 1:positions for u in nodes]
    weights = [w / positions for _ = 1:positions for w in node_weights]
    static = map(kx, zonal_shape) do k, s
        iszero(k) && return 0.0im
        density = sum(zip(places, weights)) do ((x, u), w)
            w * s * _ring_mean(k * sqrt(2 * u * _gradient_temperature(x))) * cis(-k * x)
        end
        return density / k^2
    end
    equations = (; cells, kx, ky, kz, shape, zonal_shape, static)
    points = [_gradient_point(equations, x, u) for (x, u) in places]
    waves = stack(p -> _gradient_wave(equations, p), points; dims = 1)
    stiffness = @. kx^2 + ky^2 + 1 / _GRADIENT.Te
    rule = _speed_rule(speeds, longest)
    return (; equations..., points, weights, speeds = rule, waves, stiffness)
end

# The temperature, its logarithmic slope and the velocity along y in the static potential.
function _gradient_point((; kx, zonal_shape, static), x, u)
    k0 = 2π / _GRADIENT.lengths[1]
    T = _gradient_temperature(x)
    slope = -_GRADIENT.variation * k0 * sin(k0 * x) / T
    drift = sum(zip(kx, zonal_shape, static)) do (k, s, φ)
        real(im * k * s * φ * _ring_mean(k * sqrt(2 * u * T)) * cis(k * x))
    end
    return (; x, u, T, slope, drift)
end

# What each harmonic of the potential contributes to the ring average.
function _gradient_wave((; kx, ky, shape), (; x, u, T))
    radius = sqrt(2 * u * T)
    return [s * _ring_mean(hypot(k, ky) * radius) * cis(k * x) for (k, s) in zip(kx, shape)]
end

# δf/(f0*ψ) for the speed s in units of the local thermal speed.
function _gradient_response((; ky, kz), ω, (; u, T, slope, drift), s)
    v = s * sqrt(T)
    return -(ky * slope * (s^2 / 2 + u - 3 / 2) - kz * v / T) / (ω - ky * drift - kz * v)
end

function _gradient_matrix(equations, ω)
    (; points, weights, waves, stiffness) = equations
    speeds, speed_weights = equations.speeds
    response = map(points, weights) do p, weight
        weight * sum(zip(speeds, speed_weights)) do (s, w)
            w * _gradient_response(equations, ω, p, s)
        end
    end
    return Diagonal(stiffness) - waves' * (response .* waves)
end
_gradient_determinant(equations, ω) = det(_gradient_matrix(equations, ω) ./ equations.stiffness)

# The number of roots in a rectangle of the upper half plane, from the turns of the determinant.
function _gradient_count(equations, low, high; points = 160)
    corners = [low, complex(real(high), imag(low)), high, complex(real(low), imag(high)), low]
    path = [
        a + (b - a) * j / points for (a, b) in zip(corners, corners[2:end]) for j = 0:(points-1)
    ]
    values = [_gradient_determinant(equations, ω) for ω in path]
    turns = angle.(circshift(values, -1) ./ values)
    maximum(abs, turns) < π / 2 || error("the path resolves the determinant too coarsely")
    return sum(turns) / 2π
end

# The mode next to `guess`, by the secant method, with its potential of norm one and its heat flux.
function _gradient_mode(equations, guess)
    before, ω = guess * (1 + 1e-3), complex(guess)
    old, new = _gradient_determinant(equations, before), _gradient_determinant(equations, ω)
    for _ = 1:40
        abs(ω - before) <= 1e-12 && break
        before, ω = ω, ω - new * (ω - before) / (new - old)
        old, new = new, _gradient_determinant(equations, ω)
    end
    abs(ω - before) <= 1e-12 || error("the root of the field equation was not found")
    potential = svd(_gradient_matrix(equations, ω)).V[:, end]
    return (; equations, ω, potential, flux = _gradient_flux(equations, ω, potential))
end

# Twice the mean of the ion heat flux along x times sin(k0*x). Heat flows down the gradient, so
# the flux has the sign of the sine.
function _gradient_flux(equations, ω, potential)
    (; points, weights, waves, ky) = equations
    k0, (speeds, speed_weights) = 2π / _GRADIENT.lengths[1], equations.speeds
    return sum(zip(points, weights, waves * potential)) do (p, weight, ψ)
        energy = sum(zip(speeds, speed_weights)) do (s, w)
            w * (s^2 / 2 + p.u) * _gradient_response(equations, ω, p, s)
        end
        # The mean over y and z of the product of two real waves.
        flux = real(conj(energy * ψ) * (-im * ky * ψ)) / 2
        return 2 * weight * sin(k0 * p.x) * p.T * flux
    end
end
