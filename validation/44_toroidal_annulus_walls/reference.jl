# What the plasma between the walls of a toroidal annulus has to do, without the simulated model.
#
# The waves. A cold plasma with the density one rests in the field S/R along the toroidal angle ϕ.
# A small perturbation with the factor exp(i*n*ϕ) follows
#
#   du/dt = E + u × B0,    E = -(u - ∇×b) × B0,    db/dt = -∇×E,
#
# and the electric field has no tangential part on the walls. The equations are solved in the
# coordinates (r, θ) of the section
#
#   R = R0 + r*(shift + cos(θ) + triangularity*sin(θ)^2),    Z = elongation*r*sin(θ)
#
# with Gauss-Lobatto nodes in r and a trigonometric interpolation in θ.
#
# The gas. Without fields and between two diffuse walls with one temperature T and one angular
# velocity Ω about the axis, the ions reach the density exp(m*Ω^2*R^2/2T), the mean velocity Ω*R
# and the temperature T everywhere, whatever their start was.
using LinearAlgebra

const _ANNULUS_CIRCLE = (elongation = 1.0, shift = 0.0, triangularity = 0.0)
const _ANNULUS_SHAPE = (elongation = 1.5, shift = 0.1, triangularity = 0.2)

# R and Z of a section and their derivatives with respect to r and θ.
function _annulus_section((; elongation, shift, triangularity), R0, r, θ)
    s, c = sincos(θ)
    along = shift + c + triangularity * s^2
    Rr, Zr = along, elongation * s
    Rθ, Zθ = r * (2triangularity * s * c - s), elongation * r * c
    return (; R = R0 + r * along, Z = r * Zr, Rr, Zr, Rθ, Zθ)
end

# The nodes, the weights and the derivative of the polynomial interpolation on [-1, 1]. Its
# integration by parts is exact.
function _lobatto_rule(count)
    degree = count - 1
    # The Legendre polynomial of this degree and its derivative.
    function legendre(x)
        a, b = 1.0, x
        for k = 2:degree
            a, b = b, ((2k - 1) * x * b - (k - 1) * a) / k
        end
        return b, degree * (x * b - a) / (x^2 - 1)
    end
    nodes = [-cospi(k / degree) for k = 0:degree]
    # The nodes inside are the roots of the derivative, whose own derivative follows from the
    # differential equation of the polynomial. Newton's method needs only a few steps.
    for k = 2:degree
        for _ = 1:20
            value, slope = legendre(nodes[k])
            curvature = (2nodes[k] * slope - degree * (degree + 1) * value) / (1 - nodes[k]^2)
            nodes[k] -= slope / curvature
        end
    end
    values = [abs(x) == 1 ? x^degree : first(legendre(x)) for x in nodes]
    slope(i, j) = i == j ? 0.0 : values[i] / values[j] / (nodes[i] - nodes[j])
    D = [slope(i, j) for i in eachindex(nodes), j in eachindex(nodes)]
    D -= Diagonal(vec(sum(D; dims = 2)))
    return nodes, 2 ./ (degree * (degree + 1) .* values .^ 2), D
end

# The velocity at the start in the directions of R, ϕ and Z. It vanishes on both walls.
function _annulus_start((; r_inner, r_outer), r, θ)
    s, c = sincos(θ)
    return sinpi((r - r_inner) / (r_outer - r_inner)) .* (c, s, s)
end

# The perturbation at the time `duration` on `nodes` in r and θ. The components are those of the
# velocity and of the magnetic field in the directions of R, ϕ and Z.
function _annulus_wave_reference(wave, nodes)
    (; mode, section, R0, r_inner, r_outer, strength, duration) = wave
    isodd(nodes[2]) || error("the interpolation in θ needs an odd number of nodes")
    x, weights, D = _lobatto_rule(nodes[1])
    half = (r_outer - r_inner) / 2
    r = r_inner .+ half .* (1 .+ x)
    θ = 2π .* (0:(nodes[2]-1)) ./ nodes[2]
    turn(j) = j == 0 ? 0.0 : (-1)^j / 2sin(π * j / nodes[2])
    count = prod(nodes)
    unit(n) = Matrix{Float64}(I, n, n)
    along_r = kron(unit(nodes[2]), D ./ half)
    along_θ = kron([turn(j - k) for j = 1:nodes[2], k = 1:nodes[2]], unit(nodes[1]))
    along_ϕ = im * mode * unit(count)

    points = vec([_annulus_section(section, R0, a, b) for a in r, b in θ])
    column(f) = Diagonal(f.(points))
    area(p) = p.Rr * p.Zθ - p.Rθ * p.Zr
    # These coordinates are left-handed.
    J(p) = -p.R * area(p)
    metric = (
        (p -> p.Rr^2 + p.Zr^2, p -> p.Rr * p.Rθ + p.Zr * p.Zθ),
        (p -> p.Rr * p.Rθ + p.Zr * p.Zθ, p -> p.Rθ^2 + p.Zθ^2),
    )
    inverse = (
        (p -> metric[2][2](p) / area(p)^2, p -> -metric[1][2](p) / area(p)^2),
        (p -> -metric[1][2](p) / area(p)^2, p -> metric[1][1](p) / area(p)^2),
    )
    # The state holds the contravariant velocity u and J times the contravariant field b. Every
    # quantity is a matrix that acts on the state.
    whole = Matrix{ComplexF64}(I, 6count, 6count)
    part(k) = whole[((k-1)*count+1):(k*count), :]
    u, β = ntuple(part, 3), ntuple(k -> part(k + 3), 3)
    b1 = column(p -> metric[1][1](p) / J(p)) * β[1] + column(p -> metric[1][2](p) / J(p)) * β[2]
    b2 = column(p -> metric[2][1](p) / J(p)) * β[1] + column(p -> metric[2][2](p) / J(p)) * β[2]
    b3 = column(p -> p.R^2 / J(p)) * β[3]
    electron1 = u[1] - column(p -> 1 / J(p)) * (along_θ * b3 - along_ϕ * b2)
    electron2 = u[2] - column(p -> 1 / J(p)) * (along_ϕ * b1 - along_r * b3)
    # J times the field S/R^2 along ϕ. The electric field has no component along this field.
    turning = column(p -> J(p) * strength / p.R^2)
    E1, E2 = -turning * electron2, turning * electron1
    force1, force2 = E1 + turning * u[2], E2 - turning * u[1]
    # On a wall the derivative of the tangential field starts from its value on the wall, which is
    # zero. With this term the sum of the energies has no part on the walls.
    face = zeros(nodes)
    face[1, :] .= -1 / (half * weights[1])
    face[end, :] .= 1 / (half * weights[end])
    rate = [
        column(inverse[1][1]) * force1 + column(inverse[1][2]) * force2
        column(inverse[2][1]) * force1 + column(inverse[2][2]) * force2
        zero(b1)
        along_ϕ * E2
        -along_ϕ * E1
        along_θ * E1 - along_r * E2 + Diagonal(vec(face)) * E2
    ]
    first_velocity = [_annulus_start(wave, a, b) for b in θ for a in r]
    vR, vϕ, vZ = (getindex.(first_velocity, k) for k = 1:3)
    start = [
        [(p.Zθ * a - p.Rθ * b) / area(p) for (p, a, b) in zip(points, vR, vZ)]
        [(p.Rr * b - p.Zr * a) / area(p) for (p, a, b) in zip(points, vR, vZ)]
        [a / p.R for (p, a) in zip(points, vϕ)]
        zeros(3count)
    ]
    state = reshape(exp(duration .* rate) * start, count, 6)
    function physical(a1, a2, a3)
        vectors = zip(points, a1, a2, a3)
        return stack(vectors; dims = 1) do (p, x, y, z)
            [p.Rr * x + p.Rθ * y, p.R * z, p.Zr * x + p.Zθ * y]
        end
    end
    velocity = physical(eachcol(state[:, 1:3])...)
    scale = [1 / J(p) for p in points]
    field = physical((scale .* a for a in eachcol(state[:, 4:6]))...)
    return (; wave, r, θ, values = reshape([velocity field], nodes..., 6))
end

# The real perturbation at a point.
function _annulus_wave_at((; wave, r, θ, values), radius, poloidal, toroidal)
    weights = [1 / prod(a - b for b in r if b != a) for a in r]
    k = findfirst(==(radius), r)
    radial = k === nothing ? weights ./ (radius .- r) : [Float64(j == k) for j in eachindex(r)]
    radial ./= sum(radial)
    # The trigonometric interpolation with an odd number of nodes.
    count = length(θ)
    kernel(x) = abs(sin(x / 2)) < 1e-12 ? 1.0 : sin(count * x / 2) / (count * sin(x / 2))
    angular = kernel.(poloidal .- θ)
    factor = cis(wave.mode * toroidal)
    return ntuple(c -> real(factor * (transpose(radial) * view(values, :, :, c) * angular)), 6)
end

# The shares of the ions between the radii `edges` in the rotating gas.
# For a fixed R, each filled section extends from -Z to Z. Subtract the inner
# section from the outer one. Each clipped integral has a smooth integrand in θ.
function _annulus_gas_shares(gas, edges; panels = 2048)
    (; section, R0, r_inner, r_outer, temperature, angular_velocity) = gas
    (; shift, triangularity) = section
    abs(triangularity) < 0.5 || error("the section must be monotone in cos(θ)")
    panels > 0 && iseven(panels) || throw(ArgumentError("expected an even panel count"))
    lo, hi = R0 + r_outer * (shift - 1), R0 + r_outer * (shift + 1)
    first(edges) <= lo < hi <= last(edges) || error("the bins do not cover the section")
    all(>(0), diff(collect(edges))) || error("expected increasing bin edges")

    function angle(r, R)
        y = (R - R0) / r - shift
        y <= -1 && return Float64(π)
        y >= 1 && return 0.0
        # Invert y = c + δ (1 - c²) on -1 ≤ c ≤ 1, including δ = 0.
        a = y - triangularity
        c = 2a / (1 + sqrt(1 - 4triangularity * a))
        return acos(clamp(c, -1, 1))
    end
    function mass(r, left, right)
        iszero(r) && return 0.0
        a, b = angle(r, right), angle(r, left)
        a == b && return 0.0
        h = (b - a) / panels
        function integrand(θ)
            p = _annulus_section(section, R0, r, θ)
            return 2 * p.Z * (-p.Rθ) * p.R * exp((angular_velocity * p.R)^2 / (2temperature))
        end
        middle = sum(i -> (isodd(i) ? 4 : 2) * integrand(a + i * h), 1:(panels-1))
        return h * (integrand(a) + middle + integrand(b)) / 3
    end
    shares = map(1:(length(edges)-1)) do i
        left, right = edges[i], edges[i+1]
        mass(r_outer, left, right) - mass(r_inner, left, right)
    end
    return shares ./ sum(shares)
end
