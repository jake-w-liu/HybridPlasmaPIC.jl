# The equations of the hybrid model on a small periodic grid, written with plain matrices.
using LinearAlgebra
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const CELLS, LENGTHS = (5, 3), (5 / 8, 1 / 2)
const SPACING = LENGTHS ./ CELLS
const VOLUME = prod(SPACING)

# Scalar fields are vectors over the nodes, and vector fields have a column for each component.
# The derivative is that of the trigonometric interpolant through an odd number of nodes.
derivative(n, L) = [j == k ? 0.0 : pi / L * cospi(j - k) / sinpi((j - k) / n) for j = 1:n, k = 1:n]
const DX = kron(I(3), derivative(5, LENGTHS[1]))
const DY = kron(derivative(3, LENGTHS[2]), I(5))
gradient(f) = hcat(DX * f, DY * f, zero(f))
divergence(F) = DX * F[:, 1] + DY * F[:, 2]
curl(F) = hcat(DY * F[:, 3], -DX * F[:, 3], DX * F[:, 2] - DY * F[:, 1])
dots(a, b) = vec(sum(a .* b; dims = 2))
function crossed(a, b)
    return stack(((2, 3), (3, 1), (1, 2))) do (c, d)
        a[:, c] .* b[:, d] - a[:, d] .* b[:, c]
    end
end

# Share of a spline cloud in a node at a distance of r cells.
share(::CIC, r) = max(0, 1 - r)
share(::PCS, r) = r < 1 ? 2 / 3 - r^2 + r^3 / 2 : max(0, 2 - r)^3 / 6
# Shares of each particle (column) in all nodes, which lie at multiples of the spacing.
function clouds(shape, positions)
    function axis(s, d)
        node(j) = sum(m -> share(shape, abs(s / SPACING[d] - j + m * CELLS[d])), -2:2)
        return map(node, 0:(CELLS[d]-1))
    end
    return stack(kron(axis(y, 2), axis(x, 1)) for (x, y) in eachrow(positions))
end

# Heat flux -q/(1 + |q|/cap) with q = s*A*grad(T), where the conductivity is A = k1 along B and k2
# across it, s = (T/T0)^(5/2), and the cap is 0.4*sqrt(2/pi)*p*sqrt(T/m).
heat_flux(closure, p, T, B) = zero(B)
function heat_flux(c::FieldAlignedConductingElectrons, p, T, B)
    along = dots(B, gradient(T)) ./ dots(B, B) .* B
    return -c.κ_parallel * along - c.κ_perpendicular * (gradient(T) - along)
end
function heat_flux(c::FieldAlignedSpitzerConductingElectrons, p, T, B)
    along = dots(B, gradient(T)) ./ dots(B, B) .* B
    reference = c.κ_parallel * along + c.κ_perpendicular * (gradient(T) - along)
    q = (T / c.reference_temperature) .^ (5 / 2) .* reference
    cap = 0.4 * sqrt(2 / pi) * p .* sqrt.(T / c.electron_mass)
    return -q ./ (1 .+ sqrt.(dots(q, q)) ./ cap)
end

# Current J, electron velocity w = (M - J)/n, force of the pressure, electric field that moves the
# ions E = -w x B - force/n, the whole field E + eta*J - etaH*laplacian(J), and the rates of the
# evolving pressures.
function electrons(model, n, M, B, p)
    closure, J = model.closure, curl(B)
    w = (M - J) ./ n
    if closure isa IsothermalElectrons
        force, rate = closure.Te * gradient(n), p
    elseif closure isa EvolvingCGLElectrons
        # The tensor P = p1*I + (p2 - p1)*b*b' follows the unit vector b of B. The strain along b
        # is a = b'*grad(w)*b. It does the work of p2, and the strain across b that of p1.
        p1, p2, b = p[:, 1], p[:, 2], B ./ sqrt.(dots(B, B))
        row(c) = divergence((c .== [1 2]) .* p1 + (p2 - p1) .* b[:, c] .* b[:, 1:2])
        a = sum(c -> b[:, c] .* dots(b, gradient(w[:, c])), 1:3)
        force = stack(row, 1:3)
        across = -divergence(p1 .* w) - p1 .* (divergence(w) - a)
        rate = hcat(across, -divergence(p2 .* w) - 2 * p2 .* a)
    else
        # dp/dt = -w*grad(p) - g*p*div(w) + (g - 1)*(eta*J^2 - div(heat flux))
        p, T, g = p[:, 1], p[:, 1] ./ n, closure.γ
        force = gradient(p)
        heating = model.η * dots(J, J) + model.ηH * (dots(DX * J, DX * J) + dots(DY * J, DY * J))
        heating -= divergence(heat_flux(closure, p, T, B))
        rate = hcat(-dots(w, force) - g * p .* divergence(w) + (g - 1) * heating)
    end
    E = crossed(B, w) - force ./ n
    field = E + model.η * J - model.ηH * (DX^2 + DY^2) * J
    return (; J, w, E, field, force, rate)
end
