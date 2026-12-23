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

# Current J, electron velocity w = (M - J)/n, force of the pressure, ideal electric field
# E = -w x B - force/n, the whole field with friction and -etaH*laplacian(J), and the rates of the
# evolving pressures. Each row (q, r, F) of `parts` contains the charge of an ion species and the
# density and flux of its charge. The electrons pull on a unit of this charge with the force
# -k*q*(F/r - w), where k = eta*n^2/sum(q*r), or eta*n/T^(3/2) for Coulomb collisions, and
# `pushes` are the fields without this force.
function electrons(model, n, M, B, p; parts = [(1, n, M)])
    closure, J = model.closure, curl(B)
    w = (M - J) ./ n
    if model isa CoulombHybridModel
        Te = closure isa IsothermalElectrons ? fill(closure.Te, length(n)) : p[:, 1] ./ n
        k = model.resistivity * n ./ sqrt.(Te .^ 3)
        # Viscous stress m*(S - 2/3*div(w)*I) with S = grad(w) + grad(w)', its force and its heat.
        slope, m = stack(c -> gradient(w[:, c]), 1:3), model.viscosity
        S(i, j) = slope[:, i, j] + slope[:, j, i] - (i == j) * 2 / 3 * divergence(w)
        viscous = m * stack(c -> divergence(hcat(S(1, c), S(2, c))), 1:3) ./ n
        viscous_heat = m * sum(slope[:, i, j] .* S(i, j) for i = 1:3, j = 1:3)
    else
        k = model.η * n .^ 2 ./ sum(q * r for (q, r, _) in parts)
        viscous, viscous_heat = zero(w), zeros(length(n))
    end
    slips = [ifelse.(r .> 0, F ./ r - w, 0.0) for (_, r, F) in parts]
    drags = [k * q .* slip for ((q, _, _), slip) in zip(parts, slips)]
    friction = sum(r .* drag for ((_, r, _), drag) in zip(parts, drags)) ./ n
    friction_heat = sum(q * r .* k .* dots(s, s) for ((q, r, _), s) in zip(parts, slips))
    friction_heat += viscous_heat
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
        # dp/dt = -w*grad(p) - g*p*div(w) + (g - 1)*(friction heat - div(heat flux))
        p, T, g = p[:, 1], p[:, 1] ./ n, closure.γ
        force = gradient(p)
        heating = friction_heat + model.ηH * (dots(DX * J, DX * J) + dots(DY * J, DY * J))
        heating -= divergence(heat_flux(closure, p, T, B))
        rate = hcat(-dots(w, force) - g * p .* divergence(w) + (g - 1) * heating)
    end
    E = crossed(B, w) - force ./ n + viscous
    field = E + friction - model.ηH * (DX^2 + DY^2) * J
    pushes = [E + friction - drag for drag in drags]
    return (; J, w, E, field, pushes, force, rate, friction_heat)
end
