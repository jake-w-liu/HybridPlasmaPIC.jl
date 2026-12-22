# Meshes, markers and test functions of the solid torus. The including file defines H.

disk(counts, T = Float64) = ToroidalSolidGrid(counts; R0 = 3, a = 1, T)

# The meridian [2,4] x [-1,1]. Facets in order: bottom, lower outer, upper outer, top, inner.
# Two of its vertices lie inside.
const BOX = ToroidalSolidGrid(
    [(2, -1), (4, -1), (4, 0), (4, 1), (2, 1), (3, 0), (2.5, 0.25)],
    [(6, 1, 2), (6, 2, 3), (6, 3, 4), (6, 4, 5), (6, 5, 7), (5, 1, 7), (1, 6, 7)];
    R0 = 3,
)

# Markers at places (R - 3, Z) with Cartesian velocities, which are multiplied by the scale.
function markers(places, velocity; q = 1, m = 1, weight = 1, scale = 1, turn = 0)
    p = ParticleSet{3,Float64}(length(places); q, m)
    for i in eachindex(places)
        p.x[1][i], p.x[2][i] = places[i]
        p.x[3][i] = turn
        for d = 1:3
            p.v[d][i] = scale * velocity[i][d]
        end
    end
    p.weight .= weight
    return p
end

corners(t, k) = map(i -> Float64.(t.meridian[i]), t.triangles[k])
centroid(t, k) = map(+, corners(t, k)...) ./ 3
mixture(weights, points) = reduce(.+, map((w, point) -> w .* point, weights, points))

# The final state and the change of the energy after equal steps over a time span.
function drift(fresh, energy, span, steps)
    st = fresh()
    before = energy(toroidal_solid_diagnostics(st))
    foreach(_ -> step!(st, span / steps), 1:steps)
    return st, Float64(energy(toroidal_solid_diagnostics(st)) - before)
end

# The integration points of a triangle in barycentric coordinates.
const POINTS = ((2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3))

# The test functions of the electric field at one point of triangle k, with their curls. All
# vectors have the components (R, phi, Z). Each vertex gives lambda/R along phi, and each edge
# from a to b gives lambda_a*grad(lambda_b) - lambda_b*grad(lambda_a) in the meridian. The
# volume is the part of the triangle that belongs to one of its three integration points.
function functions_at(t, k, lambda)
    nodes, v = t.triangles[k], corners(t, k)
    across(a, b) = a[1] * b[2] - a[2] * b[1]
    double = across(v[2] .- v[1], v[3] .- v[1])
    gradient = map(((2, 3), (3, 1), (1, 2))) do (i, j)
        return (v[i][2] - v[j][2], v[j][1] - v[i][1]) ./ double
    end
    R = 3 + sum(lambda .* first.(v))
    found = Dict{Any,Any}()
    for i = 1:3
        g, j = gradient[i], mod1(i + 1, 3)
        found[nodes[i]] = (value = [0, lambda[i] / R, 0], curl = [-g[2], 0, g[1]] ./ R)
        side, next = nodes[i] < nodes[j] ? 1 : -1, gradient[j]
        w = side .* (lambda[i] .* next .- lambda[j] .* g)
        turning = -2side * across(g, next)
        found[minmax(nodes[i], nodes[j])] = (value = [w[1], 0, w[2]], curl = [0, turning, 0])
    end
    return (; found, R, gradient, volume = pi * double * R / 3)
end

triangle_volume(t, k) = sum(lambda -> functions_at(t, k, lambda).volume, POINTS)

# Integrate a function of the triangle, the point and the test function over the torus, once for
# each test function. Those in `keys` vanish along the wall.
function tested(integrand, t, keys)
    total = Dict(key => 0.0 for key in keys)
    for k in eachindex(t.triangles), lambda in POINTS
        at = functions_at(t, k, lambda)
        for key in intersect(keys, Base.keys(at.found))
            total[key] += at.volume * integrand(k, lambda, at, at.found[key])
        end
    end
    return [total[key] for key in keys]
end

# A field with the given coefficients at a point, and the curl of such a field.
combined(at, part, keys, coefficients) = sum(
    getproperty(at.found[key], part) .* coefficients[i] for
    (i, key) in enumerate(keys) if haskey(at.found, key);
    init = zeros(3),
)

times(a, b) = [a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1]]
along(a, b) = sum(a .* b)
# The largest difference, as a part of the largest value.
gap(a, b) = maximum(abs, a .- b) / maximum(abs, b)
