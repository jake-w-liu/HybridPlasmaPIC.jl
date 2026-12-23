# Charge, current and pull of point charges and clouds on a closed line in exact arithmetic.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

half_width(::CIC) = Q(0)
half_width(cloud) = Q(cloud.half_width)

# A cloud of half width `a` has the density (a - |u|)/a². It is cut where it meets the ends of
# cell `e`, so that its product with a linear function is integrated exactly.
density(u, a) = (a - abs(u)) / a^2
function pieces(x, e, h, a)
    cuts = sort(unique([-a, 0, a, clamp(e * h - x, -a, a), clamp((e + 1) * h - x, -a, a)]))
    return zip(cuts[1:(end-1)], cuts[2:end])
end

"Part of a cloud at `x` that belongs to the nodes above cell `e`. Cells count from zero."
function above(x, e, h, a)
    rise(y) = clamp(y / h - e, 0, 1)
    iszero(a) && return rise(x)
    simpson(f, l, r) = (r - l) / 6 * (f(l) + 4f((l + r) / 2) + f(r))
    return sum(simpson(u -> density(u, a) * rise(x + u), l, r) for (l, r) in pieces(x, e, h, a))
end

"The change of `above` with the place."
function slope(x, e, h, a)
    inside(u) = e * h < x + u < (e + 1) * h
    middles = ((r - l, (l + r) / 2) for (l, r) in pieces(x, e, h, a))
    return sum(width * density(u, a) * inside(u) for (width, u) in middles) / h
end

cell(g) = Q(g.L[1]) / g.n[1]
function charge(g, species, shape)
    h, a, n = cell(g), half_width(shape), g.n[1]
    part(x, e) = e < 0 ? 1 : e == n ? 0 : above(x, e, h, a)
    node(ps, i) = sum(Q.(ps.weight) .* map(x -> part(Q(x), i - 1) - part(Q(x), i), ps.x[1]))
    return [sum(ps -> Q(ps.q) * node(ps, i), species; init = Q(0)) for i = 0:n]
end
function current(g, species, old, new, shape)
    h, a = cell(g), half_width(shape)
    moved(x, y, e) = above(Q(y), e, h, a) - above(Q(x), e, h, a)
    flux(ps, x, y, e) = Q(ps.q) * sum(Q.(ps.weight) .* moved.(x, y, e))
    total(e) = sum((flux(ps, x, y, e) for (ps, x, y) in zip(species, old, new)); init = Q(0))
    return total.(0:(g.n[1]-1))
end

"""
The mean weight of node `j` over a uniform flight. It is a cubic between the knots, where the
middle or an end of the cloud meets a node, and Simpson's rule integrates it exactly.
"""
function mean_weight(x, y, j, n, h, a)
    weight(z) = above(z, j - 1, h, a) - above(z, j, h, a)
    x == y && return weight(x)
    low, high = minmax(x, y)
    knots = [i * h + shift for i = 0:n for shift in (-a, 0, a)]
    cuts = sort(unique([low; high; filter(z -> low < z < high, knots)]))
    simpson(l, r) = (r - l) / 6 * (weight(l) + 4weight((l + r) / 2) + weight(r))
    return sum(simpson.(cuts[1:(end-1)], cuts[2:end])) / (high - low)
end

"The transverse currents on the nodes for flights from the places `old` to `new`."
function across(species, old, new, g, shape, dt)
    n, h, a = g.n[1], cell(g), half_width(shape)
    total(c, j) =
        sum(zip(species, old, new)) do (ps, start, finish)
            carried = Q(ps.q) * Q(dt) / Q(g.dx[1]) .* Q.(ps.weight) .* Q.(ps.v[c])
            sum(carried .* mean_weight.(Q.(start), Q.(finish), j, n, h, a))
        end
    # The conducting walls carry no current of the grid.
    return [[Q(0); [total(c, j) for j = 1:(n-1)]; Q(0)] for c = 2:3]
end
