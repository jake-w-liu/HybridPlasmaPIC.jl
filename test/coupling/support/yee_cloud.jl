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
