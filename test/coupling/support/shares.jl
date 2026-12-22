# The share of each particle in each node of a periodic grid, as an exact fraction.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Share of a node at the signed distance r from the particle, in cells. A particle half way
# between two nodes belongs to the right one.
share(::NGP, r) = -1 // 2 < r <= 1 // 2
share(::CIC, r) = max(0, 1 - abs(r))
share(::TSC, r) = abs(r) <= 1 // 2 ? 3 // 4 - r^2 : max(0, 3 // 2 - abs(r))^2 / 2
share(::PCS, r) = abs(r) <= 1 ? 2 // 3 - r^2 + abs(r)^3 / 2 : max(0, 2 - abs(r))^3 / 6

# One row for each node and one column for each particle. A short axis meets several images.
function shares(shape, ps, g)
    axes = map(ps.x, g.L, g.n) do x, L, n
        places = mod.(Q.(x), Q(L)) .* n ./ Q(L)
        [sum(k -> Q(share(shape, i + k * n - s)), -2:2) for i = 0:(n-1), s in places]
    end
    nodes = vec(CartesianIndices(g.n))
    return [prod(map((a, i) -> a[i, p], axes, Tuple(I))) for I in nodes, p in eachindex(ps.weight)]
end
