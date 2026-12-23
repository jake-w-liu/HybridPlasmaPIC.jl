# The current across a closed line that clouds leave on its nodes along their paths.
using HybridPlasmaPIC, Test, Main.TestSupport
using Random: Xoshiro
include("support/yee_cloud.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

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

function across(species, new, velocity, g, shape, dt)
    n, h, a = g.n[1], cell(g), half_width(shape)
    total(c, j) =
        sum(zip(species, new)) do (ps, finish)
            carried = Q(ps.q) * Q(dt) / Q(g.dx[1]) .* Q.(ps.weight) .* Q.(velocity[c])
            sum(carried .* mean_weight.(Q.(ps.x[1]), Q.(finish), j, n, h, a))
        end
    # The conducting walls carry no current of the grid.
    return [[Q(0); [total(c, j) for j = 1:(n-1)]; Q(0)] for c = 2:3]
end

@testset "Current of $T clouds of half width $width" for T in (Float32, Float64),
    width in (0.05, 0.3, 0.66, 1.5, 40)

    g, shape = YeeGrid((5,), (T(3.3),)), YeeTriangularCloud(T(width))
    # From a wall, onto a wall, at rest, within a cell and over several cells in both directions.
    old, new = T[0, 0.4, 1.32, 1.7, 2.9, 3.3], T[0.1, 0, 1.32, 1.75, 0.3, 0.2]
    species = map((1.5, -0.7)) do q
        ps = ParticleSet{1,T}(6; q, m = 1)
        ps.x[1] .= old
        ps.weight .= (1:6) ./ T(7)
        ps.v[2] .= T[0.3, 1, -2, 0, 1, 0.7]
        ps.v[3] .= T[1, 0, 0.1, 5, 3, -1]
        ps
    end
    ends, dt = (new, reverse(new)), T(0.1)
    out = ntuple(c -> fill(T(7), c == 1 ? 5 : 6), 3)
    starts = map(ps -> ps.x[1], species)
    H._yee_transverse_impulse!(out, species, species, g, shape, dt, starts, ends)
    @test all(==(7), out[1])
    @test [out[2], out[3]] == map(j -> T.(j), across(species, ends, species[1].v, g, shape, dt))

    # Exact places, such as the times of contacts give, lead to the same current.
    exact(places) = map(x -> Q.(x), places)
    again = map(copy, out)
    H._yee_transverse_impulse!(again, species, species, g, shape, dt, exact(starts), exact(ends))
    @test again == out
end

@testset "Sums over many flights stay short" begin
    g, shape, rng = YeeGrid((5,), (3.3,)), YeeTriangularCloud(0.3), Xoshiro(1)
    path, sums = H._YeeCloudPath(g, shape), H._YeeTransverseSums(5)
    for _ = 1:50
        # Each flight crosses the middle of the line and needs a quotient of its own.
        x, y = 1.6 * rand(rng), 1.7 + 1.6 * rand(rng)
        H._yee_add_transverse_segment!(number -> (number(x), number(1.0)), sums, path, x, y)
    end
    @test all(iszero, reduce(vcat, sums.rest))
    @test all(s -> ispow2(denominator(H._exact_rational(s))), reduce(vcat, sums.short))
end

@testset "Currents beyond the range of ordinary products" begin
    g, shape = YeeGrid((4,), (1.0,)), YeeTriangularCloud(0.25)
    ps = ParticleSet{1,Float64}(1; q = 1e-200, m = 1)
    ps.x[1][1], ps.v[2][1], ps.v[3][1] = 0.3, 1e-120, 1e250
    # The current along y is too small for the certified numbers, and exact ones replace them.
    ps.weight[1] = 1e20
    out, finish = (zeros(4), zeros(5), zeros(5)), [0.6]
    deposit() = H._yee_transverse_impulse!(out, (ps,), (ps,), g, shape, 1.0, (ps.x[1],), (finish,))
    deposit()
    known = across((ps,), (finish,), ps.v, g, shape, 1.0)
    @test [out[2], out[3]] == map(j -> Float64.(j), known)
    ps.q = 1e200
    check_inputs("impulse does not round finite" => deposit)
end
