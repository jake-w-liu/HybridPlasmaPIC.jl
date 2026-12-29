using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC

function sweep(T, n, m, l, R0)
    g = ToroidalGrid(R0, 1, n, m, l; T)
    weights = H._tg_weights(g)
    count = 0
    worst = 0.0
    for r in (0.0, 1e-8, 1e-5, g.dr / 4, g.dr / 2, g.dr, 0.49, 0.72, 0.89, 0.9999),
        tt in (0.0, 0.5, 1.25, 1.5, 2.75, m / 2 - 0.25, m / 2, m / 2 + 0.25, m - 0.01, m - 0.5),
        pp in (0.0, 0.5, l - 0.01)

        point = to_cartesian(g, r, tt * g.dθ, pp * g.dφ)
        shape = H._tg_shape(g, point, weights)
        total = H._tg_reduce(0.0, g, shape, weights) do total, cell, fraction
            @assert T === typeof(fraction)
            @assert isfinite(fraction) && 0 <= fraction <= 1
            @assert 1 <= cell[1] <= n && 1 <= cell[2] <= m && 1 <= cell[3] <= l
            total + Float64(fraction)
        end
        count += 1
        worst = max(worst, abs(total - 1))
    end
    @test worst <= max(8eps(T), 64eps() * m)
    return count, worst
end
@testset "All shape branches, first and last half cell, seams and thin central hole" begin
    for T in (Float32, Float64)
        n = 0
        e = 0.0
        for a in (3, 5, 9), b in (3, 4, 5, 8, 13, 64, 65, 4097), r in (1.000001, 3.5, 64)
            count, worst = sweep(T, a, b, 7, r)
            n += count
            e = max(e, worst)
        end
        println(T, " ", n, " points, worst sum error ", e)
    end
end
