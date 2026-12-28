using Random, Test
function check()
    rng = MersenneTwister(98317)
    old_errors = 0
    pass = 0
    Q = Rational{BigInt}
    for (n, lo, hi) in (
        (2, 1, 1),
        (2, 2, 2),
        (3, 2, 3),
        (7, 1, 6),
        (13, 2, 13),
        (17, 6, 10),
        (23, 15, 15),
        (4, 1, 2),
        (4, 3, 4),
        (19, 8, 15),
    )
        for power in (-420, 0, 420), m in (127, 128, 129, 513)
            period = ldexp(0.125 + rand(rng), power)
            dx = period / n
            accept(y) = 0 <= y < period && lo <= mod(floor(Int, y / dx), n) + 1 <= hi
            x = Float64[]
            while length(x) < m
                p = (lo - 1 + rand(rng) * (hi - lo + 1)) * dx
                accept(p) && push!(x, p)
            end
            for (k, p) in
                enumerate((prevfloat(period), 0.0, -0.0, prevfloat(hi * dx), (lo - 1) * dx))
                accept(p) && (x[k] = p)
            end
            v = dx .* (rand(rng, m) .- 0.5)
            v[1:3] = [0.0, -dx / 4, dx / 4]
            for (p, u) in zip(x, v)
                combined = p + u
                old =
                    combined < 0 ? combined + period :
                    combined >= period ? combined - period : combined
                old = old >= period ? 0.0 : old
                exact = Float64(mod(Q(p) + Q(u), Q(period)))
                exact = exact >= period ? 0.0 : exact
                wide = Float64(mod(BigFloat(p) + BigFloat(u), BigFloat(period)))
                wide = wide >= period ? 0.0 : wide
                @test exact == wide
                pass += 1
                old_errors += old != wide
            end
        end
    end
    println((; pass, old_errors, precision = precision(BigFloat)))
end
@testset "Route fixture, rational and independent high-precision host endpoints" begin
    setprecision(BigFloat, 512) do
        check()
    end
end
