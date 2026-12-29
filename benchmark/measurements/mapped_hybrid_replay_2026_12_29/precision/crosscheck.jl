module AuditCross
include("reference.jl")
function compare(T)
    rng = Xoshiro(82513)
    g0 = ldexp(one(T), precision(T))
    # Compare interpolated radial fluxes and angular secants in 512-bit arithmetic.
    @testset "Rings and angular seams $T" begin
        for n = 3:7
            dims = (n, 5, 4)
            for (R, a, mode) in (
                (3, 1, 0),
                (3e6, 1e6, 1),
                (16floatmin(T), 8floatmin(T), 2),
                (T(0.53) * floatmax(T), T(0.45) * floatmax(T), 3),
            )
                g = ToroidalGrid(R, a, dims...; T)
                vals = ntuple(3) do d
                    if mode == 2
                        nextfloat(zero(T)) .* rand(rng, -16:16, dims)
                    else
                        scale =
                            mode == 1 ? T(0.75) * floatmax(T) :
                            mode == 3 ? floatmax(T) / 32 : one(T)
                        (T(2) .* rand(rng, T, dims) .- 1) .* scale
                    end
                end
                result = metric_divergence(g, vals...)
                expected = [divref(g, vals..., i, j, k) for i = 1:n, j = 1:5, k = 1:4]
                err = maximum(abs, result .- expected) / maximum(abs, expected)
                @test err <= 128eps(T)
                if err > 128eps(T)
                    @show T n mode err
                end
            end
        end
    end
    @testset "Cartesian offset at a resolved axis $T" begin
        # The exact numerator remains informative when R and R0 agree to working precision.
        powers = T == Float32 ? (-50, -10, 0, 24, 60, 100) : (-300, -10, 0, 53, 200, 350)
        for exp in powers, counter = 1:120
            R = ldexp(one(T), exp)
            x = R * (T(1) + eps(T) * rand(rng, -8:8))
            y = R * ldexp(one(T), rand(rng, -precision(T):-1))
            seen = H._tg_major_offset(R, x, y)
            exact = T((B(x)^2 + B(y)^2 - B(R)^2) / (hypot(B(x), B(y)) + B(R)))
            @test isapprox(seen, exact; rtol = 4eps(T), atol = nextfloat(zero(T)))
        end
    end
    @testset "Annulus admission from exact Cartesian owner $T" begin
        for kappa in (T(1), T(1.5)), R in (T(3), g0 / 256)
            m = ToroidalAnnulusGrid(
                (3, 5, 3);
                R0 = R,
                r_inner = 0.5,
                r_outer = 1,
                T,
                elongation = kappa,
            )
            for xi in (zero(T), T(0.25), T(0.5)),
                u in (T(0.04), T(0.475), T(0.75)),
                v in (T(0), T(0.16), T(0.84))

                point = to_cartesian(m, (xi, u, v))
                x, y, z = map(B, point)
                dist = hypot(hypot(x, y) - B(R), z / B(kappa))
                if B(0.5) <= dist <= B(1)
                    @test to_logical(m, point)[1] == T(dist - 0.5)
                else
                    @test_throws ArgumentError to_logical(m, point)
                end
            end
        end
    end
end
setprecision(BigFloat, 512) do
    for T in (Float32, Float64)
        compare(T)
    end
end
end
