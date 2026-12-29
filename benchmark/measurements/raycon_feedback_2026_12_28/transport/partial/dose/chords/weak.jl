# Validate the represented absolute dose with independent 320-bit arithmetic.
using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const TICK = nextfloat(0.0)
@show VERSION Threads.nthreads() BLAS.get_num_threads()
@testset "Subnormal launches and rounded cumulative doses" begin
    setprecision(BigFloat, 320) do
        for x in (-745.0, -744.7, -744.0, -743.0, -739.0, -730.0, -720.0, -710.0, -708.5),
            n in (1, 2, 3, 8, 64),
            prior in (0.0, 2floatmin(), 1.0),
            gap in (1e-9, 0.05, 0.5, 4.0, 40.0)

            power = exp(x)
            @test issubnormal(power)
            # The fraction is evolved in the native logarithm before
            # multiplication by the represented segment launch.
            taken = Float64(-expm1(-BigFloat(gap)) * BigFloat(power) / n)
            first = fill(prior, n)
            final = first .+ taken
            record = (; lnP = [x, x - gap], dep = hcat(first, final))
            @test H._tah_ray_dose_limit(record, 1, 2) === nothing
            @test H._tah_ray_unlogged_remainder(record, 1, 2, x) <= x
            if iszero(prior)
                large = max(TICK * 8, 4power)
                excessive = (; record..., dep = hcat(first, fill(large, n)))
                @test_throws "segment tube power loss" H._tah_ray_dose_limit(excessive, 1, 2)
                @test_throws "inherited split power" H._tah_ray_unlogged_remainder(
                    excessive,
                    1,
                    2,
                    x,
                )
                @test_throws "segment tube power loss" H._tah_ray_dose_limit(
                    (; lnP = [x, x], dep = hcat(first, fill(large, n))),
                    1,
                    2,
                )
            end
        end
    end
end
@testset "Species switches across successive weak chords" begin
    for x in (-745.0, -743.0, -740.0, -725.0, -710.0),
        u in (-0.1, -0.5, -4.0, -20.0, -36.5),
        v in (prevfloat(u), u - 1e-9, u - 1.0),
        balance in (0.0, floatmin(), 1.0)

        a = zeros(3)
        b = H.Raycon._book_deposition!([-expm1(u), 0.0, u], a, 1:2, 0.0)
        c = H.Raycon._book_deposition!([b[1], exp(u) * -expm1(v - u), v], b, 1:2, 0.0)
        dep = hcat(a, b, c)[1:2, :] .* exp(x)
        dep[1, :] .+= balance
        @test H._tah_ray_dose_limit((; lnP = x .+ [0.0, u, v], dep), 1, 3) === nothing
    end
end
