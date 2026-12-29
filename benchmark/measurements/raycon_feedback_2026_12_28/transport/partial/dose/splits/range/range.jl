using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
@assert startswith(pathof(H), pwd())
@show VERSION pathof(H) Threads.nthreads()
@testset "Absolute power with independent species ledgers" begin
    setprecision(BigFloat, 320) do
        counts = zeros(Int, 2)
        for x in (
                -700.0,
                -601.5,
                -32.0,
                0.0,
                1.5,
                210.0,
                699.0,
                708.95,
                709.74,
                710.0,
                712.0,
                715.0,
                720.0,
            ),
            gap in (1e-7, 0.25, 2.0, 100.0),
            size in (1, 2, 4, 8, 16, 64),
            prior in (0.0, 0.5, 1e308),
            amount in (15 // 16, 17 // 16)

            y = x - gap
            exact = exp(big(x)) - exp(big(y))
            share = Float64(exact * amount / size)
            isfinite(share) || continue
            before = [prior; zeros(size)]
            after = [prior; fill(share, size)]
            record = (; lnP = [x, y], dep = hcat(before, after))
            allowed = big(share) * size <= exact
            counts[1+allowed] += 1
            if allowed
                @test H._tah_ray_dose_limit(record, 1, 2) === nothing
            else
                @test_throws "segment tube power loss" H._tah_ray_dose_limit(record, 1, 2)
            end
        end
        @show counts Sys.maxrss()
    end
end
