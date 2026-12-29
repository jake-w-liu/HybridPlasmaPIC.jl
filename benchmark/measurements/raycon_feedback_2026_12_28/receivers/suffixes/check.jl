using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@testset "Exact lower bound from two-ring dynamic program" begin
    n = 0
    for row in eachline(stdin)
        steps, mapped, needed, bals... = parse.(Int, split(row))
        waiting = permutedims(reshape(Q.(bals), 3, 2, 1), (3, 2, 1))
        check(limit) = H._tah_ion_rf_pending_bounds(waiting, Q(mapped), steps; site_limit = limit)
        if needed < 0
            @test_throws ArgumentError check(6)
        else
            @test check(needed) === nothing
            if needed > 0
                @test_throws ArgumentError check(needed - 1)
            end
        end
        n += 1
    end
    @test n == 5 * 4^6 * 4
end
