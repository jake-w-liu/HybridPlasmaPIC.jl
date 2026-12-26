# Periodic particle positions in a half-open box.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

@testset "Positions move by whole periods into the half-open box" begin
    for T in (Float32, Float64)
        ps = ParticleSet{2,T}(5)
        # The periods of the box [-1, 3) x [0, 8) are 4 and 8.
        ps.x[1] .= (-1, 3, 2.5, -9.5, 101)
        ps.x[2] .= (8, -8, 0, 63.5, -0.25)
        @test apply_periodic!(ps, (-1, 0), (3, 8)) === ps
        @test ps.x == ([-1, -1, 2.5, 2.5, 1], [0, 0, 0, 7.5, 7.75])
        # The image just below the upper end rounds to that end, which is the lower end of
        # the next period. The first box reaches it in mod, the second one in the shift.
        ps.x[1] .= -nextfloat(zero(T))
        ps.x[2] .= prevfloat(one(T))
        apply_periodic!(ps, (0, 1), (1.0, 1.125))
        @test ps.x == (zeros(5), ones(5))
    end
    ps, line = ParticleSet{2,Float64}(1), ParticleSet{1,Float64}(1)
    ps.x[1] .= 5
    ps.x[2] .= NaN
    line.x[1] .= NaN
    check_inputs(
        "x[1][1] must be finite" => () -> apply_periodic!(line, (0,), (1,)),
        "x[2][1] must be finite" => () -> apply_periodic!(ps, (0, 0), (1, 1)),
        "hi[2] must be greater than lo[2]" => () -> apply_periodic!(ps, (0, 1), (1, 1)),
    )
    @test ps.x[1] == [5]
end

@testset "Periodic wrapping preserves the position relative to a shifted box in $T" for T in (
    Float32,
    Float64,
)
    ps = ParticleSet{1,T}(5)
    M = floatmax(T)
    for (lo, hi) in ((-M, M), (-M, -M / 2), (-M, M / 2), (T(0.25), T(1.25)))
        x = ps.x[1]
        x .= (hi, one(T), -M, M / 2, M)
        expected = map(x) do y
            z = T(Q(lo) + mod(Q(y) - Q(lo), Q(hi) - Q(lo)))
            return z == hi ? lo : z
        end
        apply_periodic!(ps, (lo,), (hi,))
        @test x == expected
        apply_periodic!(ps, (lo,), (hi,))
        @test x == expected
    end
    @test allocations(apply_periodic!, ps, (zero(T),), (one(T),)) == 0
    ps.x = (ps.weight,)
    @test_throws "must not alias" apply_periodic!(ps, (0,), (1,))
    @test all(isone, ps.weight)
    resize!(ps.x[1], 4)
    @test_throws "one-based axes" apply_periodic!(ps, (0,), (1,))
end

# An exact orbit is stored as a position in the box and a number of turns.
@testset "The represented lift reports the rounding of a wrapped position" begin
    tiny = 1 // big(2)^300
    cases = ((17 // 3, 1), (-17 // 3, -2), (9, 3), (-3, -1), (tiny, 0), (-tiny, 0))
    for T in (Float32, Float64), (ideal, turns) in cases
        image = H._periodic_represented_lift(Q(ideal), T(3))
        @test image.winding == turns
        @test image.wrapped isa T && 0 <= image.wrapped < 3
        @test image.lifted == Q(image.wrapped) + 3turns
        # Half a unit in the last place of a number below 4 is eps(T).
        @test image.defect == image.lifted - ideal && abs(image.defect) <= eps(T)
    end
    check_inputs(
        "finite positive period" => () -> H._periodic_represented_lift(Q(1), 0.0),
        "finite positive period" => () -> H._periodic_represented_lift(Q(1), Inf),
    )
end
