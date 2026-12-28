module Approx
include(joinpath(pwd(), "src/utils/exact_arithmetic.jl"))
end
using Test
const Q = Rational{BigInt}
@testset "Equivalent BigFloat representations of ±1/3" begin
    setprecision(BigFloat, 90) do
        for mode in (RoundNearest, RoundDown, RoundUp, RoundFromZero, RoundToZero), s in (-1, 1)
            setrounding(BigFloat, mode) do
                calc(a, b, c) = Approx._round_inverse_root_sum(BigFloat, Q(a), Q(b), Q(c), "test")
                target = BigFloat(s) / 3
                a = calc(s // 3, 0, 1)
                b = calc(0, s, 9)
                c = calc(s, -2s, 9)
                println(
                    mode,
                    " ",
                    s,
                    "/3 via rational=",
                    a,
                    " pure radical=",
                    b,
                    " affine=",
                    c,
                    " expected=",
                    target,
                )
                @test a == target
                @test b == target
                @test c == target
            end
        end
    end
end
