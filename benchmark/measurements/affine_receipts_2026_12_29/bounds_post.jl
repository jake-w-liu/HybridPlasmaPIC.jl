include("bounds_pre.jl")
@testset "MPFR against independent wide radical" begin
    cases = (
        (Q(1), Q(1), Q(2)),
        (Q(-1), Q(1), Q(2)),
        (Q(3), Q(-2), Q(1, 3)),
        (-pow2(900), pow2(900), 1 - pow2(-2400)),
        (pow2(900), -pow2(900), 1 - pow2(-2400)),
        (Q(13, 17), Q(-4, 5), Q(81, 100)),
        (pow2(-124), -pow2(-124), 1 + pow2(-2400)),
    )
    for (a, b, c) in cases, bits in (24, 90, 255)
        ref = setprecision(BigFloat, 6700) do
            BigFloat(a) + BigFloat(b) / sqrt(BigFloat(c))
        end
        for mode in (RoundNearest, RoundUp, RoundDown, RoundToZero, RoundFromZero)
            expected = BigFloat(ref, mode; precision = bits)
            actual = setprecision(BigFloat, bits) do
                setrounding(BigFloat, mode) do
                    H._round_inverse_root_sum(BigFloat, a, b, c, "test")
                end
            end
            @test actual == expected && precision(actual) == bits
        end
    end
end
include(joinpath(pwd(), "test/support/TestSupport.jl"))
module Exact
using Test
@testset "Final exact primitives" begin
    include(joinpath(pwd(), "test/utils/exact_arithmetic.jl"))
end
end
module LastMPFR
include("compact_pre.jl")
end
module LastIEEE
include("primitive.jl")
end
module LastPhysics
include("physics.jl")
end
