module NativeDeviceFactorTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC

factor(ps) = H._validated_native_boris_qm(ps)

@testset "Native device quotient admission preserves original zero" begin
    T = Float64 # the admission is generic over the range-guarded formats
    sub = nextfloat(zero(T))
    for (q, m, expected) in (
        (zero(T), sub, zero(T)),
        (-zero(T), sub, -zero(T)),
        (-sub, sub, -one(T)),
        (floatmin(T), one(T), floatmin(T)),
        (T(3), T(2), T(1.5)),
    )
        @test isequal(factor(ParticleSet{1,T}(0; q, m)), expected)
    end
    # Quotient to signed zero, subnormal quotient, overflowing quotient, then
    # nonfinite charge, nonpositive mass and nonfinite mass with zero charge.
    for (q, m) in (
        (-sub, T(2)),
        (sub, one(T)),
        (-one(T), sub),
        (T(NaN), one(T)),
        (one(T), zero(T)),
        (one(T), -one(T)),
        (zero(T), T(Inf)),
    )
        @test_throws ArgumentError factor(ParticleSet{1,T}(0; q, m))
    end
end
end
