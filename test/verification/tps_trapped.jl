# The stationary equilibrium of electrons trapped around a finite source.
using HybridPlasmaPIC: TPSTrapped as T
using Test

@testset "Stationary, current-neutral trapped source" begin
    s = T.reference_source()
    no_beam = T.reference_source(; beam_fraction = 0)
    flat = T.reference_source(; corrugation = 0)
    @test T.potential(flat, 0.0)[1] ≈ T.potential(s, 0.0)[1]
    @test abs(T.potential(flat, 1.0)[1] - T.potential(s, 1.0)[1]) > 0.05
    for x in (0.0, 3.98, 15.0)
        phi, grad, second = T.potential(s, x)
        @test T.potential(s, -x) == (phi, -grad, second)
        h = 1e-5
        @test (T.potential(s, x + h)[2] - T.potential(s, x - h)[2]) / (2h) ≈ second atol = 3e-8
        p = T.densities(s, x)
        @test p.ion ≈ p.electron - second / 52^2 atol = 1e-15
        @test p.electric ≈ -grad / 52^2
        @test p.ion > 0
        @test T.beam_parallel(s, x, 0.20) == T.beam_parallel(s, x, -0.20)
        @test T.beam_parallel(no_beam, x, 0.20) == 0
    end
    # Independent uniform laboratory-v trapezoid, including both counterstreams.
    v = range(-0.45, 0.45; length = 10001)
    fb = T.beam_parallel.(Ref(s), 0.0, v)
    @test sum(fb) * step(v) ≈ 0.005 atol = 5e-11
    @test abs(sum(fb .* v) * step(v)) < 1e-16
    @test T.densities(s, 0.0).electron ≈ 1.0 atol = 1e-8 # small tails of the two barriers
    @test T.densities(s, 100.0).electron ≈ 0.002 atol = 1e-14
    @test T.potential(s, floatmax(Float64)) == (0.0, 0.0, 0.0)
    @test_throws "x must be finite" T.potential(s, NaN)
    @test_throws "vx must be finite" T.beam_parallel(s, 0.0, Inf)
    @test_throws "invalid" T.reference_source(; beam_fraction = 0.999)
    @test_throws "invalid beam fraction" T.reference_source(; corrugation = -1.0)
    @test_throws "invalid beam fraction" T.reference_source(; atol = 0.0)
end
