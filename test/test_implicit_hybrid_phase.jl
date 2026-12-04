using Test
using HybridPlasmaPIC

@testset "Implicit hybrid completed clock admission" begin
    T = Float64
    z, o = zero(T), one(T)
    # Fixed residual/iteration fields after (step, time, dt) of a valid report.
    rest = (z, o, z, z, o, o, 0, 0, 2, 0, z, z, z, z, z, :represented_reservoir)
    report(time, count, h) = ImplicitHybridSolveReport(count, time, h, rest...)
    phase = HybridPlasmaPIC._implicit_hybrid_phase_values
    @test phase(true, o, 1, o, report(o, 1, o)) === nothing
    # Varying prior durations need not give time = step * last_dt.
    @test phase(true, T(3 / 2), 2, o, report(T(3 / 2), 2, o)) === nothing
    @test_throws ArgumentError phase(true, o, 1, T(2), report(o, 1, T(2)))
end
