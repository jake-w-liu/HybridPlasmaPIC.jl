using HybridPlasmaPIC, Test

@testset "normalization SI <-> normalized" begin
    kinds = (:length, :time, :velocity, :magnetic, :electric, :density, :current, :pressure)
    u = PlasmaUnits(n0 = 1e6, B0 = 5e-9, mi = 1.6726e-27)  # solar-wind-ish

    # Derived scales, recomputed independently from the definitions.
    vA = u.B0 / sqrt(u.mu0 * u.n0 * u.mi)
    Ωci = u.e * u.B0 / u.mi
    di = vA / Ωci
    @test alfven_speed(u) == vA
    @test gyrofrequency(u) == Ωci
    @test inertial_length(u) == di
    @test vA ≈ 1.087e5 rtol = 1e-2   # sanity: ~100 km/s

    # to_SI of a unit normalized value is the reference scale.
    @test to_SI(1.0, :velocity, u) == vA
    @test to_SI(1.0, :length, u) == di
    @test to_SI(1.0, :magnetic, u) == u.B0
    @test to_SI(1.0, :time, u) == 1 / Ωci
    @test to_SI(1.0, :density, u) == u.n0
    @test to_SI(1.0, :electric, u) == vA * u.B0
    @test to_SI(1.0, :current, u) == u.B0 / (u.mu0 * di)
    @test to_SI(1.0, :pressure, u) == u.B0^2 / u.mu0

    # Scalar and array round trips in both directions.
    xs = [0.0, 1.0, -3.7, 4.2e12]
    for kind in kinds
        for x in xs
            @test to_normalized(to_SI(x, kind, u), kind, u) ≈ x rtol = 1e-12
            @test to_SI(to_normalized(x, kind, u), kind, u) ≈ x rtol = 1e-12
        end
        si = to_SI(xs, kind, u)
        @test si isa AbstractArray
        @test to_normalized(si, kind, u) ≈ xs rtol = 1e-12
    end

    @test_throws ArgumentError to_SI(1.0, :bogus, u)
    @test_throws ArgumentError to_normalized(1.0, :foobar, u)

    # Reference scales must be finite and positive.
    @test_throws ArgumentError PlasmaUnits(n0 = 0.0, B0 = 5e-9, mi = 1.6726e-27)
    @test_throws ArgumentError PlasmaUnits(n0 = NaN, B0 = 5e-9, mi = 1.6726e-27)
    @test_throws ArgumentError PlasmaUnits(n0 = 1e6, B0 = -5e-9, mi = 1.6726e-27)
    @test_throws ArgumentError PlasmaUnits(n0 = 1e6, B0 = 5e-9, mi = 0.0)

    ui = PlasmaUnits(n0 = 1, B0 = 5e-9, mi = 1.6726e-27)  # mixed Int/Float promotes
    @test ui isa PlasmaUnits{Float64}
    @test ui.n0 == 1.0
end
