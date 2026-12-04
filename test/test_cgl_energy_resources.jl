using HybridPlasmaPIC, Test
isdefined(@__MODULE__, :CGLEnergyRangeOracle) || include("cgl_energy_range_oracle.jl")

@testset "CGL ordinary zero cells retain output and zero allocations" begin
    O = CGLEnergyRangeOracle
    for C in (Float32, Float64), kind in (:perpendicular_null, :zero_density)
        g = FourierGrid((256,), (1.0,))
        n = ones(256)
        B = (ones(256), zeros(256), zeros(256))
        B[1][1] = 0.0
        c = CGLElectrons(one(C), kind === :perpendicular_null ? zero(C) : one(C), one(C), one(C))
        kind === :zero_density && (n[1] = 0.0)
        before = map(copy, (n, B...))
        @test isequal(electron_internal_energy(n, B, c, g), O.ordinary(n, B, c, g.dx))
        @test O.allocated(n, B, c, g) == 0
        @test all(isequal.(before, (n, B...)))
    end
    g = FourierGrid((16,), (1.0,))
    B = (ones(16), zeros(16), zeros(16))
    B[1][1] = 0.0
    c = CGLElectrons(1.0, 0.0, 1.0, 1.0)
    for density in (Inf, -Inf, NaN)
        n = ones(16)
        n[1] = density
        # The existing zero-field perpendicular convention ignores this cell.
        @test isequal(electron_internal_energy(n, B, c, g), O.ordinary(n, B, c, g.dx))
    end
end

@testset "CGL positive bound retains large counts without overflow" begin
    Q = Rational{BigInt}
    for count in (1, 1 << 24, typemax(Int))
        spacing = 1.0 / count
        @test HybridPlasmaPIC._cgl_energy_positive_certified(1.0, (spacing,), count)
        # Two unit positive components in each of count cells give this exact
        # total. No huge array is represented by this count-arithmetic test.
        @test Q(floatmin(Float64)) <= 2Q(count) * Q(spacing) < Q(floatmax(Float64))
    end
    @test !HybridPlasmaPIC._cgl_energy_positive_certified(0.0, (1.0,), 1)
    @test !HybridPlasmaPIC._cgl_energy_positive_certified(1.0, (0.0,), 1)
    @test !HybridPlasmaPIC._cgl_energy_positive_certified(1.0, (1.0,), 0)
    @test !HybridPlasmaPIC._cgl_energy_positive_certified(floatmax(Float64), (1.0,), 1)
    @test !HybridPlasmaPIC._cgl_energy_positive_certified(floatmin(Float64), (1.0,), 1)
end

# Float32 fields: 1 << 22 cells exceed the p=24 normal-certificate count limit.
@testset "CGL positive grid above the signed-certificate count limit" begin
    T = Float32
    count = 1 << 22
    g = FourierGrid((count,), (one(T),))
    n = ones(T, count)
    B = (ones(T, count), zeros(T, count), zeros(T, count))
    c = CGLElectrons(one(T), one(T), one(T), one(T))
    value, absolute, normal, active, largest, nonnegative =
        HybridPlasmaPIC._cgl_energy_probe(n, B, c, g.dx, Val(true))
    @test normal && active && nonnegative
    @test !HybridPlasmaPIC._cgl_energy_normal_certified(value, absolute, count, T)
    @test HybridPlasmaPIC._cgl_energy_positive_certified(largest, g.dx, count)
    expected = CGLEnergyRangeOracle.ordinary(n, B, c, g.dx)
    @test expected === T(1.5)
    @test electron_internal_energy(n, B, c, g) === expected
    @test CGLEnergyRangeOracle.allocated(n, B, c, g) == 0
end
