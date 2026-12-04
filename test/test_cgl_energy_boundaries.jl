using HybridPlasmaPIC, Test
isdefined(@__MODULE__, :CGLEnergyRangeOracle) || include("cgl_energy_range_oracle.jl")

# Uses the independent CGLEnergyRangeOracle from cgl_energy_range_oracle.jl.
@testset "CGL finite-looking overflow midpoint and decisive tails" begin
    O = CGLEnergyRangeOracle
    g = FourierGrid((4,), (4.0,))
    n = zeros(4)
    B = (ones(4), zeros(4), zeros(4))
    c = CGLElectrons(1.0, 0.0, 1.0, 1.0)
    quarter = (floatmax(Float64) - prevfloat(floatmax(Float64))) / 4
    for tail in (prevfloat(quarter), quarter, nextfloat(quarter))
        n .= (floatmax(Float64), quarter, tail, 0.0)
        @test isfinite(O.ordinary(n, B, c, g.dx))
        @test O.rounded(electron_internal_energy(n, B, c, g), O.interval(n, B, c, g.dx)...)
    end
    n .= (1.0, ldexp(1.0, -precision(Float64)), nextfloat(0.0), 0.0)
    c = CGLElectrons(0.5, 0.0, 1.0, 1.0)
    @test O.ordinary(n, B, c, g.dx) === 0.5
    @test electron_internal_energy(n, B, c, g) === nextfloat(0.5)
    @test O.rounded(electron_internal_energy(n, B, c, g), O.interval(n, B, c, g.dx)...)
end

@testset "CGL complete signed populations across pressure and conversion overflow" begin
    O = CGLEnergyRangeOracle
    # With Float64 fields a Float32 closure overflows the density conversion and a
    # Float64 closure the pressure. Float32 fields with a Float64 closure keep the
    # pressure 2^301 finite in C but overflow its conversion to the field type.
    for (T, C, k) in ((Float64, Float32, 600), (Float64, Float64, 600), (Float32, Float64, 100)),
        sign in (-one(C), one(C))

        g = FourierGrid((4,), (T(4),))
        large = ldexp(one(T), k)
        n = T[large, -large, 1, 0]
        B = (ones(T, 4), zeros(T, 4), zeros(T, 4))
        c = CGLElectrons{C}(zero(C), C(2) * sign)
        @test isnan(O.ordinary(n, B, c, g.dx))
        @test electron_internal_energy(n, B, c, g) === T(sign)
        @test O.rounded(electron_internal_energy(n, B, c, g), O.interval(n, B, c, g.dx)...)
    end
end

@testset "CGL complete subnormal pressures with overflowing volume" begin
    O = CGLEnergyRangeOracle
    large = ldexp(1.0, exponent(floatmax(Float64)))
    g = FourierGrid((2, 2, 2), (large, large, large))
    n = fill(nextfloat(0.0), g.n)
    B = (ones(g.n), zeros(g.n), zeros(g.n))
    c = CGLElectrons(0.0, large, 1.0, 1.0)
    @test isinf(prod(g.dx))
    @test isnan(O.ordinary(n, B, c, g.dx))
    value = electron_internal_energy(n, B, c, g)
    @test isfinite(value) && value > 0
    @test O.rounded(value, O.interval(n, B, c, g.dx)...)
    fill!(n, 1.0)
    foreach(a -> fill!(a, 0.0), B)
    cold = CGLElectrons(1.0, 0.0, 1.0, 1.0)
    @test isnan(O.ordinary(n, B, cold, g.dx))
    @test electron_internal_energy(n, B, cold, g) === 0.0
    fill!(n, 0.0)
    @test electron_internal_energy(n, B, c, g) === 0.0
end
