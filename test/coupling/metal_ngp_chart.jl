# Exercise the arithmetic used in the Metal kernel without loading Metal.
using Test, Random
include("../../ext/metal_coupling_chart.jl")

@testset "Metal NGP image and midpoint arithmetic against rational geometry" begin
    Q = Rational{BigInt}
    rng = Xoshiro(266)
    scalar(bits) = reinterpret(Float32, bits)
    for (n, L) in (
        (1, nextfloat(0.0f0)),
        (2, 2floatmin(Float32)),
        (7, 1.0f0),
        (8, 8.0f0),
        (8, 8nextfloat(1.0f0)),
        (11, 0.1f0),
        (13, 1.5f0),
        (17, floatmax(Float32)),
        (2^24 + 4, 25165830.0f0),
        (Int(typemax(Int32)), 1.0f0),
    )
        h = L / n
        xs = Float32[0, -0.0, L, prevfloat(L), 0.5, 2.5+2eps(Float32), 25165826, floatmax(Float32)]
        for i in (0, 1, 2, n ÷ 2, n - 1)
            cut = Float32((Q(i) + 1 // 2) * Q(h))
            append!(xs, (prevfloat(cut), cut, nextfloat(cut)))
        end
        for i = 1:64
            push!(xs, scalar(rand(rng, UInt32(0):0x7f7fffff)))
        end
        for x in xs, value in (x, -x)
            isfinite(value) || continue
            exact = floor(Int, mod(Q(value), Q(L)) / Q(h) + 1 // 2)
            @test _metal_ngp_node(value, L, h) === UInt32(exact)
        end
    end
end

@testset "Seam offsets used by the Metal spline chart" begin
    L = 5.0f0
    for x in (-eps(Float32) / 8, prevfloat(-0.5f0), nextfloat(-0.5f0))
        @test _metal_spline_coordinate(x, L, 1.0f0, 0.0f0) === (x, true)
    end
    @test _metal_spline_coordinate(-0.5f0, L, 1.0f0, 0.0f0) == (4.5f0, true)
    @test _metal_spline_coordinate(-L, L, 1.0f0, 0.0f0) == (0.0f0, true)
    far = floatmax(Float32)
    @test _metal_spline_coordinate(far, L, 1.0f0, 0.0f0) == (mod(far, L), true)
end

@testset "A CIC coordinate lost before a normal contribution" begin
    h, m = 2.0f0^40, 2.0f0^100
    L = 4h
    Q = Rational{BigInt}
    for x in (2.0f0^-120, -2.0f0^-120)
        @test abs(Q(x) / Q(h)) * Q(m) == Q(2.0f0^-60)
        s, resolved = _metal_spline_coordinate(x, L, h, 0.0f0)
        @test iszero(s) && !resolved
    end
    for x in (2.0f0^-80, -2.0f0^-80, L, -L, 0.0f0, -0.0f0)
        s, resolved = _metal_spline_coordinate(x, L, h, 0.0f0)
        @test resolved && Q(s) == rem(Q(x), Q(L)) / Q(h)
    end
end
