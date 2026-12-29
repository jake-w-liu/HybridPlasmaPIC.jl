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
        @test _metal_spline_coordinate(x, L, 1.0f0, 0.0f0) === x
    end
    @test _metal_spline_coordinate(-0.5f0, L, 1.0f0, 0.0f0) == 4.5f0
    @test iszero(_metal_spline_coordinate(-L, L, 1.0f0, 0.0f0))
    @test _metal_spline_coordinate(floatmax(Float32), L, 1.0f0, 0.0f0) == mod(floatmax(Float32), L)
end
