using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
@testset "Plane shift exactness and scratch isolation" for T in (Float32, Float64),
    n in ((7, 5), (5, 7, 9))

    Q = Rational{BigInt}
    for d = 1:length(n)
        data = zeros(T, n)
        for j in axes(data, d)
            level = (T(2)^precision(T), -one(T), zero(T), one(T), -floatmax(T) / 4)[mod1(j, 5)]
            plane = selectdim(data, d, j)
            fill!(plane, level)
            plane[end] = j == 4 ? prevfloat(T(0.5)) : nextfloat(level)
        end
        opening = copy(data)
        out = H._implicit_em_curl_input!(fill(T(NaN), n), data, Val(d))
        @test data == opening
        @test out !== data
        @test all(isfinite, out)
        for j in axes(data, d)
            a = selectdim(data, d, j)
            b = selectdim(out, d, j)
            @test length(unique(Q.(a) .- Q.(b))) == 1
            @test first(a) == first(b) || iszero(first(b))
        end
    end
end
