using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, Random, Test
const EXT = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
const Q = Rational{BigInt}
function check(T, U)
    rng = Xoshiro(132)
    old, new = T[], T[]
    for _ = 1:50000
        a, b = reinterpret.(T, rand(rng, U, 2))
        isfinite(a) && isfinite(b) || continue
        push!(old, a)
        push!(new, b)
    end
    t = nextfloat(zero(T))
    for i = -256:256, j in (-257, -1, 0, 1, 257)
        push!(old, T(i) * t)
        push!(new, T(j) * t)
    end
    for power = (exponent(floatmin(T))+1):exponent(floatmax(T))
        x = ldexp(one(T), power)
        gap = eps(x) / 2
        for y in (gap, -gap, gap / 2, -gap / 2), a in (-x, x)
            push!(old, y)
            push!(new, a)
        end
    end
    exact = Q.(new) .- Q.(old)
    for scale in (one(T), T(1.25), T(3))
        reference = T.(exact ./ Q(scale))
        ok = isfinite.(reference) .& (.!iszero.(reference) .| iszero.(exact))
        a, b = old[ok], new[ok]
        dst = similar(a, Complex{T})
        EXT._pencil_density_difference!(dst, a, b, scale)
        @test isequal(dst, Complex{T}.(reference[ok]))
        for i in findall(.!ok)
            @test_throws ArgumentError EXT._pencil_density_difference!(
                similar(dst, 1),
                old[i:i],
                new[i:i],
                scale,
            )
        end
        println((; T, scale, matched = count(ok), rejected = count(.!ok)))
    end
end
@testset "Pencil source normalization" begin
    check(Float32, UInt32)
    check(Float64, UInt64)
end
