# Compare modal arithmetic on identical coefficients, without FFT or IO.
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
function fillmodes(T, ::Val{D}, kind, n) where {D}
    return map(1:n) do i
        a = complex(T(mod(i, 17) - 8) / 8, T(mod(i, 11) - 5) / 8)
        k = ntuple(d -> kind == :axial && d > 1 ? zero(T) : T(d) * T(pi), D)
        v = ntuple(
            d ->
                kind == :longitudinal ? a * d :
                complex(T(mod(i * (2d + 1), 19) - 9) / 8, T(mod(i * (4d + 1), 23) - 11) / 8),
            D,
        )
        return (v, k, kind == :longitudinal ? zero(a) : a, T(0.125))
    end
end
function project!(out, input, mode)
    for i in eachindex(out)
        out[i] = H._spectral_project_mode(input[i]..., mode)
    end
    return out
end
function compare(T, D, kind)
    data = fillmodes(T, D, kind, 1024)
    out = map(first, data)
    for stable in (false, true)
        project!(out, data, Val(stable))
        @test all(v -> all(isfinite, v), out)
        if kind == :longitudinal && stable
            # Direction three uses represented 3π, which can differ
            # from three times the exact rational value of stored π.
            @test all(v -> all(z -> abs(z) <= 4eps(T), v), out)
        end
    end
    for round = 1:9
        for stable in (isodd(round) ? (false, true) : (true, false))
            mode = Val(stable)
            t = @timed project!(out, data, mode)
            println((; T, D, kind, round, stable, t.time, t.bytes, t.gctime))
        end
    end
end
@testset "Projection cost" begin
    for T in (Float32, Float64)
        compare(T, Val(1), :axial)
        for D in (Val(2), Val(3)), kind in (:axial, :mixed, :longitudinal)
            compare(T, D, kind)
        end
    end
end
