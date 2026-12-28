function seam_stencil!(status, out, x, d, n, shape)
    i = Int(CUDA.threadIdx().x)
    if i <= length(out)
        a, v = only(cu._cx_stencil(status, shape, (x,), i, (d,), (n,)))
        @inbounds out[i] = (a, v)
    end
    return nothing
end
function oracle(T, n, L, tail, shape)
    Q = Rational{BigInt}
    dx = T(L) / n
    s = (Q(L) + Q(tail)) / Q(dx)
    signed(z) =
        shape isa NGP ? (-1 // 2 <= z < 1 // 2 ? 1 : 0) :
        shape isa CIC ? max(1 - abs(z), 0) :
        shape isa TSC ? (abs(z) <= 1 // 2 ? 3 // 4 - z^2 : max(3 // 2 - abs(z), 0)^2 / 2) :
        abs(z) < 1 ? (4 - z^2 * (6 - 3abs(z))) / 6 : max(2 - abs(z), 0)^3 / 6
    return [Float64(signed(s - j)) for j = n-3:n+3]
end
@testset "Seam stencil image and tie controls" begin
    for (n, L, tails) in (
        (4, 4.0f0, [-2.0^-27, -2.0^-50, -2.0^-60]),
        (1 << 24, 2.0f0^24, [-0.5, -prevfloat(0.5), -2.0^-53]),
        (17, 1.0f0, [-2.0^-27, -2.0^-60]),
    )
        for (shape, m) in ((NGP(), 1), (CIC(), 2), (TSC(), 3), (PCS(), 4))
            status = resident(zeros(Int64, 3))
            x = (;
                coordinate = resident(zeros(Float32, length(tails))),
                residual = resident(tails),
                width = L,
            )
            out = resident(fill((Int(0), ntuple(_ -> 0.0, m)), length(tails)))
            CUDA.@cuda threads = 32 seam_stencil!(status, out, x, L / n, n, shape)
            @test iszero(Array(status))
            for ((base, v), t) in zip(Array(out), tails)
                expected = oracle(Float32, n, L, t, shape)
                actual = zeros(7)
                adjusted = base < n ÷ 2 ? base + n : base
                for k in eachindex(v)
                    actual[adjusted-n+3+k] = v[k]
                end
                @test all(isapprox.(actual, expected; rtol = 8eps(Float64), atol = 0.0))
            end
        end
    end
end
