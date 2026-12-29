using HybridPlasmaPIC, Test, Random
H = HybridPlasmaPIC
@show VERSION pathof(H)
function probe(n)
    rng = Xoshiro(72)
    r(low = -125, high = 126) = ldexp(0.5f0 + rand(rng, Float32) / 2, rand(rng, low:high))
    Q = Rational{BigInt}
    errors = invalid = 0
    for i = 1:n
        L = i % 4 == 1 ? 8.0f0 : r()
        x = i % 3 == 0 ? 0.0f0 : Float32(rand(rng) * L)
        δ = 0.0
        for j = 1:4
            v = rand(rng, (-1, 1)) * r()
            dt = r()
            abs(Float64(x) + Float64(v) * dt) > floatmax(Float32) && continue
            y, d = H._espic_compensated_drift(x, δ, v, dt, L)
            original = iszero(y) && d < 0 ? L : y
            if H._from_exact(Float32, Q(original) + Q(d)) != original || !(0 <= y < L)
                invalid += 1
                invalid <= 3 && @show L x δ v dt y d
            end
            ideal = mod(Q(x) + Q(v) * Q(dt) + Q(δ), Q(L))
            high = H._from_exact(Float32, ideal)
            desired = high == L ? 0.0f0 : high
            if y != desired
                errors += 1
                errors <= 5 && @show L x δ v dt y d desired
            end
            x, δ = y, d
        end
    end
    @show n errors invalid
    @test errors == invalid == 0
end
probe(100000)
for x in (0.0f0, 0.25f0, 1.0f0, 4.0f0, prevfloat(8.0f0)),
    v in (1.0f0, -1.0f0, 2.0f0^-80, -2.0f0^-80)

    for L in (8.0f0, 10.0f0)
        δ = 0.0
        u = x
        for k = 1:64
            u, δ = H._espic_compensated_drift(u, δ, v, 1.0f0, L)
        end
        Q = Rational{BigInt}
        exact = mod(Q(x) + 64Q(v), Q(L))
        miss = rem(Q(u) + Q(δ) - exact, Q(L), RoundNearest)
        @test miss == 0
    end
end
