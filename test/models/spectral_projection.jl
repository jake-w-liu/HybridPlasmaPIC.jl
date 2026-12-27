using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# The wave is longitudinal, has zero DC and no Nyquist mode, and
# its four-cell DFT needs only additions and powers of two.
@testset "Removing a longitudinal seed $D $T" for D = 1:3, T in (Float32, Float64)
    scale = T === Float64 ? ldexp(T(1 + 76 / 256), 57) : ldexp(T(1 + 70 / 256), 28)
    for d = 1:D
        n = ntuple(j -> d == j ? 4 : 2, D)
        g = FourierGrid(n, ntuple(_ -> one(T), D))
        v = T[0, scale, 0, -scale]
        seed = [v[I[d]] for I in CartesianIndices(n)]
        F = ntuple(j -> j == d ? seed : zeros(T, n), 3)
        zerocharge = zeros(T, n)
        rho = [T((0, 1, 0, -1)[I[d]]) for I in CartesianIndices(n)]
        @test all(iszero, H._spectral_divergence_project!(map(copy, F), nothing, g))
        @test all(iszero, H._spectral_divergence_project!(map(copy, F), zerocharge, g))
        @test all(
            iszero,
            H._empic_correct_current!(map(similar, F), F, zerocharge, zerocharge, g, T(0.25)),
        )
        exact = T(inv(Q(g.kvec[d][2])))
        expected = [T((-exact, 0, exact, 0)[I[d]]) for I in CartesianIndices(n)]
        @test H._spectral_divergence_project!(map(copy, F), rho, g)[d] == expected
        @test H._empic_correct_current!(map(similar, F), F, zerocharge, rho, g, T(0.25))[d] ==
              -4expected
    end
end

@testset "Oblique longitudinal and transverse components $T" for T in (Float32, Float64)
    # k=(k0,-k0,0) leaves both the z component and the (1,1,0)
    # component intact. Only the imaginary part is nearly longitudinal.
    k0 = T(2pi)
    k = (k0, -k0, zero(T))
    A = T(2)^precision(T)
    field = (complex(A, A), complex(A, -A), complex(-A, A))
    for dt in (one(T), T(0.25)), s in (zero(T), one(T), -one(T))
        value = H._spectral_project_mode(field, k, complex(s), dt)
        b = T(Q(s) / (2Q(k0) * Q(dt)))
        @test value == (complex(A, -b), complex(A, b), last(field))
    end
    @test H._spectral_project_mode(field, zero.(k), complex(one(T)), one(T)) === field
    large = floatmax(T)
    tiny = floatmin(T)
    # Forming the target alone would overflow, the final quotient fits.
    @test H._spectral_project_mode(field, (large, zero(T), zero(T)), complex(large), tiny) ==
          (complex(zero(T), -inv(tiny)), field[2], field[3])
    # The first division underflows and the second restores the scale.
    @test H._spectral_project_mode(field, (tiny, zero(T), zero(T)), complex(tiny), large)[1] ==
          complex(zero(T), -T(inv(Q(large))))
end

@testset "Nearly longitudinal modes at the scale of the transverse remainder $T $D" for T in (
        Float32,
        Float64,
    ),
    D in (2, 3)

    for exponent in (T === Float32 ? (-54, 0, 54) : (-500, 0, 500)),
        shift in (-3, -1, 0, 1, 3),
        sign in (-1, 1),
        d = 1:D

        k = ntuple(i -> T(pi) * T(i == 1 ? sign : i), D)
        a = ntuple(D) do j
            x = ldexp(k[j], exponent)
            complex(j == d ? nextfloat(x, shift) : x, -2x)
        end
        kz = Q.(k)
        az = Complex{Q}.(a)
        factor = sum(kz .* az) / sum(abs2, kz)
        expected = az .- kz .* factor
        actual = H._spectral_project_mode(a, k, zero(Complex{T}), one(T))
        scale = maximum(z -> max(abs(real(z)), abs(imag(z))), expected)
        @test all(zip(actual, expected)) do (v, e)
            δ = Complex{Q}(v) - e
            max(abs(real(δ)), abs(imag(δ))) <= 16Q(eps(T)) * scale
        end
    end
end
