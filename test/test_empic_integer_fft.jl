module EMPICIntegerTransformTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

@testset "Signed lattice products own their shifted limbs" begin
    scratch = (BigInt(), BigInt())
    x = complex((BigInt(1) << 200) + 3, BigInt(-11))
    y = complex(BigInt(-7), BigInt(15))
    inputs = deepcopy((x, y))
    products = [H._em_shift_product(a, b, 5, scratch) for a in (x, y), b in (x, y)]
    @test (x, y) == inputs
    for (i, a) in enumerate(inputs), (j, b) in enumerate(inputs)
        z = a * b
        @test products[i, j] == complex(fld(real(z), 32), fld(imag(z), 32))
    end
end

@testset "Integer spectral recovery on mixed and prime axes" begin
    # A translated complex impulse fixes phase, sign, axis order and inverse
    # normalization independently of any FFT implementation.
    for shape in ((5,), (3, 8), (4, 6, 2), (11,), (10, 3), (9, 1, 9), (10, 10))
        values = zeros(Complex{Q}, shape)
        point = CartesianIndex(map(n -> max(1, n - 1), shape))
        values[point] = complex(2, -3)
        modes = H._em_wide_transform(values, Float64, 0, false)
        for I in CartesianIndices(values)
            phase = sum((I[d] - 1) * (point[d] - 1) // shape[d] for d in eachindex(shape))
            expected = (2 - 3im) * cispi(-2 * Float64(mod(phase, 1)))
            @test ComplexF64(modes[I]) ≈ expected rtol = 16eps(Float64)
        end
        restored = H._em_wide_transform(modes, Float64, 0, true)
        @test ComplexF64.(restored) == ComplexF64.(values)
    end
end

@testset "Range-sensitive current keeps an ulp transverse to the diagonal" begin
    for T in (Float32, Float64), (a, b) in ((1, 1), (1, 2), (2, 1))
        g = FourierGrid((5, 5), (T(2π) / a, T(2π) / b))
        state = EMPIC(g, 0; n0 = zero(T))
        @test b .* g.kvec[1] == a .* g.kvec[2]
        # Every active mode of this zero-mean pattern has k parallel to
        # (a,b). Projection therefore removes the entire large common term.
        pattern = [T((1, -1, 0, 0, 0)[mod(i + j, 5)+1]) for i = 1:5, j = 1:5]
        for s in (floatmax(T) / 8, 8 * floatmin(T))
            u = nextfloat(a * s)
            v = b * s
            state.Jraw[1] .= u .* pattern
            state.Jraw[2] .= v .* pattern
            before = map(copy, state.Jraw)
            H._correct_current_continuity!(state, one(T))
            @test state.Jraw == before
            remainder = (b * Q(u) - a * Q(v)) / (a^2 + b^2)
            @test !iszero(remainder)
            for (field, coefficient) in zip(state.J, (b, -a, 0))
                expected = coefficient * remainder
                tolerance = 64 * Q(eps(T)) * abs(expected) + Q(nextfloat(zero(T))) / 2
                @test all(eachindex(field)) do i
                    abs(Q(field[i]) - expected * Q(pattern[i])) <= tolerance
                end
            end
            # The coupled fallback charges two nonzero forward and two
            # inverse transforms. Exhaustion must leave the output intact.
            policy = (extended_spectral_range = :integer_fft_v1, max_fft_calls = 4)
            meter = H._ec_meter(policy)
            output = ntuple(_ -> zeros(T, g.n), 3)
            args = (output, state.Jraw, state.rho_n, state.rho_np1, g, one(T))
            limited = H._ec_meter(merge(policy, (max_fft_calls = 1,)))
            @test_throws ArgumentError H._empic_correct_current!(args..., limited)
            @test limited.fft_calls == 1 && all(iszero, output)
            H._empic_correct_current!(args..., meter)
            @test meter.fft_calls == 4 && output == state.J

            # Swap to a transverse current. Its divergence vanishes exactly,
            # and the absent density change requires the unit denominator.
            state.J[1] .= (b * s) .* pattern
            state.J[2] .= (-a * s) .* pattern
            fill!(state.J[3], zero(T))
            @test iszero(charge_conservation_residual(state, one(T)))
            receipt = H._ec_meter(policy)
            @test iszero(
                H._em_continuity_scaled(g, state.rho_n, state.rho_np1, state.J, one(T), receipt),
            )
            @test iszero(receipt.continuity.scale) && receipt.fft_calls in (2, 3)
        end
    end
end
end
