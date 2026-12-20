module TestRK4OriginalDuration
using HybridPlasmaPIC, Test
using Random: Xoshiro
include("yee_charge_oracle.jl")
const H = HybridPlasmaPIC
const O = YeeChargeOracle
const Q = Rational{BigInt}

# Complete original operands; the rounding-cell checker is independent of the
# production exact conversion and does not form a rounded RK coefficient.
# _RK4Affine is generic in the IEEE type, so Float64 represents the family.
function affine_reference(initial, h, rates, weights, divisor)
    total = sum(weight * Q(rate) for (rate, weight) in zip(rates, weights))
    return Q(initial) + Q(h) * total / divisor
end

@testset "RK4 original duration survives coefficient range loss" begin
    T = Float64
    rate = ldexp(one(T), 1000)
    @test isfinite(6 * rate)
    for quanta in (1, 3)
        h = T(quanta) * nextfloat(zero(T))
        for divisor in (1, 2)
            measured = H._RK4Affine(h, divisor)(zero(T), rate)
            @test O.rounded(measured, affine_reference(zero(T), h, (rate,), (1,), divisor))
            @test measured > zero(T)
        end
        measured = H._RK4Affine(h, 6)(zero(T), rate, rate, rate, rate)
        @test O.rounded(measured, Q(h) * Q(rate))
        @test measured > zero(T)
    end
end

@testset "RK4 complete affine products and signed weighted sums" begin
    T = Float64
    largest, quantum = floatmax(T), nextfloat(zero(T))
    h, rate = T(0.1), T(0.2)
    initial = -(h * rate)
    @test affine_reference(initial, h, (rate,), (1,), 1) != 0
    for (x, duration, k) in
        ((-largest, T(2), largest), (quantum, T(0.5), quantum), (initial, h, rate))
        measured = H._RK4Affine(duration, 1)(x, k)
        @test O.rounded(measured, affine_reference(x, duration, (k,), (1,), 1))
    end
    large = ldexp(one(T), 1000)
    for (x, duration, rates) in (
        (zero(T), one(T), (largest, largest, -largest, -largest)),
        (zero(T), one(T), (largest, largest / 2, -largest / 2, -prevfloat(largest))),
        (-largest, T(12), (largest, zero(T), zero(T), zero(T))),
        (zero(T), largest, (quantum, quantum, quantum, quantum)),
        (zero(T), one(T), (large, one(T), -large / 2, zero(T))),
    )
        measured = H._RK4Affine(duration, 6)(x, rates...)
        @test O.rounded(measured, affine_reference(x, duration, rates, (1, 2, 2, 1), 6))
    end
    @test H._RK4Affine(T(2), 1)(largest, largest) === T(Inf)
    @test H._RK4Affine(T(12), 6)(largest, largest, largest, largest, largest) === T(Inf)
    # Nonfinite inputs retain the original IEEE expression; no rational
    # conversion attempts to reinterpret an invalid physical rate.
    @test isnan(H._RK4Affine(zero(T), 2)(zero(T), T(Inf)))
    @test isnan(H._RK4Affine(one(T), 6)(zero(T), T(Inf), -T(Inf), zero(T), zero(T)))
end

@testset "Certified RK4 combination in $T" for T in (Float32, Float64)
    rng = Xoshiro(17)
    for (weights, divisor) in (((1,), 1), ((1,), 2), ((1, 2, 2, 1), 6))
        certified = 0
        for trial = 1:400
            h, x = T(exp2(-8 * rand(rng))), randn(rng, T)
            rates = map(_ -> T(exp2(trial % 8)) * randn(rng, T), weights)
            operation = H._RK4Affine(h, divisor)
            value, resolved = H._rk4_affine_certified(operation, x, rates, weights)
            reference = affine_reference(x, h, rates, weights, divisor)
            resolved && (certified += 1; @test O.rounded(value, reference))
            @test O.rounded(H._rk4_affine_exact(operation, x, rates, weights), reference)
        end
        @test certified >= 390
    end
    certify(x, h, rate) = H._rk4_affine_certified(H._RK4Affine(h, 1), x, (rate,), (1,))
    @test certify(zero(T), one(T), zero(T)) === (zero(T), true)
    # Exact ties between neighbors and complete cancellation need no rationals.
    @test certify(one(T), eps(T) / 2, one(T)) === (one(T), true)
    @test certify(nextfloat(one(T)), eps(T) / 2, one(T)) === (nextfloat(one(T), 2), true)
    @test certify(one(T), one(T), -one(T)) === (zero(T), true)
    # Range ends, and at Float32 a tie that a double-double rest decides, use rationals.
    T === Float64 && @test !last(certify(zero(T), floatmin(T), one(T)))
    rates = (T(6), zero(T), zero(T), T(6) * T(0x1p-40))
    second = H._RK4Affine(eps(T) / 2, 6)
    rounded = H._rk4_affine_certified(second, one(T), rates, (1, 2, 2, 1))
    # An unresolved value is never read.
    @test last(rounded) == (T === Float64)
    T === Float64 && @test first(rounded) === nextfloat(one(T))
    @test H._rk4_affine_exact(second, one(T), rates, (1, 2, 2, 1)) === nextfloat(one(T))
    @test !last(certify(one(T), one(T), T(Inf)))
    @test H._rk4_affine_exact(H._RK4Affine(eps(T) / 2, 1), one(T), (one(T),), (1,)) === one(T)
end

@testset "Ordinary RK4 scalar and fused-array expressions retain their bits" begin
    T = Float64
    h = T(0.125)
    initial = T[zero(T), -zero(T), 1, -2, 0.125, nextfloat(zero(T))]
    k1 = T[zero(T), -zero(T), 0.2, -0.2, 0.3, zero(T)]
    k2 = T[zero(T), -zero(T), 0.3, -0.3, 0.4, zero(T)]
    k3 = T[zero(T), -zero(T), 0.4, -0.4, 0.5, zero(T)]
    k4 = T[zero(T), -zero(T), 0.5, -0.5, 0.6, zero(T)]
    for divisor in (1, 2)
        operation = H._RK4Affine(h, divisor)
        native = @. initial + (h / divisor) * k1
        @test isequal(operation.(initial, k1), native)
        @test all(operation(x, r) === y for (x, r, y) in zip(initial, k1, native))
    end
    operation = H._RK4Affine(h, 6)
    native = @. initial + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    @test isequal(operation.(initial, k1, k2, k3, k4), native)
    @test all(
        operation(initial[i], k1[i], k2[i], k3[i], k4[i]) === native[i] for i in eachindex(initial)
    )
end

@testset "Public Ohmic RK4 heating completes overflowing finite rate sum" begin
    T = Float64
    g = FourierGrid((4,), (T(2pi),))
    ps = ParticleSet{1,T}(4)
    for i = 1:4
        ps.x[1][i] = T(i - 1) * g.dx[1]
    end
    set_density_weight!(ps, one(T), g)
    st = HybridStepper(g, HybridModel(TransportElectrons(T(2)); η = one(T)), NGP(), 4)
    amplitude = ldexp(one(T), 511)
    st.fields.B[2] .= amplitude .* T[1, 0, -1, 0]
    st.fields.B[3] .= amplitude .* T[0, 1, 0, -1]
    fill!(st.fields.pe, zero(T))
    init!(st, ps)
    @test all(a -> all(iszero, a), st.pressure_work.Eforce)
    initialB, initialp = map(copy, st.fields.B), copy(st.fields.pe)
    h = T(2) * floatmin(T)
    @test step!(st, ps, h) === st
    @test st.time[] === h && st.step[] == 1
    @test all(a -> all(isfinite, a), st.pressure_work.kp)
    k1, k2, k3, k4 = st.pressure_work.kp
    native_sum = @. k1 + 2 * k2 + 2 * k3 + k4
    @test all(!isfinite, native_sum)
    for i in eachindex(initialp)
        reference = affine_reference(initialp[i], h, (k1[i], k2[i], k3[i], k4[i]), (1, 2, 2, 1), 6)
        @test O.rounded(st.fields.pe[i], reference)
    end
    # Independent physical Beltrami rate: J=-k B, gamma-1=eta=1.
    physical = Q(h) * Q(g.kvec[1][2])^2 * Q(amplitude)^2
    @test all(p -> abs(Q(p) - physical) <= 64 * Q(eps(T)) * abs(physical), st.fields.pe)
    @test all(>(zero(T)), st.fields.pe)
    @test isequal(st.fields.B, initialB)
end

end
