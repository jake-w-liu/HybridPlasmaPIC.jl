module TestLinearCNRange
using HybridPlasmaPIC, Random, Test
include("whistler_allocation_record.jl")
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
dyadic(e) = e >= 0 ? (big(1) << e) // big(1) : big(1) // (big(1) << -e)
function reference(a, b)
    h = Q(a) * Q(b) / 2
    return ((1 - h^2) / (1 + h^2), -2h / (1 + h^2))
end
function check_components(actual, expected, T)
    @test real(actual) ≈ expected[1] rtol = 8eps(T) atol = 0
    @test imag(actual) ≈ expected[2] rtol = 8eps(T) atol = 0
end

@testset "Bounded exact dyadic comparisons and conversion" begin
    rng = MersenneTwister(5701)
    for index = 1:300
        a, b, c = BigInt.(rand(rng, UInt128, 3))
        ea, eb, ec = Int128.(rand(rng, -2000:2000, 3))
        @test sign(H._compare_scaled(a, ea, b, eb)) == sign(cmp(a * dyadic(ea), b * dyadic(eb)))
        @test sign(H._compare_scaled_sum(a, ea, b, eb, c, ec)) ==
              sign(cmp(a * dyadic(ea), b * dyadic(eb) + c * dyadic(ec)))
        if index <= 50
            ratio = (a + 1) // (b + 1)
            for T in (Float16, Float64), s in (-1, 1)
                @test isequal(
                    H._from_exact(T, s * ratio, ea),
                    H._from_exact(T, s * ratio * dyadic(ea)),
                )
            end
        end
    end
    huge = Int128(typemax(Int64)) * 4
    for base in (-huge, huge)
        @test H._compare_scaled(big(3), base, big(6), base - 1) == 0
        @test H._compare_scaled_sum(big(3), base, big(1), base + 1, big(1), base) == 0
        @test H._compare_scaled_sum(big(3), base, big(1), base + 1, big(1), -huge - 100) > 0
        @test H._compare_scaled_sum(big(1), base, big(1), base, big(1), -huge - 100) < 0
    end
    @test H._compare_scaled(big(0), huge, big(0), -huge) == 0
    @test H._compare_scaled_sum(big(0), huge, big(0), huge, big(1), -huge) < 0
end

# Float16 widens its quadrature residual to Float32; Float32 shares the Float64 path.
@testset "Finite linear CN components and compatibility" begin
    rng = MersenneTwister(7215)
    for T in (Float16, Float64)
        values = T[0, nextfloat(zero(T)), floatmin(T), sqrt(floatmin(T)), 0.125, prevfloat(one(T))]
        append!(values, T[1, nextfloat(one(T)), prevfloat(T(2)), 2, nextfloat(T(2)), 4])
        append!(values, T[sqrt(floatmax(T)), floatmax(T)])
        for a in values, b in values, s in (-1, 1)
            actual = cn_multiplier(s * a, b)
            @test typeof(actual) === Complex{T} && isfinite(actual)
            check_components(actual, T.(reference(s * a, b)), T)
        end
        for _ = 1:200
            a, b = T.(exp2.(rand(rng, 2) .* 20 .- 10))
            rand(rng, Bool) && (a = -a)
            check_components(cn_multiplier(a, b), T.(reference(a, b)), T)
        end
        for a in (zero(T), -zero(T)), b in (one(T), -one(T))
            @test isequal(cn_multiplier(a, b), complex(one(T), -a * b))
            @test isequal(cn_multiplier(b, a), complex(one(T), -a * b))
        end
        for a in (T(Inf), T(-Inf), T(NaN)), b in (zero(T), one(T))
            @test isequal(cn_multiplier(a, b), (1 - im * a * b / 2) / (1 + im * a * b / 2))
        end
    end
    for I in (Int8, Int64, UInt128), (a, b) in ((typemax(I), I(2)), (I(2), typemax(I)))
        actual = cn_multiplier(a, b)
        @test actual isa ComplexF64
        check_components(actual, Float64.(reference(a, b)), Float64)
    end
    for (a, b) in (
        (-2, UInt128(3)),
        (UInt128(3), -2),
        (3 // 5, 0.25f0),
        (0.25f0, 3 // 5),
        (big(3), big(2)),
        (typemax(UInt128), -2),
    )
        actual = cn_multiplier(a, b)
        T = typeof(float(zero(promote_type(typeof(a), typeof(b)))))
        @test typeof(actual) === Complex{T}
        check_components(actual, map(x -> H._from_exact(T, x), reference(a, b)), T)
    end
    for I in (Int8, UInt64, BigInt)
        a, b = I(1) // I(2), I(3) // I(4)
        @test cn_multiplier(a, b) == complex(reference(a, b)...)
        if I !== BigInt
            for (a, b) in ((typemax(I) // I(1), I(2) // I(1)), (I(1) // typemax(I), I(2) // I(1)))
                @test cn_multiplier(a, b) == complex(reference(a, b)...)
            end
        end
    end
    @test cn_multiplier(3 // 2, 1 // 8) isa Complex{Rational{Int}}
    @test cn_multiplier(typemax(Int) // 1, 2 // 1) isa Complex{Rational{BigInt}}
end

# The unchanged ordinary arithmetic remains byte-for-byte compatible, while
# corrected cancellation/range regions above use an independent component oracle.
scalar_bytes(a, b) = @allocated cn_multiplier(a, b)
legacy_scalar(a, b) = (1 - im * a * b / 2) / (1 + im * a * b / 2)
legacy_scalar_bytes(a, b) = @allocated legacy_scalar(a, b)
function allocation_free(a, b)
    scalar_bytes(a, b)
    @test scalar_bytes(a, b) == 0
end
packet_record(n, B0, n0, L) =
    allocation_record(() -> run_whistler(; n, B0, n0, L, nsteps = 1, dt = 1e-6))
frequency_bytes(n, L, c) = @allocated H._whistler_omega(n, L, c)
@testset "Ordinary CN compatibility and resources" begin
    for T in (Float16, Float64)
        for (x, y) in ((0.3, 0.05), (40, 1.3), (-0.7, 0.1), (3, 2))
            @test isequal(cn_multiplier(T(x), T(y)), legacy_scalar(T(x), T(y)))
            allocation_free(T(x), T(y))
        end
        # Quadrature-residual branch, 1 <= |a*b| <= 4.
        allocation_free(one(T), T(2))
        allocation_free(nextfloat(one(T)), prevfloat(T(2)))
    end
    allocation_free(3.0, 2)
    allocation_free(2, 3.0f0)
    for p in (24, 256)
        setprecision(BigFloat, p) do
            for (x, y) in ((3, 0.125), (3, 2), (1.5, 0.75), (0.5, 0.125))
                a, b = BigFloat(x), BigFloat(y)
                scalar_bytes(a, b)
                legacy_scalar_bytes(a, b)
                @test scalar_bytes(a, b) <= legacy_scalar_bytes(a, b)
                @test isequal(cn_multiplier(a, b), complex(BigFloat.(reference(a, b))...))
            end
            for a in (BigFloat(0), BigFloat(-0.0)), b in (BigFloat(1), BigFloat(-1))
                @test isequal(cn_multiplier(a, b), complex(one(BigFloat), -a * b))
            end
            for a in (BigFloat(Inf), BigFloat(-Inf), BigFloat(NaN)), b in (BigFloat(0), BigFloat(1))
                @test isequal(cn_multiplier(a, b), legacy_scalar(a, b))
            end
        end
    end
    # Integer and irrational physical parameters share the Float64 packet resources.
    for L in (2π, 8)
        ceiling = packet_record(8, 1.0, 1.0, Float64(L))
        @test !isempty(ceiling.records)
        for (B0, n0) in ((1, 1), (UInt128(1), Int8(1)))
            @test packet_record(8, B0, n0, L) == ceiling
            @test run_whistler(; n = 8, B0, n0, L, nsteps = 1) ==
                  run_whistler(; n = 8, B0 = 1.0, n0 = 1.0, L = Float64(L), nsteps = 1)
        end
        frequency_bytes(8, L, 1.0)
        frequency_bytes(8, L, 1)
        @test frequency_bytes(8, L, 1) == frequency_bytes(8, L, 1.0)
        @test H._whistler_omega(8, L, 1) == H._whistler_omega(8, L, 1.0, 1.0)
    end
end

@testset "Complete whistler frequencies and trajectories" begin
    # Ordinary, narrow-float, exceptional-range, zero, rational and inexact-integer inputs.
    cases = (
        (1.0, 1.0, Float64(2π)),
        (Float16(1), Float16(3), Float64(2π)),
        (floatmax(Float64), floatmin(Float64), floatmax(Float64)),
        (floatmin(Float64), 1.0, sqrt(floatmin(Float64))),
        (0.0, 1.0, floatmin(Float64)),
        (big(1) // big(3), big(7) // big(11), 2π),
        (typemax(Int64), typemax(UInt64), typemax(Int32)),
    )
    for (B0, n0, L) in cases, n in (1, 7, 8), s in (-1, 1)
        expected = [
            Float64(Q(s * B0) / Q(n0) * (Q(Float64(2π)) * (m <= n ÷ 2 ? m : m - n) / Q(L))^2)
            for m = 0:n-1
        ]
        packet = run_whistler(; n, L, B0 = s * B0, n0, dt = floatmax(Float64), nsteps = 3)
        @test packet.ω ≈ expected rtol = 16eps(Float64) atol = 0
        @test all(isfinite, packet.bhat)
        @test packet.energy_ratio ≈ 1 rtol = 128eps(Float64)
        initial = run_whistler(; n, L, B0 = s * B0, n0, nsteps = 0)
        evolved = initial.bhat .* cn_multiplier.(packet.ω, floatmax(Float64)) .^ 3
        @test packet.bhat ≈ evolved rtol = 32eps(Float64)
    end
    for I in (UInt8, BigInt), n in (7, 8)
        typed = run_whistler(; n = I(n), band = I(1), nsteps = 3)
        @test typed == run_whistler(; n, band = 1, nsteps = 3)
    end
    rng = MersenneTwister(4189)
    for T in (Float16, Float64), _ = 1:20
        limit = min(600, exponent(floatmax(T)) - 2)
        B0, n0, L = [ldexp(T(1) + rand(rng, T), rand(rng, -limit:limit)) for _ = 1:3]
        rand(rng, Bool) && (B0 = -B0)
        expected = [Float64(Q(B0) / Q(n0) * (Q(Float64(2π)) * m / Q(L))^2) for m in (0, 1, 2, -1)]
        if all(isfinite, expected)
            @test H._whistler_omega(4, L, B0, n0) ≈ expected rtol = 16eps(Float64) atol = 0
        else
            @test_throws ArgumentError H._whistler_omega(4, L, B0, n0)
        end
    end
    @test H._whistler_omega(8, 2π, 1.0)[5] == 16.0
    @test_throws ArgumentError run_whistler(; n = 4, B0 = floatmax(Float64), L = floatmin(Float64))
    @test_throws ArgumentError compare_integrators_whistler(;
        n = 4,
        B0 = floatmax(Float64),
        L = floatmin(Float64),
    )
    comparison = compare_integrators_whistler(; n = 4, nsteps = 1, dt_stiff = floatmax(Float64))
    @test comparison.cn_ratio_stiff ≈ 1 rtol = 64eps(Float64)
end

@testset "BigFloat CN settings and exponent limits in an isolated process" begin
    project = Base.active_project()
    @test project !== nothing
    fixture = joinpath(@__DIR__, "linear_cn_bigfloat_fixture.jl")
    package = dirname(@__DIR__)
    command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$(dirname(project)) $fixture $package`
    log = IOBuffer()
    process = run(pipeline(ignorestatus(command); stdout = log, stderr = log))
    transcript = String(take!(log))
    success(process) || @error "BigFloat CN fixture failed" transcript
    @test success(process)
    @test occursin("BigFloat CN settings restored", transcript)
end
end
