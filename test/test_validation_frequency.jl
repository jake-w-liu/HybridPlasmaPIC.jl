module ValidationFrequencyTests
using Test
include(joinpath(@__DIR__, "..", "validation", "common.jl"))

# _peak_frequency is generic in the float type; Float64 covers it.
@testset "Complex frequency bin, sign and offset invariants" begin
    dt = 0.25
    # Every bin of an odd and an even length, including the wrapped last bin.
    for n in (7, 8), bin = 1:(n-1), phase in (0.0, 0.37), dc in (0.0im, 10.0 + 20.0im)
        signal = ComplexF64[dc + 0.25cispi(2bin * j / n + phase) for j = 0:(n-1)]
        original = copy(signal)
        # Sampling aliases bin n-k to -k; the physical frequency is unsigned.
        expected = 2pi * min(bin, n - bin) / (n * dt)
        @test isapprox(_peak_frequency(signal, dt), expected; rtol = 128eps())
        @test signal == original
    end
end

@testset "Frequency evidence and interval failures" begin
    # Too short, constant, or nonfinite histories carry no frequency evidence.
    for n in (4, 5, 64)
        @test isnan(_peak_frequency(fill(1.0 + 2.0im, n), 0.25))
    end
    for value in (NaN + 0im, 0.0 - Inf * im)
        signal = ComplexF64[cispi(j / 4) for j = 0:31]
        signal[7] = value
        @test isnan(_peak_frequency(signal, 0.25))
    end
    for dt in (0.0, -0.25, Inf, NaN)
        @test_throws ArgumentError _peak_frequency(ones(ComplexF64, 16), dt)
    end
    result = _result(
        id = "flat",
        category = "em_pic",
        reference_kind = "analytic",
        reference = "synthetic constant",
        metric = "frequency",
        measured = NaN,
        expected = 1.0,
        error_kind = "relative",
        error = NaN,
        tolerance = 0.03,
    )
    @test result.status == "fail"
end

@testset "Frequency amplitude range and independent histories" begin
    for amplitude in (nextfloat(0.0), floatmax(Float64))
        # Exact quarter-cycle samples avoid contaminating subnormal tests with
        # trigonometric rounding. Neither the period nor amplitude is fitted.
        signal = repeat(ComplexF64[amplitude, im*amplitude, -amplitude, -im*amplitude], 16)
        @test isapprox(_peak_frequency(signal, 0.25), 2pi; rtol = 8eps())
        @test isapprox(_peak_frequency(conj.(signal), 0.25), 2pi; rtol = 8eps())
    end
    # A large constant component must not erase a separately represented small
    # quadrature oscillation when the history is centered/scaled.
    tiny = nextfloat(0.0)
    signal = repeat([complex(floatmax(Float64), y) for y in (tiny, 0.0, -tiny, 0.0)], 16)
    @test isapprox(_peak_frequency(signal, 0.25), 2pi; rtol = 8eps())
    n, dt = 256, 0.2
    # A real standing wave exercises the two conjugate peaks used by case 20.
    standing = ComplexF64[cospi(2 * 17 * j / n + 0.4) for j = 0:(n-1)]
    @test isapprox(_peak_frequency(standing, dt), 2pi * 17 / (n * dt); rtol = 1e-12)
    for bin in (3.2, 17.2), direction in (-1, 1)
        signal = ComplexF64[cispi(direction * 2bin * j / n) for j = 0:(n-1)]
        # Rectangular-window parabolic interpolation is biased off-bin. Its
        # absolute frequency error must remain below half a Fourier bin.
        @test abs(_peak_frequency(signal, dt) - 2pi * bin / (n * dt)) < pi / (n * dt)
    end
    strong = ComplexF64[3cispi(-14j / n) + cispi(38j / n) for j = 0:(n-1)]
    @test isapprox(_peak_frequency(strong, dt), 2pi * 7 / (n * dt); rtol = 1e-12)
    @test isapprox(_peak_frequency(@view(strong[end:-1:1]), dt), 2pi * 7 / (n * dt); rtol = 1e-12)
end
end # module
