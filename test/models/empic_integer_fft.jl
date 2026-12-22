# The Fourier transform of exact numbers, which serves when a field leaves the range of a float.
using HybridPlasmaPIC, Random, Test
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/fourier_modes.jl")
const H, Q = HybridPlasmaPIC, Rational{BigInt}

# Lengths below eight use direct sums, powers of two their own transform and all others a
# convolution. The last case has an even length with a convolution and an axis with one cell.
const GRIDS = ((3, 8), (9, 9), (10, 1, 3))
@testset "A transform on $n cells is exact up to the smallest number" for n in GRIDS
    rng = Xoshiro(1)
    number() = Q(rand(rng, -99:99), rand(rng, 1:99))
    f = [complex(number(), number()) for _ in CartesianIndices(n)]
    # Lines and single numbers without a value take shortcuts.
    f[2] = 0
    selectdim(f, 1, 3) .= 0
    near(a, b) = all(z -> max(abs(real(z)), abs(imag(z))) < nextfloat(0.0), a .- b)
    setprecision(BigFloat, 1300) do
        modes = H._em_wide_transform(f, Float64, 0, false)
        @test near(modes, transform(f, -1))
        @test near(H._em_wide_transform(modes, Float64, 0, true), f)
    end
end

@testset "A change of the charge without a time step has no current" begin
    es = EMPIC1D(FourierGrid((5,), (2.0,)), 1)
    es.Jx .= 1:5
    @test charge_conservation_residual(es, 0) == 0
    es.rho_np1 .= ldexp.(1.0:5.0, 1015)
    @test charge_conservation_residual(es, 0) == 1
end
