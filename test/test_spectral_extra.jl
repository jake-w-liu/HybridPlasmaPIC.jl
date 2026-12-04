# Spectral extras re-exported from SpectralOperators.jl: exponential filter, 2/3
# dealiasing, FFT-friendly sizes, FFTW wisdom round-trip and the namespace export.
# Oracles are closed-form / definitional, never the routine under test.

using HybridPlasmaPIC, Test, LinearAlgebra, FFTW

# Single pure cosine mode f = cos(m x) on a 2π periodic 1D grid of n points (|m| ≤ n÷2).
function cosine_mode(::Type{T}, n::Int, m::Int) where {T}
    g = FourierGrid((n,), (T(2π),))
    return g, T[cos(m * (i - 1) * g.dx[1]) for i = 1:n]
end

@testset "exp_filter! transfer function" begin
    n = 64
    # cos(m x) peaks at exactly 1 on the grid, so the filtered peak is the transfer.
    function transfer(m)
        gm, fm = cosine_mode(Float64, n, m)
        return maximum(abs, exp_filter!(fm, gm))
    end
    g, f_lo = cosine_mode(Float64, n, 1)
    f = exp_filter!(copy(f_lo), g)
    @test norm(f .- f_lo) / norm(f_lo) < 1e-9          # low-k (m=1) essentially untouched
    @test isapprox(maximum(abs, f), 1.0; rtol = 1e-10)
    ts = [transfer(m) for m = 1:(n÷2-1)]
    @test all(diff(ts) .<= 1e-12)                      # monotone non-increasing in k
    @test ts[end] < 0.05                               # >95% damping at near-Nyquist
    c = fill(3.7, n)                                   # k = 0 preserved exactly
    @test maximum(abs, exp_filter!(copy(c), g) .- c) <= 8 * eps() * 3.7
    # 2D: low mode (1,1) preserved
    g2 = FourierGrid((16, 16), (2π, 2π))
    f2 = [cos((i - 1) * g2.dx[1]) * cos((j - 1) * g2.dx[2]) for i = 1:16, j = 1:16]
    @test norm(exp_filter!(copy(f2), g2) .- f2) / norm(f2) < 1e-9
end

@testset "dealias_two_thirds! masks high-k, keeps low-k" begin
    n = 48                                             # Nyquist mode 24; 2/3 cutoff 16
    g, f_hi = cosine_mode(Float64, n, 20)
    @test maximum(abs, dealias_two_thirds!(copy(f_hi), g)) < 1e-12 * maximum(abs, f_hi)
    _, f_lo = cosine_mode(Float64, n, 15)              # just below the cutoff
    amp_lo = maximum(abs, dealias_two_thirds!(copy(f_lo), g))
    @test isapprox(amp_lo, maximum(abs, f_lo); rtol = 1e-10)
    c = fill(2.0, n)
    @test maximum(abs, dealias_two_thirds!(copy(c), g) .- c) <= 8 * eps() * 2.0
    # 2D per-axis mask: high on one axis only is zeroed, low on both is kept
    g2 = FourierGrid((n, n), (2π, 2π))
    mk(mx, my) = [cos(mx * (i - 1) * g2.dx[1]) * cos(my * (j - 1) * g2.dx[2]) for i = 1:n, j = 1:n]
    fa = mk(20, 2)
    @test maximum(abs, dealias_two_thirds!(copy(fa), g2)) < 1e-6 * maximum(abs, fa)
    fb = mk(3, 4)
    @test norm(dealias_two_thirds!(copy(fb), g2) .- fb) / norm(fb) < 1e-9
end

@testset "fft_friendly_size small-prime correctness" begin
    is7smooth(m) = begin
        for p in (2, 3, 5, 7)
            while m % p == 0
                m ÷= p
            end
        end
        m == 1
    end
    @test fft_friendly_size(17) == 18         # 18 = 2·3²
    @test fft_friendly_size(100) == 100       # already 7-smooth (2²·5²)
    @test fft_friendly_size(101) == 105       # 105 = 3·5·7
    @test fft_friendly_size(0) == fft_friendly_size(1) == 1
    # Exhaustive property: result ≥ n, 7-smooth, and nothing smaller works.
    @test all(1:2000) do n
        r = fft_friendly_size(n)
        r >= n && is7smooth(r) && !any(is7smooth, n:(r-1))
    end
end

@testset "with_fftw_wisdom round-trip" begin
    path = joinpath(mktempdir(), "sub", "wisdom.dat")   # nested dir must be created
    # Absent file: no error, returns f() and exports wisdom; a second call imports it.
    for expected in (42, 7)
        val = with_fftw_wisdom(path) do
            plan_fft!(zeros(ComplexF64, 32))
            expected
        end
        @test val == expected
        @test isfile(path)
    end
    # Exception inside f still exports and rethrows.
    @test_throws ErrorException with_fftw_wisdom(path) do
        error("boom")
    end
    @test isfile(path)
end

@testset "SpectralOperators package re-exports" begin
    api = (:FourierGrid, :deriv!, :gradient!, :divergence!, :curl!, :laplacian!, :project_divfree!)
    for name in api
        @test getfield(SpectralOperators, name) === getfield(HybridPlasmaPIC, name)
    end
end
