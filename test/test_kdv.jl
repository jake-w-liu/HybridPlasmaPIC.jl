# KDV-001 — KdV soliton: shape, propagation speed, conserved quantities, and
# dealiasing sensitivity, against the analytic sech² soliton.

using HybridPlasmaPIC, Test

struct OffsetKDVVector{T,V<:AbstractVector{T}} <: AbstractVector{T}
    data::V
    firstindex::Int
end
Base.size(v::OffsetKDVVector) = size(v.data)
Base.axes(v::OffsetKDVVector) = (v.firstindex:(v.firstindex+length(v.data)-1),)
Base.IndexStyle(::Type{<:OffsetKDVVector}) = IndexLinear()
Base.getindex(v::OffsetKDVVector, i::Int) = v.data[i-v.firstindex+1]

@testset "KDV input validation and vector axes" begin
    u0 = [1.0, 0.5, -0.25, 0.125, -0.0625, 0.0, 0.25, -0.5]
    @test_throws ArgumentError kdv_solve(u0, 1.0, 1.0, 1.0, 1.0, 0.01, 1.5)
    @test_throws ArgumentError kdv_solve(u0, Inf, 1.0, 1.0, 1.0, 0.01, 1)
    @test_throws ArgumentError kdv_solve(u0, 1.0, 1.0, 1.0, 1.0, NaN, 1)
    @test_throws ArgumentError kdv_solve([1.0, Inf, 0.0], 1.0, 1.0, 1.0, 1.0, 0.01, 0)

    uoff = OffsetKDVVector(u0, -3)
    @test kdv_solve(uoff, 1.0, 1.0, 1.0, 1.0, 0.01, 0) == u0
    @test kdv_solve(uoff, 1.0, 1.0, 1.0, 1.0, 0.01, 2) ≈ kdv_solve(u0, 1.0, 1.0, 1.0, 1.0, 0.01, 2)
end

@testset "KDV-001 soliton and long-time phase error" begin
    Ld, n = 40.0, 512
    x = collect(range(0, Ld; length = n + 1)[1:n])
    dx = Ld / n
    c0, α, β, A, x0, dt = 0.0, 6.0, 1.0, 1.0, 10.0, 0.004
    V = c0 + α * A / 3
    u0 = kdv_soliton(A, c0, α, β, x, 0.0, x0, Ld)
    relerr(u, ua) = sqrt(sum((u .- ua) .^ 2) / sum(ua .^ 2))

    # t = 4
    uf = kdv_solve(u0, Ld, c0, α, β, dt, 1000)
    ua = kdv_soliton(A, c0, α, β, x, 4.0, x0, Ld)
    @test relerr(uf, ua) < 1e-3                                  # shape preserved
    @test abs(maximum(uf) - A) / A < 1e-2                        # amplitude preserved
    @test abs(x[argmax(uf)] - mod(x0 + V * 4.0, Ld)) < 2dx       # propagation speed
    @test abs(sum(uf) - sum(u0)) / abs(sum(u0)) < 1e-8           # ∫u dx (exact at k=0)
    @test abs(sum(uf .^ 2) - sum(u0 .^ 2)) / sum(u0 .^ 2) < 1e-3 # ∫u² dx (momentum)
    # The resolved soliton also meets its shape bound without filtering; the
    # Fourier-mode tests below exercise the dealiasing contract directly.
    @test relerr(kdv_solve(u0, Ld, c0, α, β, dt, 1000; dealias = false), ua) < 1e-3

    # Continue the one-step integrator to t = 15: the soliton wraps the box once.
    uf = kdv_solve(uf, Ld, c0, α, β, dt, 2750)
    ua = kdv_soliton(A, c0, α, β, x, 15.0, x0, Ld)
    @test relerr(uf, ua) < 3e-3                                  # shape held
    @test abs(maximum(uf) - A) / A < 1e-2                        # amplitude held
    @test abs(x[argmax(uf)] - mod(x0 + V * 15.0, Ld)) < 2dx      # phase error bounded
end

@testset "KDV quadratic dealiasing" begin
    # The solver is generic in the float type; Float64 exercises every branch.
    T = Float64
    h = 1e-3
    # Each input mode is outside the strict retained band (|m| <= (n-1)÷3) for even
    # and odd n. Its projected quadratic RHS is zero; the unfiltered square aliases.
    for (n, m) in ((24, 8), (25, 9), (23, 8), (3, 1))
        x = collect(2π .* (0:n-1) ./ n)
        u0 = cos.(m .* x)
        @test maximum(abs, kdv_solve(u0, 2π, 0, 1, 0, h, 10) - u0) < 64eps(T)
        # cos(mx)^2 = (1 + cos(2mx))/2. Wrap the doubled mode into
        # the sampled Fourier band to obtain the unfiltered derivative.
        q = mod(2m + n ÷ 2, n) - n ÷ 2
        expected = (q / 4) .* sin.(q .* x)
        up = kdv_solve(u0, 2π, 0, 1, 0, h, 1; dealias = false)
        um = kdv_solve(u0, 2π, 0, 1, 0, -h, 1; dealias = false)
        # Central differencing has O(h^2) truncation and O(eps/h) rounding.
        @test maximum(abs, (up - um) / (2h) - expected) < 100(h^2 + eps(T) / h)
    end

    n = 24
    x = collect(2π .* (0:n-1) ./ n)
    # Keeping the zeroed derivative's Nyquist entry in the input mask
    # would let its cross product with mode 7 alias into retained mode 5.
    u0 = cos.(12 .* x) + cos.(7 .* x)
    @test maximum(abs, kdv_solve(u0, 2π, 0, 1, 0, h, 10) - u0) < 128eps(T)

    # A retained mode must retain its nonzero quadratic contribution.
    u0 = cos.(3 .* x)
    expected = 1.5 .* sin.(6 .* x)
    for dealias in (false, true)
        up = kdv_solve(u0, 2π, 0, 1, 0, h, 1; dealias)
        um = kdv_solve(u0, 2π, 0, 1, 0, -h, 1; dealias)
        @test maximum(abs, (up - um) / (2h) - expected) < 100(h^2 + eps(T) / h)
    end

    # Filtering the nonlinear operator must not erase linear high modes.
    for n in (23, 24), dealias in (false, true)
        x = collect(2π .* (0:n-1) ./ n)
        u0 = cos.(9 .* x)
        uf = kdv_solve(u0, 2π, 1, 0, 0, h, 10; dealias)
        @test maximum(abs, uf - cos.(9 .* (x .- 10h))) < 128eps(T)
    end
    @test kdv_solve(T[2], 2π, 1, 1, 1, h, 10) == T[2]
end
