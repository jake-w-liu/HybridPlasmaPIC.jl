# OP-004 / OP-005(SBP) — mixed FD/Fourier shock operator. SBP summation-by-parts
# identity, x-grid convergence of the non-periodic SBP derivative, and the 2-D
# mixed (SBP-x, Fourier-y) manufactured solution.

using HybridPlasmaPIC, Test, LinearAlgebra, Random

@testset "OP-005 SBP summation by parts" begin
    for n in (17, 64)
        s = SBP1D(n, 1.0)
        Random.seed!(n)
        u = randn(n)
        v = randn(n)
        lhs = sum(s.H .* u .* sbp_deriv(v, s)) + sum(s.H .* sbp_deriv(u, s) .* v)
        @test abs(lhs - (u[n] * v[n] - u[1] * v[1])) < 1e-12   # uᵀ B v
        out = fill(NaN, n)
        sbp_deriv!(out, u, s)
        @test out == sbp_deriv(u, s)
    end
end

@testset "OP-004 SBP derivative convergence (1-D and mixed SBP-x / Fourier-y)" begin
    g(x) = sin(2x) + 0.5x^2
    dg(x) = 2cos(2x) + x                              # non-periodic on [0,1]
    Ly, ny, ky = 2π, 16, 2.0
    y = [(j - 1) * Ly / ny for j = 1:ny]
    ns = [33, 65, 129]
    errs, errs_x = Float64[], Float64[]
    for nx in ns
        s = SBP1D(nx, 1.0)
        x = collect(range(0, 1.0; length = nx))
        push!(errs, sqrt(sum(s.H .* (sbp_deriv(g.(x), s) .- dg.(x)) .^ 2)))   # H-norm error
        F = [g(x[i]) * cos(ky * y[j]) for i = 1:nx, j = 1:ny]
        Fx = similar(F)
        sbp_deriv_x!(Fx, F, s)
        Fx_exact = [dg(x[i]) * cos(ky * y[j]) for i = 1:nx, j = 1:ny]
        push!(errs_x, sqrt(sum(s.H[i] * (Fx[i, j] - Fx_exact[i, j])^2 for i = 1:nx, j = 1:ny)))
        if nx == ns[1]
            # ∂y via Fourier is spectrally exact for the band-limited y dependence.
            Fy = similar(F)
            fourier_deriv_y!(Fy, F, Ly)
            Fy_exact = [-ky * g(x[i]) * sin(ky * y[j]) for i = 1:nx, j = 1:ny]
            @test maximum(abs, Fy .- Fy_exact) < 1e-11
        end
    end
    # Diagonal-norm SBP-(2,1): 2nd-order interior, 1st-order one-sided boundary ⇒
    # the H-norm derivative error converges at the well-known rate 3/2.
    rate(e) = log(e[1] / e[end]) / log((ns[end] - 1) / (ns[1] - 1))
    @test 1.3 < rate(errs) < 1.7
    @test 1.3 < rate(errs_x) < 1.7
end
