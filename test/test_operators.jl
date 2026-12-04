# Operator benchmarks OP-001/002/003/005/006 (periodic Fourier) through the
# HybridPlasmaPIC re-export of SpectralOperators.jl, whose own suite covers the
# operators in depth. Oracles are closed-form and never call the operator under test.

using HybridPlasmaPIC, Test, LinearAlgebra, Random, Statistics

relL2(a, b) = norm(a .- b) / norm(b)

# Build f = sin(kx x) cos(ky y) cos(kz z) and exact ∂x f on a 2π^D grid (integer modes).
function sincos_field(::Type{T}, n::NTuple{D,Int}, modes::NTuple{D,Int}) where {T,D}
    g = FourierGrid(n, ntuple(_ -> T(2π), D))
    f = Array{T,D}(undef, n)
    dfx = similar(f)
    @inbounds for I in CartesianIndices(f)
        t = Tuple(I)
        x = (t[1] - 1) * g.dx[1]
        trans = prod((cos(modes[d] * (t[d] - 1) * g.dx[d]) for d = 2:D); init = one(T))
        f[I] = sin(modes[1] * x) * trans
        dfx[I] = modes[1] * cos(modes[1] * x) * trans
    end
    return g, f, dfx
end

@testset "OP-001 periodic scalar derivative" begin
    # Float32 is kept once: the FFTW backend runs a separate single-precision plan.
    cases = ((Float64, (12, 16, 8), (2, 3, 2), 1e-11), (Float32, (16, 16), (3, 2), 1e-5))
    for (T, n, modes, tol) in cases
        g, f, dfx = sincos_field(T, n, modes)
        @test relL2(deriv!(similar(f), f, g, 1), dfx) < tol
    end
end

@testset "OP-002/003 div(curl)=0 and divergence-free projection" begin
    Random.seed!(2)
    for n in ((16,), (16, 16), (8, 12, 16))   # curl/div/projection branch on D
        D = length(n)
        g = FourierGrid(n, ntuple(_ -> 2π, D))
        kmax = maximum(maximum(abs, g.kvec[d]) for d = 1:D)
        A = ntuple(_ -> randn(n...), 3)
        Btrans = ntuple(_ -> similar(first(A)), 3)
        curl!(Btrans, A, g)
        divB = similar(Btrans[1])
        divergence!(divB, Btrans, g)
        @test norm(divB) / (kmax * norm(Btrans[1]) + eps()) < 1e-10  # Btrans[1] ≡ 0 in 1D
        # transverse part + uniform background, plus a gradient the projection removes
        bg = (0.7, -0.3, 1.1)
        target = ntuple(c -> Btrans[c] .+ bg[c], 3)
        φ = randn(n...)
        gradφ = ntuple(_ -> similar(φ), D)
        gradient!(gradφ, φ, g)
        B = ntuple(c -> copy(target[c]), 3)
        for c = 1:D
            B[c] .+= gradφ[c]
        end
        project_divfree!(B, g)
        scale = sum(norm, target)
        @test sum(c -> norm(B[c] .- target[c]), 1:3) / scale < 1e-10
        divergence!(divB, B, g)
        @test norm(divB) / (kmax * scale + eps()) < 1e-10
        @test all(isapprox(mean(B[c]), bg[c]; atol = 1e-10) for c = 1:3)  # k=0 kept
    end
end

@testset "OP-005 discrete integration by parts" begin
    Random.seed!(3)
    n = (8, 12, 16)
    g = FourierGrid(n, ntuple(_ -> 2π, 3))
    f = randn(n...)
    h = randn(n...)
    for j = 1:3
        lhs = dot(f, deriv(h, g, j))
        rhs = -dot(deriv(f, g, j), h)
        @test abs(lhs - rhs) / (abs(lhs) + abs(rhs) + eps()) < 1e-10
    end
end

@testset "OP-006 Nyquist handling" begin
    g = FourierGrid((8,), (2π,))
    f = Float64[(-1)^(i - 1) for i = 1:8]           # pure Nyquist mode, k_nyq = 4
    # odd derivative: unrepresentable → 0
    @test maximum(abs, deriv!(similar(f), f, g, 1)) < 1e-10
    # Regression: ∇² is even, so Nyquist must get −k_nyq²·f; it was identically 0
    # when laplacian! reused the Nyquist-zeroing first-derivative kvec.
    @test laplacian!(similar(f), f, g) ≈ -16 .* f rtol = 1e-10
end

@testset "operators allocate nothing in steady state" begin
    n = (16, 16, 16)
    g = FourierGrid(n, ntuple(_ -> 2π, 3))
    f = randn(n...)
    out = similar(f)
    grad = ntuple(_ -> similar(f), 3)
    A = ntuple(_ -> randn(n...), 3)
    B = ntuple(_ -> similar(f), 3)
    divB = similar(f)
    deriv!(out, f, g, 1)
    gradient!(grad, f, g)
    curl!(B, A, g)
    divergence!(divB, B, g)
    project_divfree!(B, g)   # warm up
    @test (@allocated deriv!(out, f, g, 1)) == 0
    @test (@allocated gradient!(grad, f, g)) == 0
    @test (@allocated curl!(B, A, g)) == 0
    @test (@allocated divergence!(divB, B, g)) == 0
    @test (@allocated project_divfree!(B, g)) == 0
end
