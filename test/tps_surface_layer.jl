# Analytic oracles: Gaussian equilibrium moments/Frullani sheet integral,
# normal Hamiltonian energy along a reflected orbit, cubic polynomial reproduction.
using HybridPlasmaPIC: TPSSurface as S, TPSSurfaceLayer as L
using LinearAlgebra: dot
using Test

@testset "TPS surface layer: equilibrium and exact characteristics" begin
    f, control = S.MatchedFamily(), S.MatchedFamily(alpha=0)
    @test L.equilibrium(f, 0, 0).density == 1
    @test L.equilibrium(f, 0, 0).current == 0
    x = range(-4, 32; length=3601)
    for y in (-3, 0, 2, 8)
        p, q = L.equilibrium(f, y, 1), L.equilibrium(control, y, 1)
        @test p.V ≈ exp(-y)
        @test p.density ≈ q.density
        @test q.current == 0
    end
    jy = [L.equilibrium(f, y, 1).current for y in x]
    I = (sum(jy) - (first(jy) + last(jy))/2) * step(x)
    @test minimum(jy) < 0 < maximum(jy)
    @test I ≈ f.U * log1p(-f.d^2)/4 atol=4e-13
    @test I ≈ L.sheet_current(f, 1) atol=4e-13
    @info "layer integrated particle current per width" measured=I
    for ell in (0.01, 0.4, 1.), x in (-0.3ell, 0., 1., 75.), v in (-0.5, 0., 0.8)
        p(t) = L.reflected_position(x, v, t, ell)
        E = v^2/2 + exp(-x/ell)
        @test p(0) ≈ x atol=1e-13
        for t in (0.3, 12., 100.)
            h = 1e-5
            vel = (p(t-h) - p(t+h))/(2h)
            @test vel^2/2 + exp(-p(t)/ell) ≈ E atol=2e-8
        end
    end
    @test L.reflected_position(90., 1., 200., 0.01) > 100 # V(x) underflows, still reflects
    @test L.reflected_position(0.2, 1., 0.6, 0.) ≈ 0.4
    @test_throws ArgumentError L.reflected_position(NaN, 0, 0, 1)
    @test_throws ArgumentError L.reflected_position(1, Inf, 0, 1)
    @test_throws ArgumentError L.reflected_position(1, 0, -1, 1)
    @test_throws ArgumentError L.equilibrium(f, 0, -1)
    @test_throws DomainError L.equilibrium(f, -1, 0)
end

@testset "TPS layer clamped cubic basis and derivatives on nonuniform knots" begin
    b = L._splines([-2.0, -.45, 0.2, 0.23, 1.055, 4.1])
    # The cubic blossom of x³ at consecutive triples gives its exact coefficients.
    c = [prod(b.knots[i+1:i+3]) for i in eachindex(b.x)]
    for x in [b.x; b.edges; range(-2, 4.1; length=41)]
        B, D, DD = (L._basis(b,x,i) for i in 0:2)
        @test sum(B) ≈ 1 atol=1e-14
        @test sum(D) ≈ 0 atol=3e-14
        @test sum(DD) ≈ 0 atol=2e-12
        @test dot(B, c) ≈ x^3 atol=5e-14
        @test dot(D, c) ≈ 3x^2 atol=5e-14
        @test dot(DD, c) ≈ 6x atol=2e-13
    end
    @test_throws ArgumentError L._splines([0,0,1])
    @test_throws DomainError L._basis(b,-3)
end
