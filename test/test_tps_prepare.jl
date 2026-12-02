using HybridPlasmaPIC: TPSPrepare
using Random: Xoshiro
using Test

@testset "tps_prepare angular law and conservative pair map" begin
    h = TPSPrepare.HeatTable()
    # Deterministic angular quadrature against the exact heat semigroup, not
    # another inverse table or a saved trajectory. Include both exterior laws.
    for s in (0.0005, 0.002, 0.036, 0.453, 2.23, 19.0, 24.0)
        c = [TPSPrepare.heat_cosine(h, s, (j - 0.5)/10000) for j in 1:10000]
        @test maximum(abs, c) <= 1
        @test sum(c)/length(c) ≈ exp(-s) atol=4e-5
        @test sum(x -> (3x*x-1)/2, c)/length(c) ≈ exp(-3s) atol=8e-5
    end
    @test TPSPrepare.heat_cosine(h, 0.0, 0.0) == 1.0
    # Particlewise two-body invariants, including the axial case. Then a full
    # odd-count sweep with Ni > Ne, untouched capacity and no net energy loss.
    rng = Xoshiro(502)
    for d in ([0.0,0.0,1.0], [0.4,-0.3,0.91], zeros(3))
        e = reshape(copy(d), 3, 1); i = zeros(3, 1); m = 1836.15267
        TPSPrepare.pair!(e,i,1,1,0.3,m/(1+m),1/(1+m),h,rng)
        @test vec(e + m*i) ≈ d atol=1e-14
        @test sum(abs2,e) + m*sum(abs2,i) ≈ sum(abs2,d) atol=1e-14
    end
    e = randn(rng,3,105); i = randn(rng,3,106)./43; ne = 101; m = 1836.15267
    active = view(e,:,1:ne); unused = copy(e[:,ne+1:end])
    invariants() = (sum(active; dims=2) + m*sum(i; dims=2), sum(abs2,active)+m*sum(abs2,i))
    p0, k0 = invariants()
    TPSPrepare.collide!(e,i,ne,100,m,0.04,h,rng,Int[])
    p, k = invariants()
    @test p ≈ p0 atol=1e-11
    @test k ≈ k0 atol=1e-11
    @test unused == e[:,ne+1:end]
    @test_throws ArgumentError TPSPrepare.collide!(e,e,ne,100,m,0.04,h,rng,Int[])
end
