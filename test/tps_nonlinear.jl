using Test
using HybridPlasmaPIC: TPSNonlinear as NL, TPSOnset

@testset "tps_nonlinear physical source" begin
    b = TPSOnset.ReflectedBeam(rise=1.0,cutoff=160.0,fall=.15,amplitude=.41,
        mirror_ratio=1.64,length_m=2e7,v0_m_s=5.5e6,nu_s_inv=58.0,emin_kev=50.,emax_kev=200.,number_flux_index=4.)
    r = NL.LegendreRule(32)
    @test NL.source_moments(b,0.,r).current ≈ b.amplitude*(1-b.muc^2) rtol=1e-13
    @test NL.source_moments(b,.15,r).current < 0
    @test NL.source_moments(b,.155,r).density < NL.source_moments(b,.14,r).density
    for x in [-6.,-2.,-.01,.01,1.0]
        @test NL.response_marginal(b,x,b.fall) ≈ TPSOnset.beam_marginal(b,x) atol=2e-15
    end
    # For isotropic N(0,σ²I), angular average sin²θ=2/3, E[1/r]=√(2/π)/σ.
    for v in [.001,1.,2.]
        @test NL.projected_diffusion(v,v,0.) ≈ sqrt(2/(pi*v))/3 rtol=1e-13
    end
    @test_throws ArgumentError NL.projected_diffusion(-1.,1.,0.)
    @test_throws ArgumentError NL.source_moments(b,-1.,r)
end
