using Test, LinearAlgebra
using HybridPlasmaPIC: TPSOpenPulse as P
@testset "P2 pulse, lead and reflection" begin
    mesh=P.lead_mesh(24); @test mesh.nt==114; @test mesh.dx ≈ 4/3
    @test mesh.sigma==reverse(mesh.sigma); @test extrema(mesh.sigma)==(0,0.5)
    @test all(iszero,mesh.sigma[abs.(mesh.x).<40]); @test all(==(0.5),mesh.sigma[abs.(mesh.x).>72])
    @test_throws ArgumentError P.lead_mesh(10); @test_throws ArgumentError P.lead_mesh(24;ramp=38)
    a,b=P.pulse_source(true),P.pulse_source(false); @test a.core_density==b.core_density
    @test a.beam_amplitude> b.beam_amplitude == 0
    m=8mesh.nt; F=P.initial_field(mesh,8); Fp=P.initial_field(mesh,8;parity=1); Fm=P.initial_field(mesh,8;parity=-1)
    @test F≈Fp+Fm; @test iszero(F[1:5m]); @test abs(dot(Fp,Fm))<1e-35
    @test norm(P.fold(Fp,mesh.nt,8,1))≈norm(Fp); @test iszero(P.fold(Fp,mesh.nt,8,-1))
    # An independent integral of Bz² on the whole line.
    exact=1e-20*sqrt(pi)*(1+exp(-36)*cos(4.2)); enriched=P.initial_field(mesh,12)
    @test norm(P.initial_field(mesh,6))^2 < norm(F)^2 < exact
    @test norm(enriched)^2 ≈ exact rtol=2e-14
    @test reshape(enriched,12,:)[1:8,:] ≈ reshape(F,8,:)
end
