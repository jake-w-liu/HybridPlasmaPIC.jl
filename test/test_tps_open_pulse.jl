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

@testset "Projected phase memory and six-field midpoint" begin
    g=P.K.OrbitLegs(true,-30.,2.,[0.3,0.7,2.], [1,2,1],zeros(3,2,3),zeros(3,2,3))
    a=P.K.PhaseRule(3); X=reshape([sin(i)+im*cos(i/2) for i in 1:9],3,3)
    for periodic in (false,true)
        o=P.K.OrbitLegs(periodic,g.h,g.weight,g.width,g.cell,g.u0,g.ux)
        z=2.3+0.51im;A=P._kernel(a,o,z,fill(.2,3));out=copy(X)
        P._resolve!(out,A,out,Val(3))
        ref=P.K._propagate(a,z+.2,o,reshape(X,3,1,3))
        @test out≈reshape(ref,3,3) rtol=1e-13
    end
    o=P.K.OrbitLegs(false,-1.,.5,[.3,1.8],[1,2],reshape(collect(1.:12),3,2,2),reshape(sin.(1:12),3,2,2))
    r=P._split(o,4);@test r.cell==repeat(o.cell;inner=4)
    @test sum(r.width)≈sum(o.width)
    for j in 1:2
        # Restriction conserves the mass inner product of each pair of fields.
        function inner(o,list)
            return sum(o.u0[:,:,i]'*Diagonal(o.width[i] ./ [1,3,5])*o.ux[:,:,i] for i in list)
        end
        @test inner(o,[j])≈inner(r,(j-1)*4+1:j*4) rtol=1e-13
    end
    opt=(;n=8,degree=1,maxwell_degree=2,orbit_degree=2,energy_order=4,energy_panel_width=20.,orbit_subcells=1,geometry_order=10,exterior_nx=8,cold_nx=4,perpendicular_degree=1,phase_subdivisions=2)
    m=P.pulse_model(;opt...); @test iszero(m.a.state) && all(o->iszero(o.state),m.os)
    @test !iszero(m.field)
    for i in 1:3
        r=P.step!(m;audit=true);@test r.defects.maxwell_relative < 4e-12
        @test r.defects.energy_relative<2e-11;@test r.defects.loss>=0
        @test all(isfinite,P.weak_constraints(m,r)); @test !iszero(m.a.state);@test any(o->!iszero(o.state),m.os)
    end
    # Exact reflection reduction versus decomposing the generic off-center pulse.
    for p in (-1,1)
        b=P.pulse_model(;opt...,parity=p)
        for i in 1:3;P.step!(b);end
        @test P.fold(b.field,b.mesh.nt,b.d,p)≈P.fold(m.field,m.mesh.nt,m.d,p) rtol=2e-12
        @test norm(P.fold(b.field,b.mesh.nt,b.d,-p)) < 2e-22*norm(b.field)
    end
    @test_throws ArgumentError P.pulse_model(;phase_subdivisions=0)
end
