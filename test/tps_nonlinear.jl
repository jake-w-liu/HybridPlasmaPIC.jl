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

using LinearAlgebra
@testset "tps_nonlinear coupled Radau against an independent semidiscretization" begin
    # Direct matrix differences and signed Fourier convolution. Picard on the
    # entire independent RHS (including E') is safe only on this small h;
    # unlike the production solver it has no Schur elimination/stage transform.
    v=collect(range(-7.,7.;length=55));dv=v[2]-v[1];H=3; k0=.35;wf=.13
    vb=[-2.,-.4,.24,1.2]; hd=[.05,.01,-.02,-.04]
    f=exp.(-.8 .* (v .+ .05).^2);f./=sum(f)*dv
    g=hcat([f .* (1 .+ .1j .* v) .* ((.003+.001im)*cis(.4j)) for j in 1:H]...)
    b=[.0001*(i-j)*cis(.3i*j) for i in eachindex(vb),j in 1:H]
    E=(vec(-dv .* sum(g,dims=1)-sum(b,dims=1)) ./ (im*k0 .* (1:H)))
    m=NL.WaveState([NL.Population(v,-1.,1.,.13,f,g)],k0,wf,E,vb,b)
    even = exp.(-1.2 .* v.^2)
    # Change shape but not density or current: the subtraction identity
    # requires wave-free and wave-bearing branches with matched old moments.
    m.ss[1].ref .+= .01 .* even .* (v.^2 .- dot(v.^2,even)/sum(even))
    h=.015;addition=.0001 .* exp.(-v.^2);q=-1.;α=-1.
    old=f+addition;ref=m.ss[1].ref+addition;target=q*dv*dot(v,old)+.00014
    D1=diagm(1=>ones(length(v)-1),-1=>-ones(length(v)-1))/(2dv)
    D2=diagm(1=>ones(length(v)-1),0=>-2ones(length(v)),-1=>ones(length(v)-1))/dv^2
    ref0=(target-q*dv*dot(v,ref))/(h*dv*sum(ref));rate=(target-q*dv*dot(v,old))/h
    function advance_ref(ha)
        op=ha*α*ref0/2 * D1
        (I+op)\((I-op)*ref)
    end
    refs=[advance_ref(h/3),advance_ref(h)]
    function rhs(F,G,B,Y,R)
        corr=2real.(G*conj.(Y));meanfield=(rate-q*α*dv*sum(corr))/(q*α*dv*sum(old))
        ff=-α*D1*(meanfield*F+corr)+.13*D2*(F-R)
        gg=similar(G);bb=similar(B);ee=similar(Y)
        coeff(j)= j==0 ? F : j>0 ? G[:,j] : conj.(G[:,-j])
        field(p)= p==0 ? meanfield : p>0 ? Y[p] : conj(Y[-p])
        for j in 1:H
            force=sum(field(p).*coeff(j-p) for p in -H:H if abs(j-p)<=H)
            gg[:,j]=-im*k0*j.*(v.-wf).*G[:,j]-α*D1*force+.13*D2*G[:,j]
            bb[:,j]=-im*k0*j.*(vb.-wf).*B[:,j]+Y[j].*hd
            ee[j]=-q*dv*sum((v.-wf).*G[:,j])+sum((vb.-wf).*B[:,j])
        end
        return (; f=ff,g=gg,b=bb,E=ee,e0=meanfield)
    end
    init=(;f=old,g,b,E);s1=s2=init
    function stages(s1,s2)
        k1=rhs(s1.f,s1.g,s1.b,s1.E,refs[1]);k2=rhs(s2.f,s2.g,s2.b,s2.E,refs[2]);
        function stage(a,b)
            NamedTuple{keys(init)}(Tuple(init[k]+h*a*k1[k]+h*b*k2[k] for k in keys(init)))
        end
        return stage(5/12,-1/12),stage(3/4,1/4),k1,k2
    end
    for _ in 1:15
        s1,s2,_,_=stages(s1,s2)
    end
    _,_,k1,k2=stages(s1,s2)
    w=NL.workspace(m);fact=NL.factors(m,h)
    @test_throws NL.StepRejected NL.step!(m,w,fact,target,addition,hd;maxiter=1)
    @test m.ss[1].f==f && m.E==E && m.gb==b && m.ss[1].g==g
    q0=NL.energy(m);r=NL.step!(m,w,fact,target,addition,hd)
    @test m.ss[1].f ≈ s2.f+addition atol=1e-13
    @test m.ss[1].ref ≈ refs[2]+addition atol=1e-14
    @test m.ss[1].g ≈ s2.g atol=1e-13
    @test m.gb ≈ s2.b atol=1e-14
    @test m.E ≈ s2.E atol=1e-14
    @test r.field ≈ (3k1.e0+k2.e0)/4 atol=2e-14
    @test r.loss ≈ h^2/16*sum(abs2,k1.E-k2.E) atol=1e-20
    ws(a,k)=k.e0*q*dv*dot(v,a.f)
    @test r.work ≈ h*(3ws(s1,k1)+ws(s2,k2))/4 atol=1e-14
    @test r.extra ≈ r.work-r.refwork atol=1e-14
    @test abs(NL.energy(m)-q0-r.work+r.beam_work-r.collision-r.source+r.loss)<2e-13
    @test maximum(abs,NL.gauss(m))<1e-13
    @test NL.positivity([.05],reshape(ComplexF64[.5],1,1)) < 0
    @test NL.positivity([1.51],reshape(ComplexF64[1.,.5],1,2)) > 0  # shifted Fejér polynomial; triangle fails
    @test_throws ArgumentError NL.step!(m,w,fact,target,-addition,hd)
end
