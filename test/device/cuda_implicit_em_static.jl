module CUDAImplicitStaticSources
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA hardware and cuFFT required")
CUDA.allowscalar(false)
cu(v::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(v)
dev(p::ParticleSet{1,T}) where {T} =
    ParticleSet{1,T}(map(cu, p.x), map(cu, p.v), cu(p.weight), cu(p.id), cu(p.tag), p.q, p.m)

@testset "Only stationary charges and neutral motion" begin
    snap = cuda_implicit_em_host_snapshot
    for T in (Float32, Float64), n_sub in (1, 3)
        fixed = ParticleSet{1,T}(5; q = 1, m = 1)
        fixed.x[1] .= 0:4
        fixed.weight .= 1
        fixed.v[2] .= 11
        tracer = ParticleSet{1,T}(1; q = 0, m = 1)
        tracer.v[1] .= -2
        tracer.weight .= 1
        empty = ParticleSet{1,T}(0; q = -1, m = 1)
        st = init!(
            cuda_implicit_empic(
                (5,),
                (T(5),),
                dev.([tracer, fixed, empty]);
                n_sub,
                dt = 3 / 8,
                background_charge = -1,
                mobile = (true, false, true),
            ),
        )
        start = snap(st)
        saved = snap(step!(st))
        @test isequal(saved.fields, start.fields)
        @test isequal(saved.species[2], start.species[2])
        @test only(saved.species[1].x[1]) == 4.25
        @test all(iszero, saved.latest.work)
        for a in st.fields.Jraw
            fill!(a, T(1 / 8))
            @test_throws ArgumentError step!(st; dt = 0)
            @test_throws ArgumentError cuda_implicit_em_host_diagnostics(st)
            @test_throws ArgumentError snap(st)
            @test_throws ArgumentError step!(st)
            fill!(a, zero(T))
            @test isequal(snap(st), saved)
        end
        original = st.latest
        wrong = Base.setindex(original.work, one(Rational{BigInt}), 2)
        st.latest = (; original..., work = wrong)
        @test_throws ArgumentError step!(st; dt = 0)
        st.latest = original
        @test isequal(snap(st), saved)
        mktempdir() do dir
            path = joinpath(dir, "stationary")
            save_checkpoint(path, st)
            next = snap(step!(st))
            @test isequal(snap(load_checkpoint!(st, path)), saved)
            @test isequal(snap(step!(st)), next)
        end
    end
end
end
