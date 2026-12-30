using HybridPlasmaPIC, Test, Serialization
import CUDA, MPI
@assert VERSION >= v"1.13" && Threads.nthreads() == 1 && !MPI.Initialized()
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device())
const fixed = only(ARGS) == "after"
dev(v::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(v)
@testset "Cold transport requires its Fourier policy" begin
    for compensated in (false, true), eta in (0, 1 / 4)
        T = Float32
        p = ParticleSet{1,T}(4)
        p.x[1] .= 0:3
        fill!(p.weight, one(T))
        ions = ParticleSet{1,T}(
            map(dev, p.x),
            map(dev, p.v),
            dev(p.weight),
            dev(p.id),
            dev(p.tag),
            p.q,
            p.m,
        )
        model = HybridModel(TransportElectrons(T(1.5)); η = eta)
        st = init!(
            cuda_hybrid_stepper(
                (4,),
                (T(4),),
                model,
                ions;
                shape = NGP(),
                dt = T(1 / 32),
                particle_coordinates = compensated ? :compensated : nothing,
            ),
        )
        snap = cuda_hybrid_host_snapshot
        s = snap(st)
        @test s.configuration.fourier === :derivative_null_v1
        @test s.schema == 39 + 2compensated + !iszero(eta)
        mktempdir() do dir
            raw = joinpath(dir, "raw")
            archive = joinpath(dir, "archive")
            archive_run(archive, st; rng_seed = 269)
            metadata = HybridPlasmaPIC.load_run(archive).meta
            bad = (; s..., configuration = Base.structdiff(s.configuration, (; fourier = nothing)))
            serialize(raw, bad)
            HybridPlasmaPIC.save_run(archive, bad, metadata)
            for (file, load!) in ((raw, load_checkpoint!), (archive, load_archive!))
                if fixed
                    @test_throws "requires its Fourier checkpoint policy" load!(st, file)
                    @test isequal(snap(st), s)
                else
                    load!(st, file)
                    @test isequal(snap(st), bad)
                    init!(st)
                    @test isequal(snap(st), s)
                end
                println((; schema = s.schema, format = basename(file), rejected = fixed))
            end
        end
    end
end
