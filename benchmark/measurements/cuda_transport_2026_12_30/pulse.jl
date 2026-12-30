# Small Ohmic increments lie below half a single precision ulp.
# Each RK subcycle heats the electrons even though the field is force free.
using HybridPlasmaPIC, Test
import CUDA, MPI
@assert !MPI.Initialized() && VERSION >= v"1.13"
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device())
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

@testset "Accumulated Joule work" begin
    T = Float32
    p = ParticleSet{1,T}(4)
    p.x[1] .= 0:3
    row = ParticleSet{1,T}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    B = map(dev, (zeros(T, 4), T[1, 0, -1, 0] ./ 512, T[0, 1, 0, -1] ./ 512))
    m = HybridModel(TransportElectrons(T(1.5)); η = 1 / 4)
    st = init!(
        cuda_hybrid_stepper(
            (4,),
            (T(4),),
            m,
            row;
            dt = T(1 / 64),
            NB = 2,
            B,
            pe = dev(ones(T, 4)),
            shape = NGP(),
        ),
    )
    for _ = 1:64
        step!(st)
    end
    s = cuda_hybrid_host_snapshot(st)
    value = 1 - expm1(-pi^2 / 8) / (4 * 512^2)
    @show s.fields.pe value T(value)
    @test s.time == 1
    @test all(a -> all(iszero, a), only(s.species).v)
    if only(ARGS) == "before"
        @test all(isone, s.fields.pe)
        @test T(value) > 1 + 5eps(T)
    else
        @test only(ARGS) == "after"
        @test all(==(T(value)), s.fields.pe)
        @test maximum(abs, s.fields.pe .+ s.pressure_error .- value) < 1e-11
    end
end
