using HybridPlasmaPIC, Test, Serialization
import CUDA, MPI
@assert !MPI.Initialized() && VERSION >= v"1.13"
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
@show VERSION pkgversion(CUDA) pathof(HybridPlasmaPIC) CUDA.name(CUDA.device())
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const H = HybridPlasmaPIC
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
const snap = cuda_hybrid_host_snapshot
# Four nodes exactly sample the sine. At x = 0, 2 the two large
# contributions cancel and the normal Hall force remains. A stationary
# marker observes precisely h*Eforce/2 after priming and Boris.
@testset "Hall kick beneath pressure balance $T $live" for T in (Float32, Float64),
    live in (true, false)

    A, k, h = ldexp(one(T), T === Float32 ? -30 : -60), T(pi / 2), T(1 / 16)
    C, S = T[1, 0, -1, 0], T[0, 1, 0, -1]
    n = live ? ones(T, 4) : 2 .+ S
    p = ParticleSet{1,T}(8)
    p.x[1] .= repeat(T[0, 1, 2, 3], 2)
    p.weight .= repeat(n ./ 2, 2)
    p.v[2][5:8] .= -2k .* C ./ n
    B = (zeros(T, 4), zeros(T, 4), A .* (1 .+ S ./ 2))
    pe = live ? device(A .* (2 .+ S)) : nothing
    law = live ? TransportElectrons(T(1.5)) : IsothermalElectrons(A)
    st = init!(
        cuda_hybrid_stepper(
            (4,),
            (T(4),),
            HybridModel(law; η = 1 / 4),
            device(p);
            shape = NGP(),
            B = map(device, B),
            pe,
            dt = h,
        ),
    )
    first = cuda_hybrid_host_snapshot(st)
    f = first.fields
    expected = -(k * A^2 / 2) .* C ./ n
    @test f.n == n
    @test f.J[2] == -(k * A / 2) .* C
    @test f.gradp[1] == (k * A) .* C
    @test f.E[1] == expected
    @test f.E[2] == f.J[2] ./ 4
    if live
        @test first.Eforce[1] == expected
    end
    @test all(!iszero, expected[[1, 3]])
    step!(st)
    @test only(cuda_hybrid_host_snapshot(st).species).v[1][1:4] == (h / 2) .* expected
end
