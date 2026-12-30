# D1 public entry with a weak Hall component under a larger motional term.
using HybridPlasmaPIC, Test
import CUDA
@assert VERSION >= v"1.13"
CUDA.functional() && CUDA.cuFFT.functional() || error("Require CUDA and cuFFT")
CUDA.allowscalar(false)
dev(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
dev(p::ParticleSet{1,T}) where {T} =
    ParticleSet{1,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
@testset "Transverse Hall balance $T $r $live" for T in (Float32, Float64),
    r in (0, 1, 2),
    live in (true, false)

    k, h = T(pi / 2), T(1 / 16)
    δ = T === Float32 ? T(2.0^-26) : T(2.0^-55)
    # B=(0,C+δS,C-S), J=(0,k*(S+C), k*(δ*C-S)).
    C, S = T[1, 0, -1, 0], T[0, 1, 0, -1]
    p = ParticleSet{1,T}(8; q = 1, m = 1)
    p.x[1] .= repeat(T[0, 1, 2, 3], 2)
    fill!(p.weight, T(0.5))
    p.v[2][5:8] .= 2k .* (S .+ C)
    p.v[3][5:8] .= (2r * k) .* (δ .* C .- S)
    B = (zeros(T, 4), C .+ δ .* S, C .- S)
    law = live ? TransportElectrons(T(1.5)) : IsothermalElectrons(zero(T))
    st = init!(
        cuda_hybrid_stepper(
            (4,),
            (T(4),),
            HybridModel(law; η = 1 / 4),
            dev(p);
            dt = h,
            shape = NGP(),
            B = map(dev, B),
        ),
    )
    a = cuda_hybrid_host_snapshot(st)
    f = a.fields
    @test all(isone, f.n)
    @test f.J[2] == k .* (S .+ C)
    @test f.J[3] == k .* (δ .* C .- S)
    @test f.ui[2] == f.J[2]
    @test f.ui[3] == r .* f.J[3]
    # Exact per-node represented force. At x=0 both large products are k.
    expected = (r - 1) * k * δ
    @show T r live f.E[1][1] a.Eforce[1][1] expected
    @test f.E[1][1] == expected
    @test a.Eforce[1][1] == expected
    step!(st)
    first = only(cuda_hybrid_host_snapshot(st).species).v[1][1]
    @test first == (h / 2) * expected
end
