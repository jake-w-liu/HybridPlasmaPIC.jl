module CUDAYeeOwnerTests
using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The Yee binding suite requires a physical NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

device(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
function marker(T, n, x)
    h = ParticleSet{1,T}(n; q = 1, m = 1)
    only(h.x) .= x
    h.v[1] .= 0.25
    h.weight .= 0.125
    return ParticleSet{1,T}(
        map(device, h.x),
        map(device, h.v),
        device(h.weight),
        device(h.id),
        device(h.tag),
        h.q,
        h.m,
    )
end

@testset "Periodic Yee owner identity $T" for T in (Float32, Float64)
    p = marker(T, 1, 1)
    st = init!(cuda_yee_em_stepper((8,), (T(8),), p; dt = 1 / 8))
    seed = cuda_yee_em_host_snapshot(st)
    clone = ParticleSet{1,T}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m)
    @test clone !== p && only(clone.x) === only(p.x)
    mktempdir() do dir
        path = joinpath(dir, "raw")
        save_checkpoint(path, st)
        original = read(path)
        st.species[1] = clone
        @test_throws "population binding" step!(st)
        @test_throws "population binding" init!(st)
        @test_throws "population binding" save_checkpoint(path, st)
        @test_throws "population binding" load_checkpoint!(st, path)
        @test read(path) == original
        st.species[1] = p
        @test isequal(cuda_yee_em_host_snapshot(st), seed)
        # A different particle count on the original owner remains legal.
        replacement = marker(T, 2, 2)
        p.x, p.v = replacement.x, replacement.v
        p.weight, p.id, p.tag = replacement.weight, replacement.id, replacement.tag
        @test init!(st, p) === st
        @test st.counts == [2]
        @test load_checkpoint!(st, path) === st
        @test isequal(cuda_yee_em_host_snapshot(st), seed)
        @test step!(st, p) === st
        @test only(p.x) !== st.motion[1].x
    end
end

end
