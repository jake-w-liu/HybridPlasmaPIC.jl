# Paired common inputs and counts of the weighted CUDA benchmark.
module CubicCost
using HybridPlasmaPIC, Test
import CUDA, MPI, LinearAlgebra
LinearAlgebra.BLAS.set_num_threads(1)
@assert !MPI.Initialized() && CUDA.functional() && CUDA.cuFFT.functional()
@assert Threads.nthreads() == LinearAlgebra.BLAS.get_num_threads() == 1
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
module Original
using HybridPlasmaPIC
import CUDA
const _CH = HybridPlasmaPIC
const K = Base.get_extension(_CH, :HybridPlasmaPICCUDAExt)
const _ch_flag! = K._ch_flag!
const _CUDARNOps = K._CUDARNOps
const _ch_index = K._ch_index
const _ch_zero = K._ch_zero
const _ch_supported = K._ch_supported
let f = joinpath(ENV["HPIC_PCS_OLD"], "ext", "cuda_hybrid", "cartesian_kernels.jl")
    txt = read(f, String)
    start = first(findfirst("@inline _cx_weights", txt))
    stop = first(findnext("# On Float32 grids", txt, start))
    Base.include_string(@__MODULE__, txt[start:stop-1], "before.jl")
end
end
gpu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function compare(T, shape, D)
    n = ntuple(d -> d == 1 ? 32 : d == 2 ? 16 : 8, D)
    k = 65537
    x = ntuple(d -> gpu([T(mod((p + 3d) * 17 / 32, n[d])) for p = 1:k]), D)
    f = ntuple(c -> gpu([T((sum(Tuple(I)) + c) / 128) for I in CartesianIndices(n)]), 3)
    a, b = ntuple(_ -> ntuple(_ -> gpu(zeros(T, k)), 3), 2)
    s = gpu(zeros(Int64, 3))
    dx = ntuple(_ -> one(T), D)
    function run(kernel, out)
        for _ = 1:16
            kernel(s, out, f, x, dx, n, shape, k; threads = 256, blocks = cld(k, 256))
        end
        CUDA.synchronize()
    end
    old =
        CUDA.@cuda launch = false fastmath = false Original._cx_gather!(s, a, f, x, dx, n, shape, k)
    new = CUDA.@cuda launch = false fastmath = false K._cx_gather!(s, b, f, x, dx, n, shape, k)
    run(old, a)
    run(new, b)
    function profile(h, out)
        z = CUDA.@timed run(h, out)
        (; us = z.time * 1e6 / 16, cpu = z.cpu_bytes, gpu = z.gpu_bytes)
    end
    profile(old, a)
    profile(new, b)
    rows = map(1:33) do i
        isodd(i) ? (profile(old, a), profile(new, b)) : reverse((profile(new, b), profile(old, a)))
    end
    @test map(Array, a) == map(Array, b)
    @test all(iszero, Array(s))
    med(a) = sort(a)[cld(length(a), 2)]
    t1 = med(map(r -> r[1].us, rows))
    t2 = med(map(r -> r[2].us, rows))
    ratio = med(map(r -> r[2].us / r[1].us, rows))
    host = med(map(r -> r[2].cpu, rows))
    bytes = med(map(r -> r[2].gpu, rows))
    regs = map(CUDA.registers, (old, new))
    @test bytes == 0 && all(row -> row[1].gpu == row[2].gpu == 0, rows)
    println("SAMPLES ", (; T, shape, D, rows))
    println((; n, k, T, shape, t1, t2, ratio, regs, host, bytes))
    flush(stdout)
end
@testset "Paired CUDA gather" for T in (Float32, Float64), D in (1, 3), shape in (CIC(), PCS())
    compare(T, shape, D)
end

end
