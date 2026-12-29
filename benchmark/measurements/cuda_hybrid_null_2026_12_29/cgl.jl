using LinearAlgebra
LinearAlgebra.BLAS.set_num_threads(1)
using HybridPlasmaPIC, Test
import CUDA
@assert VERSION == v"1.13.5"
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println(
    "julia=",
    VERSION,
    " cuda=",
    pkgversion(CUDA),
    " gpu=",
    CUDA.name(CUDA.device()),
    " BLAS=",
    BLAS.get_num_threads(),
    " path=",
    pathof(HybridPlasmaPIC),
)
const H = HybridPlasmaPIC
const CX = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
gpu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
to_device(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(gpu, p.x), map(gpu, p.v), gpu(p.weight), gpu(p.id), gpu(p.tag), p.q, p.m)
function cgl(n::NTuple{D}, T, direction, transverse, axis, perp; timed = false) where {D}
    B = ntuple(3) do d
        fill(d == axis ? T(1) : d == direction ? T(transverse) : zero(T), n)
    end
    p = ParticleSet{D,T}(prod(n))
    for (j, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            p.x[d][j] = I[d] - 1
        end
        p.weight[j] = (iseven(I[perp ? axis : D]) ? T(0.5) : one(T))
    end
    scale = maxintfloat(T) / 2
    c = perp ? CGLElectrons{T}(scale, zero(T)) : CGLElectrons{T}(zero(T), scale)
    st = init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(c),
            to_device(p);
            dt = T(1 / 1024),
            B = map(gpu, B),
            shape = NGP(),
        ),
    )
    x = cuda_hybrid_host_snapshot(st)
    dev = map(a -> maximum(abs, a), x.fields.gradp)
    dc = map(a -> maximum(abs, a), x.fields.E)
    println((; T, n, axis, direction, transverse, perp, dev, dc))
    flush(stdout)
    if timed
        kernel() =
            CX._ch_scope(st) do
                f = st.fields
                CX._cx_cgl_force!(st, f, f.n, f.B)
            end
        kernel()
        kernel()
        t = [@timed(kernel()) for _ = 1:15]
        println(
            "seconds=",
            sort(getproperty.(t, :time))[8],
            " bytes=",
            sort(getproperty.(t, :bytes))[8],
        )
        flush(stdout)
    end
end
for T in (Float32, Float64)
    cgl((53, 7), T, 3, 0, 1, false; timed = true)
    cgl((7, 53), T, 3, 0, 1, true)
    cgl((53, 7), T, 3, 1 / 8, 1, false; timed = true)
    cgl((53, 7), T, 3, 1, 1, false)
    cgl((53, 7, 3), T, 2, 1 / 8, 1, false; timed = true)
    cgl((53, 7, 3), T, 2, 1, 1, false)
end
