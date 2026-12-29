# This can also run with an unmodified checkout. The two weights are explicit.
using HybridPlasmaPIC, Test
import MPI, CUDA
@assert Threads.nthreads() == 1 && VERSION >= v"1.13"
@assert !MPI.Initialized() && CUDA.functional()
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "cuda_mpi_electrostatic", "reference.jl"))
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function launch!(f, args...)
    status = dev(zeros(Int64, 3))
    CUDA.@cuda fastmath = false threads = 64 blocks = 1 f(status, args...)
    CUDA.synchronize()
    return Array(status)
end
println((;
    julia = VERSION,
    cuda = pkgversion(CUDA),
    device = CUDA.name(CUDA.device()),
    source = pkgdir(HybridPlasmaPIC),
    mpi_started = MPI.Initialized(),
))
@testset "MPI/CUDA neutral qualification discriminator, one device" begin
    for (T, w, overflows) in
        ((Float32, 0x1p120, false), (Float32, 0x1p121, true), (Float64, 0x1p1016, true))
        extent, _, endpoint = neutral_path(T)
        x = dev(T[endpoint])
        weight = dev(T[w])
        key = dev(UInt64[0x0000000100000001])
        for slabs in (2, 4, 8)
            width = CELLS ÷ slabs
            owner = floor(Int, endpoint * slabs / extent)
            lo = owner * width + 1
            geo = (extent, extent / CELLS, CELLS, lo, lo + width - 1, TSC())
            plain = dev(zeros(T, width + 3))
            for s = 1:2
                rho = dev(zeros(T, width + 3))
                q = s == 1 ? -one(T) : one(T)
                args = (rho, x, weight, dev(UInt64[s]), copy(x), key, zero(UInt64), 1, s, q)
                @test all(iszero, launch!(K._dcp_pair_charge!, args..., geo..., 1))
                @test all(iszero, Array(rho))
                overflows && fill!(plain, zero(T))
                code = launch!(K._dcp_charge!, plain, x, weight, q, geo..., 1)
                @test code == (overflows ? [5, 1, 1] : [0, 0, 0])
                println((;
                    T,
                    w,
                    slabs,
                    endpoint,
                    q,
                    matched_empty = all(iszero, Array(rho)),
                    plain_status = code,
                    plain_max = maximum(abs, Array(plain)),
                ))
            end
            overflows || @test all(iszero, Array(plain))
        end
    end
    @test !MPI.Initialized()
end
