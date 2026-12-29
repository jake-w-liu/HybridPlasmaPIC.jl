using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
println((VERSION, Base.pkgversion(CUDA), CUDA.name(CUDA.device()), Threads.nthreads()))
flush(stdout)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function dev(p::ParticleSet{D,T}) where {D,T}
    return ParticleSet{D,T}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
end

function wave(n::NTuple{D}, T) where {D}
    p = ParticleSet{D,T}(prod(n))
    p.id .= eachindex(p.id)
    B = (ones(T, n), zeros(T, n), zeros(T, n))
    for (j, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            p.x[d][j] = I[d] - 1
        end
        a = (I[1] - 1) * 2 / n[1]
        B[2][j], B[3][j] = sinpi(a) / 64, cospi(a) / 64
        p.v[2][j], p.v[3][j] = cospi(a) / 64, -sinpi(a) / 64
    end
    model = HybridModel(IsothermalElectrons(T(0.5)))
    return cuda_hybrid_stepper(n, T.(n), model, dev(p); dt = T(1 / 256), B = map(dev, B))
end
# Isolated-process counters on host-array APIs only, with explicit
# dispatch to the original broader CUDACore method. No CUPTI or driver hooks.
const events = Vector{Tuple{Symbol,Int}}()
const measuring = Ref(false)
function Base.unsafe_copyto!(
    d::Array{T},
    j,
    s::CUDA.CuArray{T,N,CUDA.DeviceMemory},
    i,
    n,
) where {T,N}
    measuring[] && push!(events, (:download, sizeof(T) * n))
    return invoke(Base.unsafe_copyto!, Tuple{Array{T},Any,CUDA.CuArray{T},Any,Any}, d, j, s, i, n)
end
function Base.unsafe_copyto!(
    d::CUDA.CuArray{T,N,CUDA.DeviceMemory},
    j,
    s::Array{T},
    i,
    n,
) where {T,N}
    measuring[] && push!(events, (:upload, sizeof(T) * n))
    return invoke(Base.unsafe_copyto!, Tuple{CUDA.CuArray{T},Any,Array{T},Any,Any}, d, j, s, i, n)
end
function capture(f)
    empty!(events)
    measuring[] = true
    try
        f()
        CUDA.synchronize()
    finally
        measuring[] = false
    end
    return copy(events)
end

function timing(label, st, operation)
    operation(st)
    CUDA.synchronize()
    trials = map(1:7) do _
        z = CUDA.@timed begin
            operation(st)
            CUDA.synchronize()
        end
        (; t = z.time, cpu = z.cpu_bytes, gpu = z.gpu_bytes)
    end
    median(key) = sort(getproperty.(trials, key))[4]
    println((; label, ms = 1e3median(:t), cpu = median(:cpu), gpu = median(:gpu)))
    flush(stdout)
end

function benchmark(n, T)
    println((; n, T))
    flush(stdout)
    st = init!(wave(n, T))
    step!(st)
    marked = capture(() -> step!(st))
    copies = Dict(v => count(==(v), marked) for v in unique(marked))
    println((; copies))
    @test !isempty(marked) && maximum(last, marked) <= 24
    @test all(e -> first(e) === :download, marked)
    @test (:download, sizeof(T) * prod(n)) in capture(() -> cuda_hybrid_host_snapshot(st))
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        timing("initialize", st, init!)
        timing("step", st, step!)
        timing("diagnostics", st, cuda_hybrid_host_diagnostics)
        timing("save", st, s -> save_checkpoint(raw, s))
        timing("load", st, s -> load_checkpoint!(s, raw))
    end
    println((; maxrss = Sys.maxrss()))
end

@testset "Synchronized lifecycle and host array copies" begin
    checks = capture(() -> Array(dev(ones(Float32, 257))))
    @test (:upload, 1028) in checks && (:download, 1028) in checks
    benchmark((257,), Float64)
    benchmark((53, 7), Float32)
    benchmark((127, 32), Float32)
end
