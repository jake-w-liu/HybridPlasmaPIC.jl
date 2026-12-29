include("header.jl")
include("plasma.jl")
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
@testset "DeviceMemory array API transfers" begin
    checks = capture(() -> Array(device(ones(Float32, 257))))
    @test (:upload, 1028) in checks && (:download, 1028) in checks
    for n in ((17, 15), (7, 7, 7)), cam in (false, true)
        g = plasma(n)
        st = init!(make_hybrid(g, TSC(), cam))
        step!(st)
        e = capture(() -> step!(st))
        s = capture(() -> snap(st, cam))
        observed = Dict(v => count(==(v), e) for v in unique(e))
        println("ARRAY COPIES ", (n, cam, observed, maximum(last, s)))
        @test !isempty(e) && maximum(last, e) <= 24
        @test (:download, 4prod(n)) in s
        @test count(==((:download, 8prod(n))), s) >= length(n)
    end
end
