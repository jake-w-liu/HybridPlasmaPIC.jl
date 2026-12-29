# Run in its own Julia process. The counters specialize only the two
# CUDACore array transfer APIs and invoke the broader original methods.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() ||
    error("A physical NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const events = Tuple{Symbol,Int}[]
const active = Ref(false)

function Base.unsafe_copyto!(
    d::Array{T},
    j,
    s::CUDA.CuArray{T,N,CUDA.DeviceMemory},
    i,
    n,
) where {T,N}
    active[] && push!(events, (:download, sizeof(T) * n))
    return invoke(Base.unsafe_copyto!, Tuple{Array{T},Any,CUDA.CuArray{T},Any,Any}, d, j, s, i, n)
end

function Base.unsafe_copyto!(
    d::CUDA.CuArray{T,N,CUDA.DeviceMemory},
    j,
    s::Array{T},
    i,
    n,
) where {T,N}
    active[] && push!(events, (:upload, sizeof(T) * n))
    return invoke(Base.unsafe_copyto!, Tuple{CUDA.CuArray{T},Any,Array{T},Any,Any}, d, j, s, i, n)
end

function capture(f)
    empty!(events)
    active[] = true
    try
        f()
        CUDA.synchronize()
    finally
        active[] = false
    end
    return copy(events)
end

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function model(n, ppc, proof)
    p = ParticleSet{1,Float32}(n * ppc; q = -1, m = 1)
    for i in eachindex(p.weight)
        p.x[1][i] = mod(i - 1, n) + 0.125f0
        p.weight[i] = 1 / ppc
        p.v[2][i] = 0.125f0
        p.v[3][i] = -0.0625f0
    end
    ps = ParticleSet{1,Float32}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    return cuda_yee_em_stepper(
        (n,),
        (Float32(n),),
        ps;
        dt = 1 / 32,
        shape = TSC(),
        background_charge = 1,
        mean_electric_x = 1 / 8,
        subcycles = 2,
        boris_certificate = proof,
        current_correction = :longitudinal,
    )
end

function record(n, ppc, proof)
    state = model(n, ppc, proof)
    ctx, stream = CUDA.context(), CUDA.stream()
    @test state.stream != stream
    init!(state)
    step!(state)
    init_copies = capture(() -> init!(state))
    step!(state)
    owned = X._cye_owned(state)
    bytes = sum(sizeof, owned)
    addresses = sort!(UInt.(pointer.(owned)))
    samples = [CUDA.@timed step!(state) for _ = 1:9]
    step_copies = capture(() -> step!(state))
    now = X._cye_owned(state)
    @test addresses == sort!(UInt.(pointer.(now)))
    @test sum(sizeof, now) == bytes
    @test CUDA.context() == ctx && CUDA.stream() == stream
    report = capture(() -> cuda_yee_em_host_snapshot(state))
    @test (:download, 4n) in report && (:download, 8n * ppc) in report
    @test !isempty(init_copies) && maximum(last, init_copies) <= 90 * sizeof(Int64)
    @test !isempty(step_copies) && maximum(last, step_copies) <= 3 * sizeof(Int64)
    @test all(e -> first(e) == :download, step_copies)
    summary(rows) = Dict(v => count(==(v), rows) for v in unique(rows))
    println((;
        n,
        ppc,
        proof,
        owned_bytes = bytes,
        median_ms = sort([s.time * 1000 for s in samples])[5],
        cpu_bytes = extrema(s.cpu_bytes for s in samples),
        gpu_bytes = extrema(s.gpu_bytes for s in samples),
        init_copies = summary(init_copies),
        step_copies = summary(step_copies),
    ))
    return nothing
end

println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
@testset "Float32 resident Yee transfers and allocations" begin
    control = capture(() -> Array(device(ones(Float32, 257))))
    @test (:upload, 1028) in control && (:download, 1028) in control
    for proof in (:batch, :particle), n in (257, 4096)
        record(n, 4, proof)
    end
end
