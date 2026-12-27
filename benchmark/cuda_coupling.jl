# Time the public calls, including validation, private arrays, publication
# and completion on the caller stream. Keep the same resident inputs.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)

device(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
device(ps::ParticleSet{D,T}) where {T,D} = ParticleSet{D,T}(
    map(device, ps.x),
    map(device, ps.v),
    device(ps.weight),
    device(ps.id),
    device(ps.tag),
    ps.q,
    ps.m,
)

function full_trace(f)
    trace = (CUDA.@profile external = false f()).device
    downloaded = uploaded = internal = 0
    calls = 0
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        startswith(name, "[copy ") || continue
        bytes = Int(trace.size[i])
        if name == "[copy device to device memory]"
            internal += bytes
        elseif occursin("device to ", name)
            downloaded += bytes
            calls += 1
        elseif occursin(" to device memory", name)
            uploaded += bytes
        else
            error("Unclassified transfer $name")
        end
    end
    return (; downloaded, calls, uploaded, internal)
end

# Keep copy-only traces separate from full activity profiling so the
# measured operation can be bracketed without recording profiler setup.
const CP = CUDA.CUPTI
function transfers(f)
    activity = CP.ActivityConfig([CP.CUPTI_ACTIVITY_KIND_MEMCPY])
    CUDA.synchronize()
    CP.enable!(activity) do
        f()
        CUDA.synchronize()
    end
    downloaded = uploaded = internal = 0
    calls = 0
    CP.process(activity) do _, _, r
        r.kind == CP.CUPTI_ACTIVITY_KIND_MEMCPY || error("Unexpected CUPTI record")
        bytes = Int(r.bytes)
        if r.copyKind == UInt8(CP.CUPTI_ACTIVITY_MEMCPY_KIND_HTOD)
            uploaded += bytes
        elseif r.copyKind == UInt8(CP.CUPTI_ACTIVITY_MEMCPY_KIND_DTOH)
            downloaded += bytes
            calls += 1
        elseif r.copyKind == UInt8(CP.CUPTI_ACTIVITY_MEMCPY_KIND_DTOD)
            internal += bytes
        else
            error("Unclassified transfer $(r.copyKind)")
        end
    end
    dropped = Ref{Csize_t}(0)
    CP.cuptiActivityGetNumDroppedRecords(C_NULL, UInt32(0), dropped)
    iszero(dropped[]) || error("Incomplete CUPTI capture")
    return (; downloaded, calls, uploaded, internal)
end

function sample(T, m)
    n = (m, m, m)
    g = FourierGrid(n, T.(n))
    ps = ParticleSet{3,T}(8prod(n))
    for (i, I) in enumerate(CartesianIndices(n)), j = 0:7
        p = 8i - j
        for d = 1:3
            ps.x[d][p] = T((I[d] - 1) + 0.25 + ((j >> (d - 1)) & 1) * 0.5)
        end
        ps.weight[p] = T((mod(37p, 13) - 6) / 16)
    end
    host = ntuple(c -> [T((I[c] - 1) / m - 1 / 2) for I in CartesianIndices(n)], 3)
    input = device(ps)
    field = map(device, host)
    outputs() = ntuple(_ -> similar(input.weight), 3)
    together, split = outputs(), outputs()
    mesh = similar(first(field))
    shape = PCS()
    function separate()
        for c = 1:3
            gather_scalar!(split[c], field[c], input, g, shape)
        end
    end
    vector() = gather_vector!(together, field, input, g, shape)
    deposit() = deposit_scalar!(mesh, input, input.weight, g, shape)
    for work in (separate, vector, deposit)
        work()
        work()
    end
    @test map(Array, together) == map(Array, split)
    cpu = gather_vector!(map(similar, ps.v), host, ps, g, shape)
    @test all(map((x, y) -> maximum(abs, Array(x) - y) <= 16eps(T), together, cpu))
    rho = deposit_scalar!(zeros(T, n), ps, ps.weight, g, shape)
    @test maximum(abs, Array(mesh) - rho) <= 64eps(T)
    for c = 1:3
        @test abs(
            sum(Float64.(Array(together[c])) .* ps.weight) - sum(Float64.(Array(mesh)) .* host[c]),
        ) <= 32eps(T) * sum(abs, Float64.(ps.weight))
    end

    GC.gc(true)
    CUDA.synchronize()
    println((; T, m, markers = length(ps.weight), live = CUDA.used_memory()))
    for trial = 1:15
        for i in circshift(collect(1:3), trial - 1)
            name = (:separate, :vector, :deposit)[i]
            work = (separate, vector, deposit)[i]
            measurement = CUDA.@timed work()
            println((; trial, name, measurement.time, measurement.cpu_bytes, measurement.gpu_bytes))
        end
    end
    for (name, work) in ((:separate, separate), (:vector, vector), (:deposit, deposit))
        full = full_trace(work)
        println((; name, full))
        trace = transfers(work)
        println((; name, trace...))
        @test trace.calls == (name === :separate ? 3 : 1)
        @test trace.downloaded == 24trace.calls && iszero(trace.uploaded)
        @test trace.internal == (name === :deposit ? sizeof(mesh) : 3sizeof(input.weight))
    end
end

println((; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
@testset "Scalar and vector coupling" begin
    empty_op() = CUDA.synchronize()
    println((; empty_full = full_trace(empty_op), empty_copies = transfers(empty_op)))
    for T in (Float32, Float64), m in (8, 32)
        sample(T, m)
    end
end
