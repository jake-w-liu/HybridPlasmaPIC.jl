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
