# Compare complete public operations on identical resident particles.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
include("support/cuda_calls.jl")
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

# A one-pass alternative stages each image, then copies the candidate
# into the original storage after validation. Use the identical image
# map, public storage checks, status protocol and stream.
function stage!(status, out, x, charts, n)
    p = K._ch_index()
    if p <= n
        @inbounds for d in eachindex(x)
            a = x[d][p]
            y = K._cm_image(a, charts[d])
            isfinite(a) && charts[d][1] <= y < charts[d][2] || K._ch_flag!(status, 1, p, d)
            out[d][p] = y
        end
    end
    return nothing
end

function staged!(ps, lo, hi)
    HybridPlasmaPIC._boris_accuracy_mode() || error("unsupported arithmetic")
    n = HybridPlasmaPIC._check_particle_storage_axes(ps)
    bounds = HybridPlasmaPIC._validated_open_interval(lo, hi, eltype(ps))
    charts = map(K._cm_chart, bounds...)
    ctx, dev = CUDA.context(), CUDA.device()
    K._cx_check_particles(ps, (ps.q, ps.m), ctx, dev)
    inputs = (ps.v..., ps.weight, ps.id, ps.tag)
    for a in (inputs..., ps.x...)
        K._ch_vector_binding(a, n, ctx, dev)
    end
    K._cc_disjoint(ps.x, inputs)
    st = K._cc_stage((; stream = CUDA.stream()))
    out = map(similar, ps.x)
    K._ch_enqueue!(st, "periodic image", stage!, n, out, ps.x, charts)
    K._ch_status!(st.status, st.stream, "periodic image")
    foreach(copyto!, ps.x, out)
    CUDA.synchronize(st.stream)
    return ps
end

function bench(T, n)
    host = ParticleSet{3,T}(n; q = -1, m = 2)
    for d = 1:3, j = 1:n
        host.x[d][j] = T(mod(19j + 7d, 128) - 67) / 16
        host.v[d][j] = T(mod(5j + d, 7) - 3) / 8
    end
    lo, hi = T.((-0.5, 1.25, -2.25)), T.((1.0, 2.125, -1.0))
    reference = apply_periodic!(deepcopy(host), lo, hi)
    a, b, c, u, v = ntuple(_ -> device(host), 5)
    E, B, dt = T.((0.0, 0.125, 0.0625)), T.((1, 0.5, -0.25)), T(0.125)
    fields(q) = map(x -> device(fill(x, n)), q)
    e, f = fields(E), fields(B)
    mid = map(similar, c.x)
    initial = map(copy, u.x)
    fresh!(p) = foreach(copyto!, p.x, initial)
    uniform() = push_uniform!(a, E, B, dt)
    gathered() = push_gathered!(b, e, f, dt)
    centered() = push_gathered!(c, e, f, dt; xmid = mid)
    staged() = staged!(u, lo, hi)
    repeated() = apply_periodic!(v, lo, hi)
    jobs = (; uniform, gathered, centered, staged, repeated)
    function reset()
        fresh!(u)
        fresh!(v)
        CUDA.synchronize()
    end
    function verify()
        @test map(Array, u.x) == map(Array, v.x) == reference.x
        @test map(Array, a.v) == map(Array, b.v) == map(Array, c.v)
        @test map(Array, a.x) == map(Array, b.x) == map(Array, c.x)
    end
    for _ = 1:3
        reset()
        foreach(work -> work(), values(jobs))
        verify()
    end
    GC.gc(true)
    CUDA.synchronize()
    println((; T, n, live = CUDA.used_memory()))
    for trial = 1:15
        reset()
        for name in circshift(collect(keys(jobs)), trial - 1)
            work = jobs[name]
            m = CUDA.@timed work()
            println((; trial, name, m.time, m.gpu_bytes, m.cpu_bytes))
        end
        verify()
    end
    for name in keys(jobs)
        reset()
        work = jobs[name]
        trace = transfers(work)
        println((; name, trace...))
        @test trace.calls == 1 && trace.downloaded == 24 && trace.uploaded == 0
        @test trace.internal == (name === :staged ? 3n * sizeof(T) : 0)
    end
end

println((; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
@testset "Coordinate staging and device motion" begin
    for T in (Float32, Float64), n in (4096, 262144)
        bench(T, n)
    end
end
