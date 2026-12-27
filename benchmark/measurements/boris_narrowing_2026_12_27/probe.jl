# Run once with the original source, then with the checked conversions.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
include("../../support/cuda_calls.jl")
println((; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))

function witness(backend, kind, dt)
    ps = backend(ParticleSet{1,Float32}(1; q = 2.0^75))
    a = 2.0^75
    E = (a, 0.0, 0.0)
    B = (0.0, 0.0, 0.0)
    field(x) = backend(Float32[x])
    mid = (field(123),)
    accepted = try
        if kind === :uniform
            push_uniform!(ps, E, B, dt)
        else
            push_gathered!(ps, map(field, E), map(field, B), dt; xmid = mid)
        end
        true
    catch err
        err isa ArgumentError || rethrow()
        false
    end
    vx, xmid = only(Array(ps.v[1])), only(Array(mid[1]))
    println((; backend, kind, dt, accepted, impulse = ps.q * a * dt, vx, xmid))
end

function trial(f, gpu)
    if gpu
        m = CUDA.@timed f()
        return m.time, m.cpu_bytes, m.gpu_bytes
    end
    m = @timed f()
    return m.time, m.bytes, 0
end

function measure(backend, T, n)
    a, b = ntuple(_ -> backend(ParticleSet{3,T}(n; q = -1, m = 2)), 2)
    E, B = (0.125, -0.25, 0.5), (0.0, 0.0, 0.0)
    fields(t) = map(x -> backend(fill(T(x), n)), t)
    e, f = fields(E), fields(B)
    mid = map(similar, b.x)
    dt = 0.125
    uniform() = push_uniform!(a, E, B, dt)
    gathered() = push_gathered!(b, e, f, dt; xmid = mid)
    gpu = backend === device
    println((; backend, T, n))
    for k = 1:18
        jobs = isodd(k) ? (uniform, gathered) : (gathered, uniform)
        for job in jobs
            time, host, resident = trial(job, gpu)
            k <= 3 && continue
            kind = job === uniform ? :uniform : :gathered
            println((; k, kind, time, host, resident))
            @test resident == (gpu ? 24 : 0)
            gpu || @test iszero(host)
        end
    end
    # The acceleration is constant. All intermediate values are exact dyadics.
    for d = 1:3
        v = -18 * dt * E[d] / 2
        x = 19 * dt * v / 2
        @test all(==(v), Array(a.v[d])) && all(==(v), Array(b.v[d]))
        @test all(==(x), Array(a.x[d])) && all(==(x), Array(b.x[d]))
        @test all(==(x - dt * v / 2), Array(mid[d]))
    end
    flush(stdout)
end

@testset "Mixed-precision Boris calls" begin
    for backend in (identity, device), kind in (:uniform, :gathered)
        for h in (2.0^-151, -2.0^-151, prevfloat(Float64(2floatmin(Float32))), -0.0)
            witness(backend, kind, h)
        end
    end
    for backend in (identity, device), T in (Float32, Float64), n in (4096, 262144)
        measure(backend, T, n)
    end
end
