# Run outside MPI in the CUDA device test environment. All data are deterministic.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
include("../../support/cuda_calls.jl")

const CU = parentmodule(CUDA.used_memory)
const INTERVAL = 1 / 1024
const STEPS = 256

function setup(T, n, background; count = 8prod(n))
    ps = ParticleSet{3,T}(count; q = 1, m = 1)
    fill!(ps.weight, zero(T))
    for p = 1:count
        I = CartesianIndices(n)[mod1(p, prod(n))]
        for d = 1:3
            ps.x[d][p] = I[d] - 1
        end
        # Eight mobile rows per node. One of the eight contributes
        # charge in the sheet. All others are force probes.
        ps.weight[p] = p <= prod(n) && I[1] == 2 ? one(T) : zero(T)
    end
    return init!(
        cuda_electrostatic_stepper(
            n,
            T.(n),
            device(ps);
            dt = T(INTERVAL),
            background_charge = background,
            shape = NGP(),
        ),
    )
end

function check(st, n, T, background)
    s = cuda_electrostatic_host_snapshot(st)
    t = s.step * INTERVAL
    @test s.time == t
    # Unit mesh widths. At every sample the charged plane stays
    # within its NGP cell. The resolved modes all have ky = kz = 0.
    field = [sum(sinpi(2k * (i - 1) / 7) / (π * k) for k = 1:3) for i = 0:6]
    expected = repeat(field, length(s.fields.rho) ÷ 7)
    e = maximum(abs, vec(s.fields.E[1]) .- expected)
    @test e <= 32eps(T)
    @test all(d -> maximum(abs, s.fields.E[d]) <= 32eps(T), 2:3)
    @test all(I -> s.fields.rho[I] == background + (I[1] == 2), CartesianIndices(n))
    ps = only(s.species)
    accel = repeat(field, length(ps.weight) ÷ 7)
    v = maximum(abs, ps.v[1] .- t .* accel)
    exact = [mod(i - 1, 7) + t^2 * accel[i] / 2 for i in eachindex(accel)]
    dx = ps.x[1] .- exact
    x = maximum(abs, dx .- 7 .* round.(dx ./ 7))
    @test v <= (32 + 2s.step) * eps(T) * t
    @test x <= (32 + 2s.step) * eps(T) * 7
    return (; step = s.step, e, x, v)
end

function physical(T, m, dir, background)
    n = (7, m, m)
    println((; T, n, count = 8prod(n), dt = INTERVAL, background))
    st = setup(T, n, background)
    next() = step!(st)
    for _ = 1:3
        next()
    end
    println(check(st, n, T, background))
    trace = transfers(next)
    println((; trace...))
    @test iszero(trace.uploaded) && 0 < trace.downloaded <= 128
    @test 0 < trace.calls <= 6
    pool = CU.pool_create(CUDA.device())
    function sample()
        GC.gc(true)
        CUDA.synchronize()
        attr(k) = Int(CU.attribute(UInt64, pool, k))
        return (;
            step = st.step,
            live = CUDA.used_memory(),
            used_high = attr(CU.MEMPOOL_ATTR_USED_MEM_HIGH),
            reserved = attr(CU.MEMPOOL_ATTR_RESERVED_MEM_CURRENT),
            reserved_high = attr(CU.MEMPOOL_ATTR_RESERVED_MEM_HIGH),
        )
    end
    println(sample())
    for flag in (CU.MEMPOOL_ATTR_USED_MEM_HIGH, CU.MEMPOOL_ATTR_RESERVED_MEM_HIGH)
        CU.attribute!(pool, flag, UInt64(0))
    end
    for _ = 1:4
        timed = CUDA.@timed for j = 1:(STEPS÷4)
            next()
        end
        println((; timed.time, timed.cpu_bytes, timed.gpu_bytes, sample()...))
    end
    @test st.step == STEPS + 4
    println(check(st, n, T, background))
    raw = joinpath(dir, "raw")
    arc = joinpath(dir, "archive")
    dest = setup(T, n, background; count = 3)
    for (name, op) in (
        (:setup, () -> setup(T, n, background)),
        (:diagnose, () -> cuda_electrostatic_host_diagnostics(st)),
        (:save, () -> save_checkpoint(raw, st)),
        (:archive, () -> archive_run(arc, st; rng_seed = 0)),
        (:load, () -> load_checkpoint!(dest, raw)),
        (:resume, () -> load_archive!(dest, arc)),
    )
        op()
        timed = CUDA.@timed op()
        println((; name, timed.time, timed.cpu_bytes, timed.gpu_bytes))
        if name === :diagnose
            @test timed.value.projected_gauss_error <= 64eps(T)
        end
    end
    before = cuda_electrostatic_host_snapshot(st)
    after = cuda_electrostatic_host_snapshot(step!(st))
    for (read!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
        dest = setup(T, n, background; count = 3)
        @test isequal(cuda_electrostatic_host_snapshot(read!(dest, path)), before)
        @test isequal(cuda_electrostatic_host_snapshot(step!(dest)), after)
    end
    println((; raw = filesize(raw), archive = filesize(arc)))
    flush(stdout)
end

println((;
    julia = VERSION,
    threads = Threads.nthreads(),
    cuda = Base.pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    driver = CUDA.driver_version(),
    runtime = CUDA.runtime_version(),
    shared = true,
))
@testset "Mobile probes of a charged sheet" begin
    for T in (Float32, Float64), m in (8, 16)
        mktempdir(dir -> physical(T, m, dir, zero(T)))
        if ARGS != ["ordinary"]
            mktempdir(dir -> physical(T, m, dir, inv(eps(T))))
        end
    end
end
