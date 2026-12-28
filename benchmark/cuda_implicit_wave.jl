# Run in either CUDA environment of tools/cuda_tests.jl, outside MPI.
# Pass --cost for synchronized warm-step samples and a CUPTI trace.
using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("this experiment requires NVIDIA and cuFFT")
CUDA.allowscalar(false)
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
const LIGHT = 2.0
const AMPLITUDE = 0.125

# Electrons at nodes. The transverse electric and velocity vectors rotate in
# space. The face-to-node magnetic gather is parallel to v, so v cross B = 0.
function wave(n, h, sign; repeats = 1, ppc = 1, options...)
    L = 8.0 * repeats
    dx = L / n
    wavelength = n ÷ repeats
    @assert n == repeats * wavelength
    x = [mod(j, wavelength) * (2 / wavelength) for j = 0:(n-1)]
    E = (zeros(n), AMPLITUDE .* cospi.(x), (sign * AMPLITUDE) .* sinpi.(x))
    ps = ParticleSet{1,Float64}(n * ppc; q = -1, m = 1)
    ps.x[1] .= repeat(collect(0:(n-1)) .* dx; inner = ppc)
    fill!(ps.weight, dx / ppc)
    ions = ParticleSet{1,Float64}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
    st = cuda_implicit_yee_em_stepper(
        (n,),
        (L,),
        ions;
        E = map(device, E),
        c = LIGHT,
        dt = h,
        background_charge = 1,
        atol = 1e-14,
        rtol = 1e-13,
        options...,
    )
    return init!(st)
end

# Unit plasma frequency. Node PCS has Fourier multiplier (2 + cos(k dx))/3.
# The continuum reference uses the same sample locations at nodes and faces.
function target(n, t, sign; h = 0.0, continuum = false, schedule = nothing)
    dx = 8 / n
    k = continuum ? pi / 4 : 2sinpi(1 / n) / dx
    S = continuum ? 1.0 : (2 + cospi(2 / n)) / 3
    omega = hypot(LIGHT * k, S)
    phase = t * (iszero(h) ? omega : 2atan(omega * h / 2) / h)
    schedule === nothing || (phase = sum(dt -> 2atan(omega * dt / 2), schedule))
    j = collect(0:(n-1))
    nodes = cispi.(2 .* j ./ n)
    faces = cispi.((2 .* j .+ 1) ./ n)
    pair(z) = (real.(z), sign .* imag.(z))
    a = AMPLITUDE * sin(phase) / omega
    return (
        E = pair(AMPLITUDE * cos(phase) .* nodes),
        B = pair((sign * k * a) .* faces),
        v = pair((-S * a) .* nodes),
    )
end

function errors(a, reference)
    p = only(a.species)
    diff(u, v) = maximum(d -> maximum(abs, u[d+1] - v[d]), 1:2)
    return [diff(a.fields.E, reference.E), diff(a.fields.B, reference.B), diff(p.v, reference.v)]
end

function solve(n, steps, sign)
    h = 1.0 / steps
    st = wave(n, h, sign)
    for _ = 1:steps
        step!(st)
    end
    a = cuda_implicit_yee_em_host_snapshot(st)
    p = only(a.species)
    ref = target(n, 1, sign; h)
    discrete = errors(a, ref)
    @test maximum(discrete) < 1e-10
    @test maximum(abs, p.x[1] .- collect(0:(n-1)) .* (8 / n)) < 1e-10
    for x in (p.v[1], a.fields.E[1], a.fields.B[1], a.fields.rho, a.impulse[1])
        @test maximum(abs, x) < 1e-10
    end
    old = target(n, 1 - h, sign; h)
    S = (2 + cospi(2 / n)) / 3
    for d = 1:2
        impulse = -(h * S / 2) .* (old.v[d] .+ ref.v[d])
        @test maximum(abs, a.impulse[d+1] - impulse) < 1e-10
    end
    report = cuda_implicit_yee_em_host_diagnostics(st).latest
    @test abs(report.work.energy_defect) < 1e-11
    @test max(report.gauss, report.continuity) < 1e-11
    temporal = errors(a, target(n, 1, sign))
    total = errors(a, target(n, 1, sign; continuum = true))
    spatial = errors(a, target(n, 1, sign; h, continuum = true))
    println((; n, steps, sign, discrete, temporal, spatial, total))
    return (; temporal, spatial, total)
end

function check_orders(name, errors)
    for (lo, hi) in zip(errors, errors[2:end])
        orders = log2.(lo ./ hi)
        println((; name, orders))
        @test all(1.9 .< orders .< 2.1)
    end
end

function profile_wave(n, ppc)
    st = wave(n, 1 / 8, -1; ppc, repeats = n ÷ 16)
    for _ = 1:3
        step!(st)
    end
    GC.gc(true)
    CUDA.synchronize()
    CU = parentmodule(CUDA.used_memory)
    pool = CU.pool_create(CUDA.device())
    for flag in (CU.MEMPOOL_ATTR_USED_MEM_HIGH, CU.MEMPOOL_ATTR_RESERVED_MEM_HIGH)
        CU.attribute!(pool, flag, UInt64(0))
    end
    println((; n, ppc, live = CUDA.used_memory()))
    for trial = 1:15
        m = CUDA.@timed step!(st)
        println((; trial, m.time, m.cpu_bytes, m.gpu_bytes, st.last.iterations))
    end
    high(attr) = Int(CU.attribute(UInt64, pool, attr))
    println((;
        live = CUDA.used_memory(),
        used_high = high(CU.MEMPOOL_ATTR_USED_MEM_HIGH),
        reserved_high = high(CU.MEMPOOL_ATTR_RESERVED_MEM_HIGH),
        process_peak = Sys.maxrss(),
    ))
    result = CUDA.@profile external = false step!(st)
    trace = result.device
    counts = Dict{Tuple{String,Int},Int}()
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        startswith(name, "[copy ") || continue
        key = (name, Int(trace.size[i]))
        counts[key] = get(counts, key, 0) + 1
    end
    isempty(counts) && error("CUPTI recorded no transfers")
    for ((direction, bytes), calls) in sort!(collect(counts); by = first)
        println((; direction, bytes, calls))
    end
    a = cuda_implicit_yee_em_host_snapshot(st)
    ref = target(16, 19 / 8, -1; h = 1 / 8)
    repeat_error(x, y, p) = maximum(abs, x - repeat(y; inner = p, outer = n ÷ 16))
    for d = 1:2
        @test repeat_error(a.fields.E[d+1], ref.E[d], 1) < 1e-10
        @test repeat_error(a.fields.B[d+1], ref.B[d], 1) < 1e-10
        @test repeat_error(only(a.species).v[d+1], ref.v[d], ppc) < 1e-10
    end
    println((; a.step, a.time, a.latest.iterations, a.latest.gauss, a.latest.continuity))
end

# Keep this driver usable against the fixed-only parent. Each record
# includes a first full call to each service followed by warmed calls.
function interval_cost(n, policy, pair, directory)
    ppc = 16
    options = policy === :fixed ? (;) : (; variable_dt = true)
    schedule = ntuple(i -> policy === :alternating ? (isodd(i) ? 1 / 16 : 3 / 16) : 1 / 8, 18)
    setup() = wave(n, 1 / 8, -1; ppc, repeats = n ÷ 16, options...)
    function sample(f, operation, trial)
        m = CUDA.@timed f()
        println((;
            pair,
            n,
            policy,
            operation,
            trial,
            m.time,
            m.cpu_bytes,
            m.gpu_bytes,
            peak = Sys.maxrss(),
        ))
        return m.value
    end
    st = setup()
    for index = 1:3
        st = sample(setup, :setup, index)
    end
    run!(i) = step!(st; dt = schedule[i])
    for index = 1:3
        run!(index)
    end
    GC.gc(true)
    CUDA.synchronize()
    for i = 4:18
        sample(() -> run!(i), :step, i - 3)
    end
    a = cuda_implicit_yee_em_host_snapshot(st)
    @test a.step == length(schedule)
    @test a.time == sum(schedule)
    ref = target(16, a.time, -1; schedule)
    repeat_error(x, y, p) = maximum(abs, x - repeat(y; inner = p, outer = n ÷ 16))
    for d = 1:2
        @test repeat_error(a.fields.E[d+1], ref.E[d], 1) < 1e-10
        @test repeat_error(a.fields.B[d+1], ref.B[d], 1) < 1e-10
        @test repeat_error(only(a.species).v[d+1], ref.v[d], ppc) < 1e-10
    end
    target_st = setup()
    raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
    for (operation, f) in (
        (:diagnostics, () -> cuda_implicit_yee_em_host_diagnostics(st)),
        (:save, () -> save_checkpoint(raw, st)),
        (:load, () -> load_checkpoint!(target_st, raw)),
        (:archive, () -> archive_run(archive, st; rng_seed = 47)),
        (:resume, () -> load_archive!(target_st, archive)),
    )
        for trial = 0:3
            sample(f, operation, trial)
        end
        if operation in (:resume, :load)
            @test isequal(a, cuda_implicit_yee_em_host_snapshot(target_st))
        end
    end
    println((;
        n,
        policy,
        pair,
        a.step,
        a.time,
        a.latest.gauss,
        a.latest.continuity,
        a.latest.iterations,
    ))
    if pair == 1
        trace = (CUDA.@profile external = false step!(st; dt = first(schedule))).device
        counts = Dict{Tuple{String,Int},Int}()
        for i in eachindex(trace.name)
            name = strip(trace.name[i])
            startswith(name, "[copy ") || continue
            key = (name, Int(trace.size[i]))
            counts[key] = get(counts, key, 0) + 1
        end
        isempty(counts) && error("CUPTI recorded no transfers")
        for ((direction, bytes), calls) in sort!(collect(counts); by = first)
            println((; n, policy, direction, bytes, calls))
        end
    end
    flush(stdout)
    return nothing
end

println((; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
if ARGS == ["--cost"]
    @testset "Charged transverse wave cost" begin
        for n in (256, 4096)
            profile_wave(n, 16)
        end
    end
elseif ARGS in (["--fixed-cost"], ["--interval-cost"])
    @testset "Charged transverse wave and service costs" begin
        policies = ARGS == ["--fixed-cost"] ? (:fixed,) : (:fixed, :variable, :alternating)
        for pair = 0:4
            for policy in (isodd(pair) ? reverse(policies) : policies), n in (256, 4096)
                mktempdir(dir -> interval_cost(n, policy, pair, dir))
            end
        end
    end
elseif isempty(ARGS)
    @testset "Charged transverse mode" for sign in (-1, 1)
        temporal = [solve(32, steps, sign).temporal for steps in (8, 16, 32)]
        check_orders(:time, temporal)
        # Hold the midpoint clock fixed and remove only spatial discretization
        # from the reference wave number and particle coupling.
        spatial = [solve(n, 16, sign).spatial for n in (16, 32, 64)]
        check_orders(:space, spatial)
        combined = [solve(n, n, sign).total for n in (16, 32, 64)]
        check_orders(:space_and_time, combined)
    end
else
    error("pass --cost, --fixed-cost, --interval-cost or no arguments")
end
