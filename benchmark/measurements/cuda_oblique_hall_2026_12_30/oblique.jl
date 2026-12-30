# Physical CUDA study. Run from a checkout root with a Julia 1.13+ CUDA project.
# See CONTRACT.md before collecting results. Modes are independent.
import HybridPlasmaPIC, CUDA
using HybridPlasmaPIC:
    ParticleSet,
    HybridModel,
    IsothermalElectrons,
    CIC,
    init!,
    step!,
    cuda_hybrid_stepper,
    cuda_hybrid_host_snapshot,
    cuda_hybrid_host_diagnostics,
    save_checkpoint,
    load_checkpoint!,
    archive_run,
    load_archive!
using Test, Random, SHA

VERSION >= v"1.13" || error("Julia 1.13+ required")
realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl") ||
    error("The active environment must use the local checkout")
haskey(ENV, "PMI_RANK") && error("Run outside MPI")
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA device and cuFFT required")
CUDA.allowscalar(false)

const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const LENGTH = 16.0
const A = 1 / 16
const Q = 2^18
const SNAP = cuda_hybrid_host_snapshot
const DIAG = cuda_hybrid_host_diagnostics
const H = 1 / 128
const F = 1 / 2
const MODES = ("mesh", "time", "noise", "cost", "all")
const MODE = isempty(ARGS) ? "all" : only(ARGS)
MODE in MODES || error("Expected mesh, time, noise, cost or all")
const manifest = joinpath(dirname(Base.active_project()), "Manifest.toml")
println((;
    julia = VERSION,
    cuda = Base.pkgversion(CUDA),
    cufft = Base.pkgversion(CUDA.cuFFT),
    device = CUDA.name(CUDA.device()),
    capability = CUDA.capability(CUDA.device()),
    threads = Threads.nthreads(),
    script = bytes2hex(sha256(read(@__FILE__))),
    manifest = isfile(manifest) ? bytes2hex(sha256(read(manifest))) : missing,
    mode = MODE,
))
flush(stdout)

device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
rms(a) = sqrt(sum(abs2, a) / length(a))
distance(a, b) = sqrt(sum(d -> sum(abs2, a[d] .- b[d]), eachindex(a)) / length(a[1]))
# Right-handed frame with g along all active Cartesian directions.
function geometry(D, sign)
    g = ntuple(d -> d <= D ? 1 / sqrt(D) : 0.0, 3)
    u = (1 / sqrt(2), -1 / sqrt(2), 0.0)
    v = D == 2 ? (0.0, 0.0, -1.0) : (1 / sqrt(6), 1 / sqrt(6), -2 / sqrt(6))
    k = 2pi * sqrt(D) / LENGTH
    w = (k^2 + sign * sqrt(k^4 + 4k^2)) / 2
    return (; g, u, v, k, w, speed = A * k / w)
end
component(t, d, z) = t.u[d] * real(z) + t.v[d] * imag(z)
nodephase(I, m, D) = cispi(2 * (sum(Tuple(I)) - D) / m)

function setup(D, T, m, sign, h; count = 1, seed = 0)
    n = ntuple(_ -> m, D)
    t = geometry(D, sign)
    p = ParticleSet{D,T}(prod(n) * count; q = 1, m = 1)
    B = ntuple(_ -> zeros(T, n), 3)
    dx = LENGTH / m
    rng = Xoshiro(seed)
    fill!(p.weight, T(dx^D / count))
    for (i, I) in enumerate(CartesianIndices(n))
        z = nodephase(I, m, D)
        for d = 1:3
            B[d][i] = t.g[d] + A * component(t, d, z)
        end
        for j = 1:count
            a = (i - 1) * count + j
            p.id[a] = a
            xsum = 0.0
            for d = 1:D
                r = seed == 0 ? 0.5 : (rand(rng, 0:(Q-1)) + 0.5) / Q
                p.x[d][a] = dx * (I[d] - 1 + r)
                xsum += Float64(p.x[d][a])
            end
            phase = cispi(2 * xsum / LENGTH)
            for d = 1:3
                p.v[d][a] = t.speed * component(t, d, phase)
            end
        end
    end
    ions = ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    model = HybridModel(IsothermalElectrons(zero(T)))
    st = cuda_hybrid_stepper(
        n,
        ntuple(_ -> T(LENGTH), D),
        model,
        ions;
        dt = T(h),
        NB = 2,
        shape = CIC(),
        B = map(device, B),
        particle_coordinates = T === Float32 ? :compensated : nothing,
    )
    return init!(st)
end

function advance(st, steps, h)
    for _ = 1:steps
        step!(st)
    end
    s = SNAP(st)
    @test (s.time, s.step, s.last_dt, s.velocity_offset) == (steps * h, steps, h, -h / 2)
    @test s.floor_count == 0 && minimum(s.fields.n) > 0
    @test s.schema == (s.time isa Float32 ? 20 : 1)
    return s
end

function mesh_trial(D, T, m, sign)
    st = setup(D, T, m, sign, H)
    a = SNAP(st)
    @test maximum(abs, a.fields.n .- 1) <= 128eps(T)
    s = advance(st, Int(F / H), H)
    t = geometry(D, sign)
    p = only(s.species)
    x0 = only(a.species).x
    v = map(v -> Float64.(v), p.v)
    b = ntuple(d -> Float64.(s.fields.B[d]) .- t.g[d], 3)
    target = [nodephase(I, m, D) for I in CartesianIndices(s.fields.n)]
    ref(w) = ntuple(d -> A .* component.(Ref(t), d, cis(w * F) .* target), 3)
    field = distance(b, ref(t.w)) / A
    ev = ex = 0.0
    for j in eachindex(p.weight)
        phase = cispi(2 * sum(d -> Float64(x0[d][j]), 1:D) / LENGTH)
        u = t.speed * phase * cis(t.w * (F - H / 2))
        shift = t.speed * phase * (cis(t.w * F) - 1) / (im * t.w)
        for d = 1:3
            ev += abs2(v[d][j] - component(t, d, u))
            if d <= D
                tail = T === Float32 ? only(s.offsets)[d][j] : 0.0
                dx = Float64(p.x[d][j]) - Float64(x0[d][j]) + tail
                ex += abs2(dx - component(t, d, shift))
            end
        end
    end
    velocity = sqrt(ev / length(p.weight)) / abs(t.speed)
    position = sqrt(ex / length(p.weight)) / (abs(t.speed) * F)
    # Both energies are constant separately for the exact circular wave.
    magnetic = sum(x -> sum(abs2, x), b) / length(b[1])
    kinetic = sum(x -> sum(abs2, x), v) * Float64(first(p.weight)) / LENGTH^D
    energy = abs((magnetic + kinetic) / (A^2 + t.speed^2) - 1)
    density = abs(sum(Float64, s.fields.n) / length(s.fields.n) - 1)
    div = DIAG(st).divergence_max
    println((; stage = :mesh, D, T, m, sign, t.w, field, velocity, position, energy, density, div))
    @test density <= 64eps(T)
    @test div <= 128eps(T)
    if m == 48
        @test max(field, velocity, position, energy) < 0.01
        for wrong in (t.w - t.k^2, -t.w, sign * t.k)
            separation = distance(b, ref(wrong)) / A
            println((; stage = :wrong, D, T, sign, wrong, separation))
            @test separation > 0.05
        end
    end
    return (; field, velocity)
end

function mesh(D, T, sign)
    cases = map(m -> mesh_trial(D, T, m, sign), (12, 24, 48))
    for key in (:field, :velocity)
        a, b, c = map(x -> getproperty(x, key), cases)
        orders = (log2(a / b), log2(b / c))
        println((; stage = :space_orders, D, T, sign, key, orders))
        @test all(p -> 1.8 < p < 2.2, orders)
    end
    flush(stdout)
end

function temporal(D, T, sign)
    states = map((1 / 4, 1 / 8, 1 / 16)) do h
        st = setup(D, T, 8, sign, h)
        s = advance(st, Int(1 / h), h)
        # The two carried velocities straddle the comparison time of 1.
        z = SNAP(step!(st))
        @test z.time + z.velocity_offset == 1 + h / 2
        u = map((a, b) -> (Float64.(a) .+ Float64.(b)) ./ 2, only(s.species).v, only(z.species).v)
        (; field = map(b -> Float64.(b), s.fields.B), velocity = u)
    end
    for key in (:field, :velocity)
        a, b, c = map(x -> getproperty(x, key), states)
        coarse = distance(a, b)
        fine = distance(b, c)
        order = log2(coarse / fine)
        println((; stage = :time_order, D, T, sign, key, coarse, fine, order))
        @test 1.8 < order < 2.2
    end
    flush(stdout)
end

function noisy(D, count, seed)
    h = 1 / 16
    st = setup(D, Float32, 8, 1, h; count, seed)
    n = Float64.(SNAP(st).fields.n)
    f = advance(st, 4, h).fields
    return (; n, B = map(x -> Float64.(x), f.B), u = map(x -> Float64.(x), f.ui))
end

function noise(D)
    counts = (4, 16, 64, 256)
    scale = geometry(D, 1)
    samples = map(counts) do count
        map(1:8) do pair
            seed = 284000 + 100 * D + 2 * pair
            a = noisy(D, count, seed)
            b = noisy(D, count, seed + 1)
            # Independent pair differences remove deterministic discretization bias.
            row = (;
                density = rms(a.n - b.n) / sqrt(2),
                field = distance(a.B, b.B) / (A * sqrt(2)),
                velocity = distance(a.u, b.u) / (scale.speed * sqrt(2)),
            )
            println((; stage = :noise, D, count, pair, seed, row...))
            row
        end
    end
    variance = 2^D * ((1 / 3 - 1 / (12Q^2))^D - (1 / 4)^D)
    for key in (:density, :field, :velocity), pairs in (1:6, 7:8)
        values = map(samples) do rows
            rms([getproperty(rows[i], key) for i in pairs])
        end
        order = log(first(values) / last(values)) / log(last(counts) / first(counts))
        println((; stage = :noise_orders, D, key, pairs, values, order))
        @test all(diff(collect(values)) .< 0)
        if first(pairs) == 1
            @test 0.35 < order < 0.65
        else
            @test 0.25 < order < 0.75
        end
        if key == :density
            ratio = values .* sqrt.(counts ./ variance)
            println((; stage = :density_variance, D, pairs, ratio))
            @test all(r -> 0.65 < r < 1.35, ratio)
        end
    end
    flush(stdout)
end

function timed(f, D, T, m, operation, trial)
    CUDA.synchronize()
    core = parentmodule(CUDA.used_memory)
    pool = core.pool_create(CUDA.device())
    for attr in (core.MEMPOOL_ATTR_USED_MEM_HIGH, core.MEMPOOL_ATTR_RESERVED_MEM_HIGH)
        core.attribute!(pool, attr, UInt64(0))
    end
    start = CUDA.used_memory()
    stats = CUDA.@timed begin
        value = f()
        CUDA.synchronize()
        value
    end
    high(a) = Int(core.attribute(UInt64, pool, a))
    println((;
        stage = :cost,
        D,
        T,
        m,
        operation,
        trial,
        ms = 1e3 * stats.time,
        cpu = stats.cpu_bytes,
        gpu = stats.gpu_bytes,
        start,
        used_high = high(core.MEMPOOL_ATTR_USED_MEM_HIGH),
        reserved_high = high(core.MEMPOOL_ATTR_RESERVED_MEM_HIGH),
        live = CUDA.used_memory(),
        peak_rss = Sys.maxrss(),
    ))
    return stats.time
end

function transfers(st, D, T, m)
    result = CUDA.@profile external = false step!(st)
    counts = Dict{Tuple{String,Int},Int}()
    for i in eachindex(result.device.name)
        name = strip(result.device.name[i])
        startswith(name, "[copy ") || continue
        occursin("device to device", name) && continue
        key = (String(name), Int(result.device.size[i]))
        counts[key] = get(counts, key, 0) + 1
    end
    @test !isempty(counts)
    @test all(k -> last(k) <= 24, keys(counts))
    total_bytes = sum(last(k) * n for (k, n) in counts)
    println((; stage = :driver, D, T, m, total_bytes, counts = sort!(collect(counts); by = first)))
end

function cost(D, T, m)
    ctx, stream = CUDA.context(), CUDA.stream()
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        archive = joinpath(dir, "archive")
        st = setup(D, T, m, 1, H)
        for iteration = 1:2
            step!(st)
        end
        owned() = X._cx_storage(st, st.species)
        inventory() = sort!([(UInt(pointer(a)), sizeof(a)) for a in owned()])
        before = inventory()
        s = SNAP(st)
        @test_throws ArgumentError step!(st; dt = -H)
        @test isequal(s, SNAP(st))
        @test_throws ArgumentError step!(st; dt = T(NaN))
        @test isequal(s, SNAP(st))
        trials = [timed(() -> step!(st), D, T, m, :step, i) for i = 1:7]
        @test before == inventory()
        println((;
            stage = :summary,
            D,
            T,
            m,
            owned_bytes = sum(last, before),
            median_ms = 1e3 * sort(trials)[4],
        ))
        transfers(st, D, T, m)
        @test before == inventory()
        s = SNAP(st)
        for (label, fn) in (
            (:setup, () -> setup(D, T, m, 1, H)),
            (:diagnostics, () -> DIAG(st)),
            (:save, () -> save_checkpoint(raw, st)),
            (:archive, () -> archive_run(archive, st; rng_seed = 0)),
            (:load, () -> load_checkpoint!(st, raw)),
            (:resume, () -> load_archive!(st, archive)),
        )
            fn()
            for i = 1:3
                timed(fn, D, T, m, label, i)
            end
            @test isequal(s, SNAP(st))
        end
        # Changed-count restore into independent objects, then shorten the interval.
        next = SNAP(step!(st; dt = T(H / 2)))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            other = setup(D, T, m, 1, H; count = 2)
            @test length(only(SNAP(other).species).weight) == 2m^D
            restore!(other, path)
            @test isequal(SNAP(other), s)
            found = SNAP(step!(other; dt = T(H / 2)))
            @test (found.time, found.step, found.last_dt, found.velocity_offset) ==
                  (next.time, next.step, next.last_dt, next.velocity_offset)
            @test found.configuration == next.configuration && found.schema == next.schema
            p, q = only(found.species), only(next.species)
            @test (p.id, p.tag, p.weight, p.q, p.m) == (q.id, q.tag, q.weight, q.q, q.m)
            @test isequal(p.x, q.x) && isequal(p.v, q.v)
            T === Float32 && @test isequal(found.offsets, next.offsets)
            arrays(f) = (f.B..., f.ui..., f.J..., f.E..., f.n, f.ninv, f.pe, f.gradp...)
            delta = maximum(
                map((a, b) -> maximum(abs, a - b), arrays(found.fields), arrays(next.fields)),
            )
            @test delta <= (T === Float32 ? 64eps(T) : 2e-10)
            println((; stage = :restart, D, T, m, reader = string(restore!), delta))
        end
        @test CUDA.context() == ctx && CUDA.stream() == stream
    end
    flush(stdout)
end

@testset "Oblique CUDA Hall wave" begin
    for D in (2, 3)
        for T in (Float32, Float64), sign in (-1, 1)
            if MODE in ("time", "all")
                @testset "time D=$D $T sign=$sign" begin
                    temporal(D, T, sign)
                end
            end
            if MODE in ("mesh", "all")
                @testset "mesh D=$D $T sign=$sign" begin
                    mesh(D, T, sign)
                end
            end
        end
        if MODE in ("noise", "all")
            @testset "noise D=$D Float32" begin
                noise(D)
            end
        end
        if MODE in ("cost", "all")
            for T in (Float32, Float64), m in (12, 24)
                @testset "cost D=$D $T m=$m" begin
                    cost(D, T, m)
                end
            end
        end
    end
end
