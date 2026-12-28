# On a physical NVIDIA device, run as "write PATH" or "read PATH".
# Append "legacy" for D1 Float64 only. Use "legacy_fma" on the
# new reader for a d37f5607 D1 writer with fused longitudinal rotation.
using HybridPlasmaPIC, Statistics, Serialization, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA and cuFFT required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))

function problem(n::NTuple{D}, T, k, shape, mode; empty = false) where {D}
    charged = mode === :physical
    rows = map(1:(charged ? 2 : 1)) do s
        count = empty ? 0 : k * prod(n)
        p = ParticleSet{D,T}(count; q = charged ? T(2s - 3) / 8 : zero(T), m = T(s))
        for j in eachindex(p.id)
            cell = CartesianIndices(n)[cld(j, k)]
            for d = 1:D
                p.x[d][j] = T(cell[d] - 0.5) + T(mod(7j + s, 8) - 3) / 32
            end
            for d = 1:3
                p.v[d][j] = T(mod(5j + 3d + s, 13) - 6) / 16
            end
            p.id[j] = (s - 1) * count + j
            p.weight[j] = T(1 + mod(j + s, 3)) / (2k)
        end
        device(p)
    end
    common = (; u_floor = 1 / 32, seed = 427, weight_policy = :stochastic)
    coulomb =
        charged ? (; common..., coulomb_log = 2.0, epsilon0 = 1, weight_to_number = 1) :
        (; common..., gcoeff = 1 / 4)
    if last(ARGS) == "legacy_fma"
        coulomb = merge(coulomb, (; self_rotation = :longitudinal_fma))
    end
    return init!(
        cuda_electrostatic_stepper(
            n,
            map(T, n),
            rows;
            shape,
            dt = 1 / 128,
            coulomb,
            charge_sum = mode === :legacy ? nothing : :signed_bins,
        ),
    )
end

function snapshot(st)
    s = cuda_electrostatic_host_snapshot(st)
    return merge(s, (; runtime = nothing))
end

function reference(file)
    s = deserialize(file)
    last(ARGS) == "legacy_fma" || return s
    # Only the new reader records this explicit arithmetic choice.
    @test !haskey(s.configuration.coulomb, :self_rotation)
    coulomb = merge(s.configuration.coulomb, (; self_rotation = :longitudinal_fma))
    return merge(s, (; configuration = merge(s.configuration, (; coulomb))))
end

function stage(label, f)
    trial = @timed f()
    CUDA.synchronize()
    println((;
        label,
        ms = 1e3trial.time,
        bytes = trial.bytes,
        gc_ms = 1e3trial.gctime,
        live = CUDA.used_memory(),
        peak = Sys.maxrss(),
    ))
    return trial.value
end

function measure(n, T, k, shape, mode, writer, folder)
    build(; empty = false) = problem(n, T, k, shape, mode; empty)
    label = string(mode, "-", T, "-", join(n, "x"), "-", k)
    path = joinpath(folder, label)
    println((; label, n, T, k, shape, mode))
    build()
    st = stage(:init, build)
    tick() = step!(st)
    for _ = 1:5
        tick()
    end
    traces = [transfers(tick) for _ = 1:3]
    println((; traces))
    for trace in traces
        @test trace.calls > 0 && trace.downloaded > 0
        @test trace.downloaded < 4096
        @test trace.uploaded < 4096
    end
    GC.gc(true)
    ms = Float64[]
    host = Int[]
    for i = 1:16
        obs = @timed tick()
        push!(ms, 1000obs.time)
        push!(host, obs.bytes)
    end
    @test st.step == 24
    println((;
        ms,
        host,
        median_ms = median(ms),
        median_host = median(host),
        live = CUDA.used_memory(),
        peak = Sys.maxrss(),
    ))
    first = snapshot(st)
    @test first.coulomb_source.phase.total_pair_events > 0
    report() = cuda_electrostatic_host_diagnostics(st)
    report()
    r = stage(:diagnose, report)
    @test r.coulomb_source.pair_events == first.coulomb_source.phase.pair_events
    if writer
        save_checkpoint(path, st)
        stage(:save, () -> save_checkpoint(path, st))
        archive_run(path * ".arc", st; rng_seed = 427)
        stage(:archive, () -> archive_run(path * ".arc", st; rng_seed = 427))
        serialize(path * ".state", first)
        serialize(path * ".next", snapshot(tick()))
    else
        @test isequal(first, reference(path * ".state"))
        @test isequal(snapshot(tick()), reference(path * ".next"))
    end
    for (load!, file, name) in
        ((load_checkpoint!, path, :restore), (load_archive!, path * ".arc", :readarchive))
        load!(build(; empty = true), file)
        reader = build(; empty = true)
        stage(name, () -> load!(reader, file))
        @test isequal(snapshot(reader), first)
        @test isequal(snapshot(step!(reader)), reference(path * ".next"))
    end
    flush(stdout)
end

println((;
    VERSION,
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    threads = Threads.nthreads(),
))
@assert first(ARGS) in ("write", "read")
writer = first(ARGS) == "write"
@assert length(ARGS) == 2 ||
        (length(ARGS) == 3 && (ARGS[3] == "legacy" || (!writer && ARGS[3] == "legacy_fma")))
folder = ARGS[2]
writer && mkpath(folder)
@testset "Device trajectory and stopping boundaries" begin
    for n in (64, 4096)
        measure((n,), Float64, 16, CIC(), :legacy, writer, folder)
    end
    if length(ARGS) == 2
        measure((16, 8), Float32, 4, CIC(), :physical, writer, folder)
        measure((64, 64), Float32, 16, CIC(), :physical, writer, folder)
        measure((8, 4, 4), Float64, 4, PCS(), :self, writer, folder)
        measure((32, 16, 8), Float64, 16, PCS(), :self, writer, folder)
    end
end
