# Run from the root with a CUDA-enabled project, then read the writer's
# directory from another Julia process. Set OPENBLAS_NUM_THREADS=1.
using HybridPlasmaPIC, Statistics, Serialization, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA device and cuFFT required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))
const H = HybridPlasmaPIC
const Q = H._exact_rational

function paircase(n::NTuple{D}, T, shape, kind, k) where {D}
    species = map(1:2) do i
        device(ParticleSet{D,T}(0; q = T(2i - 3) / 16, m = T(2i - 1)))
    end
    common = (; weight = inv(k), seed = 729, capacity = 32k, tag = 0x170)
    src =
        kind === :photo ?
        (;
            photoionization = (;
                common...,
                hazard = 2.0,
                photon_energy = 1.25,
                binding_energy = 1.0,
            )
        ) : (; pair_supply = (; common..., rate = 64k, velocity = (0.1, -0.2, 0.5)))
    return init!(cuda_electrostatic_stepper(n, map(T, n), species; shape, dt = 1 / 64, src...))
end

strip_runtime(st) = merge(cuda_electrostatic_host_snapshot(st), (; runtime = nothing))

function timed(f, stage)
    trial = @timed f()
    CUDA.synchronize()
    println((;
        stage,
        ms = trial.time * 1e3,
        bytes = trial.bytes,
        gc_ms = trial.gctime * 1e3,
        live = CUDA.used_memory(),
        peak = Sys.maxrss(),
    ))
    return trial.value
end

function sample(n, T, shape, kind, k, writer, root)
    build() = paircase(n, T, shape, kind, k)
    label = string(kind, "-", length(n), "-", T, "-", k)
    path = joinpath(root, label)
    println((; label, n, T, shape, kind, k))
    build()
    st = timed(build, :setup)
    tick() = step!(st)
    for _ = 1:4
        tick()
    end
    tr = [transfers(tick) for i = 1:3]
    println((; tr))
    for t in tr
        @test t.calls > 0 && 0 < t.downloaded < 4096
        @test t.uploaded < 4096
    end
    GC.gc(true)
    ms = Float64[]
    host = Int[]
    rows = Int[]
    for i = 1:16
        obs = @timed tick()
        push!(rows, length(st.species[1].id))
        push!(ms, 1e3 * obs.time)
        push!(host, obs.bytes)
    end
    @test all(>(0), diff(rows))
    @test st.step == 23
    println((;
        rows,
        ms,
        host,
        median_ms = median(ms),
        median_host = median(host),
        live = CUDA.used_memory(),
        peak = Sys.maxrss(),
    ))
    snap = strip_runtime(st)
    report() = cuda_electrostatic_host_diagnostics(st)
    report()
    d = timed(report, :diagnostic)
    @test d.step == 23
    if kind === :pair
        @test rows[end] == 23k
        @test all(iszero, snap.fields.rho)
        @test d.pair_source.total_transfer.kinetic_energy == d.kinetic_energy
    else
        @test d.photoionization.born == rows[end]
        @test 0 < rows[end] < 32k
        t = d.photoionization.total_transfer
        @test t.photon_energy_absorbed ==
              t.binding_energy + t.kinetic_energy + t.recoil_energy_rounding
        @test t.recoil_energy_rounding >= 0
    end
    @test length(snap.species[1].id) == length(snap.species[2].id)
    if writer
        save_checkpoint(path, st)
        timed(() -> save_checkpoint(path, st), :raw)
        archive_run(path * ".arc", st; rng_seed = 729)
        timed(() -> archive_run(path * ".arc", st; rng_seed = 729), :archive)
        println((; raw = filesize(path), archive = filesize(path * ".arc")))
        serialize(path * ".state", snap)
        serialize(path * ".next", strip_runtime(tick()))
    else
        @test isequal(snap, deserialize(path * ".state"))
        @test isequal(strip_runtime(tick()), deserialize(path * ".next"))
    end
    for (read!, file, tag) in
        ((load_checkpoint!, path, :restore), (load_archive!, path * ".arc", :readarchive))
        read!(build(), file)
        fresh = build()
        timed(() -> read!(fresh, file), tag)
        @test isequal(strip_runtime(fresh), snap)
        @test isequal(strip_runtime(step!(fresh)), deserialize(path * ".next"))
    end
    flush(stdout)
end
@assert length(ARGS) == 2 && ARGS[1] in ("write", "read")
writer = first(ARGS) == "write"
root = last(ARGS)
writer && mkpath(root)
println((;
    VERSION,
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    threads = Threads.nthreads(),
))
@testset "Cartesian growth data movement and continuation" begin
    for kind in (:pair, :photo), k in (64, 2048)
        sample((16, 8), Float32, CIC(), kind, k, writer, root)
        sample((16, 8, 4), Float64, TSC(), kind, k, writer, root)
    end
end
