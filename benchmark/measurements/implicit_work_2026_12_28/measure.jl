# Run from the root of each checkout using the same CUDA version.
using HybridPlasmaPIC, Test, Serialization, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical GPU and cuFFT required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))

function plasma(n, ppc, mode)
    p = ParticleSet{1,Float64}(n * ppc; q = -1, m = 1)
    p.x[1] .= repeat(collect(0:n-1); inner = ppc)
    p.weight .= inv(ppc)
    if mode == :wave
        p.x[1] .+= 0.25
        p.v[2] .= 0.01 .* sinpi.(2 .* p.x[1] ./ n)
    elseif mode == :oscillator
        p.v[2] .= 0.125
    end
    extra = mode == :wave ? (;) : (; response_frequency = 1.0, atol = 1e-14, rtol = 1e-13)
    return init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (Float64(n),),
            device(p);
            dt = 1 / 8,
            c = 2.0,
            background_charge = 1.0,
            extra...,
        ),
    )
end

# Exclude only runtime provenance when comparing CUDA.jl releases.
function state(st)
    a = cuda_implicit_yee_em_host_snapshot(st)
    return merge(a, (; runtime = nothing))
end

function measure(n, ppc, mode, directory, write)
    st = plasma(n, ppc, mode)
    tick() = step!(st)
    for _ = 1:10
        tick()
    end
    traces = [transfers(tick) for _ = 1:3]
    for t in traces
        @test t.uploaded == 0
        @test t.calls > 0 && t.downloaded > 0
    end
    println((; n, ppc, mode, traces))
    times = Float64[]
    sizes = Int[]
    live = Int[]
    for batch = 1:4
        for _ = 1:16
            obs = @timed tick()
            push!(times, obs.time * 1000)
            push!(sizes, obs.bytes)
        end
        GC.gc(true)
        CUDA.synchronize()
        push!(live, CUDA.used_memory())
        if mode == :oscillator
            phase = 2st.step * atan(1 / 16)
            a = state(st)
            @test maximum(abs, only(a.species).v[2] .- cos(phase) / 8) < 1e-10
            @test maximum(abs, a.fields.E[2] .- sin(phase) / 8) < 1e-10
        elseif mode == :rest
            @test all(iszero, st.last.work)
        end
    end
    @test st.step == 77
    stats = (;
        n,
        ppc,
        mode,
        ms = median(times),
        bytes = median(sizes),
        live,
        iterations = st.last.iterations,
    )
    println(stats)
    path = joinpath(directory, "$n-$ppc-$mode")
    initial = state(st)
    if write
        save_checkpoint(path, st)
        archive_run(path * ".arc", st; rng_seed = 0)
        serialize(path * ".state", initial)
        serialize(path * ".next", state(tick()))
    else
        @test isequal(initial, deserialize(path * ".state"))
        @test isequal(state(tick()), deserialize(path * ".next"))
    end
    for (reader, file) in ((load_checkpoint!, path), (load_archive!, path * ".arc"))
        dest = plasma(n, 1, mode)
        @test isequal(state(reader(dest, file)), initial)
        @test isequal(state(step!(dest)), deserialize(path * ".next"))
    end
    flush(stdout)
end

action, directory = ARGS
action in ("write", "read") || error("Expected write or read")
action == "write" && mkdir(directory)
println((; VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device()), action))
@testset "Timed and profiled signed work" begin
    for (n, ppc, mode) in
        ((8, 1, :rest), (256, 1, :wave), (4096, 1, :wave), (4096, 16, :oscillator))
        measure(n, ppc, mode, directory, action == "write")
    end
end
