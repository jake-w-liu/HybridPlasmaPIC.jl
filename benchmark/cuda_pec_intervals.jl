# Run directly in a CUDA project outside MPI.
include("cuda_pec_midpoint.jl")

module Trace
import CUDA
using HybridPlasmaPIC
include("support/cuda_calls.jl")
end

# Keep the duration fixed, with the same two-step pattern at every level.
function intervals(t, n)
    iseven(n) || error("Expected pairs of intervals")
    h = t / n
    return [isodd(i) ? h / 2 : 3h / 2 for i = 1:n]
end

function interval_science()
    for rel in (false, true)
        truth = reference(2048; rel)
        @test maximum(abs, truth - reference(1024; rel)) < 2e-14
        for subcycles in (1, 2)
            for implicit in (nothing, SOLVE)
                errors = map((4, 8, 16, 32)) do steps
                    st = capacitor(8, 1, 0.25 / steps, rel; implicit, subcycles, variable_dt = true)
                    for dt in intervals(0.25, steps)
                        step!(st; dt)
                    end
                    @test cuda_yee_em_host_snapshot(st).time == 0.25
                    check(st, truth; n = 8, markers = 1, rel)
                end
                rates = log2.(errors[1:end-1] ./ errors[2:end])
                midpoint = implicit !== nothing
                println((; case = :counterflow, rel, midpoint, subcycles, errors, rates))
                @test all(1.94 .< rates .< 2.06)
                @test last(errors) < (midpoint ? 4e-5 : 2e-5)
            end
            for n in (8, 16)
                first_step_count = n ÷ 2
                errors = map((1, 2, 4, 8)) do m
                    steps = m * first_step_count
                    schedule = intervals(TIME, steps)
                    a = wave(n, steps, 1, 0; rel, schedule, subcycles)
                    @test a.error < 1e-7
                    abs(a.amplitude - cos(frequency(n, 0) * TIME))
                end
                rates = log2.(errors[1:end-1] ./ errors[2:end])
                println((; case = :plasma, n, rel, subcycles, errors, rates))
                @test all(1.94 .< rates .< 2.06)
            end
        end
    end
end

function interval_restart(mode, root)
    for rel in (false, true), subcycles in (1, 2), implicit in (nothing, SOLVE)
        schema = 9 + rel + 2 * (subcycles - 1) + 4 * (implicit !== nothing)
        make(markers = 1) =
            capacitor(8, markers, 1 / 32, rel; subcycles, implicit, variable_dt = true)
        st = make()
        for (i, h) in enumerate((1 / 64, 3 / 64, 1 / 32, 5 / 64))
            path = joinpath(root, "$schema-$i")
            if mode == "write"
                serialize(path * ".host", cuda_yee_em_host_snapshot(st))
                save_checkpoint(path, st)
                archive_run(path * ".archive", st; rng_seed = 99)
                step!(st, h)
                serialize(path * ".next", cuda_yee_em_host_snapshot(st))
            else
                saved = deserialize(path * ".host")
                target = deserialize(path * ".next")
                @test saved.step == i - 1
                @test saved.schema == schema
                for (reader, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
                    for markers in (1, 3)
                        dest = make(markers)
                        markers == 1 || @test_throws ArgumentError reader(dest, file)
                        @test reader(dest, file; resize = markers != 1) === dest
                        a = cuda_yee_em_host_snapshot(dest)
                        @test isequal((; a..., runtime = saved.runtime), saved)
                        b = cuda_yee_em_host_snapshot(step!(dest, h))
                        @test isequal((; b..., runtime = target.runtime), target)
                    end
                end
            end
        end
        println((; mode, schema, snapshots = 4))
        flush(stdout)
    end
end

function interval_cost(st, h)
    # Explicitly pass h for both policies. The variable case has a different
    # default, so each trial exercises all replacement coefficients.
    f() = step!(st, h)
    foreach(_ -> f(), 1:3)
    GC.gc(true)
    CUDA.synchronize()
    samples = map(1:27) do _
        r = CUDA.@timed f()
        (; r.time, r.cpu_bytes, r.gpu_bytes)
    end
    return (;
        seconds = median(x.time for x in samples),
        cpu = median(x.cpu_bytes for x in samples),
        gpu = median(x.gpu_bytes for x in samples),
        transfers = Trace.transfers(f),
    )
end

function interval_costs()
    h = 1 / 128
    for trial = 1:3, n in (8, 256), implicit in (nothing, SOLVE)
        rel = true
        midpoint = implicit !== nothing
        pair = map(isodd(trial) ? (false, true) : (true, false)) do variable_dt
            st = capacitor(n, 8, variable_dt ? 2h : h, rel; implicit, variable_dt)
            result = interval_cost(st, h)
            println((; n, trial, midpoint, variable_dt, result...))
            @test result.transfers.calls > 0
            @test iszero(result.transfers.uploaded)
            @test check(st, reference(2048; rel, duration = 31h); n, markers = 8, rel) < 2e-5
            flush(stdout)
            (; result.transfers, a = cuda_yee_em_host_snapshot(st))
        end
        x, y = pair
        @test x.transfers == y.transfers
        @test isequal(x.a.ledger, y.a.ledger)
        @test isequal(x.a.fields, y.a.fields)
        @test isequal(x.a.species, y.a.species)
    end
end

if isempty(ARGS)
    @testset "Prescribed alternating intervals" interval_science()
elseif length(ARGS) == 2 && first(ARGS) in ("write", "read")
    first(ARGS) == "write" && mkdir(last(ARGS))
    @testset "Variable interval restart" interval_restart(ARGS...)
elseif ARGS == ["--cost"]
    @testset "Matched fixed and variable intervals" interval_costs()
else
    error("pass --cost, write DIR, read DIR or no arguments")
end
