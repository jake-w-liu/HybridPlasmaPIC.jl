# Run outside MPI with a Julia project containing CUDA.jl.
include("cuda_pec_relativistic.jl")

function compare_cycles(n, rel, stages, pair, dir)
    h = 1 / 512
    setup(s) = capacitor(n, 8, s * h, rel; subcycles = s)
    function measure(f, op, i)
        t = CUDA.@timed f()
        println((;
            n,
            rel,
            stages,
            pair,
            op,
            i,
            t.time,
            t.cpu_bytes,
            t.gpu_bytes,
            peak = Sys.maxrss(),
        ))
        return t.value
    end
    st = setup(stages)
    for i = 1:3
        st = measure(() -> setup(stages), :setup, i)
    end
    function advance!()
        for _ = 1:div(4, stages)
            step!(st)
        end
        return st
    end
    foreach(_ -> advance!(), 1:3)
    GC.gc(true)
    CUDA.synchronize()
    for i = 1:27
        measure(advance!, :advance, i)
    end
    @test check(st, reference(2048; rel, duration = 120h); n, markers = 8, rel) < 2e-5
    a = cuda_yee_em_host_snapshot(st)
    target = setup(stages)
    path = joinpath(dir, "raw")
    arch = joinpath(dir, "archive")
    for (op, f) in (
        (:diagnose, () -> cuda_yee_em_host_diagnostics(st)),
        (:save, () -> save_checkpoint(path, st)),
        (:load, () -> load_checkpoint!(target, path)),
        (:archive, () -> archive_run(arch, st; rng_seed = 99)),
        (:resume, () -> load_archive!(target, arch)),
    )
        for i = 0:3
            measure(f, op, i)
        end
        op in (:load, :resume) && @test isequal(a, cuda_yee_em_host_snapshot(target))
    end
    if pair == 1
        trace = (CUDA.@profile external = false advance!()).device
        counts = Dict{Tuple{String,Int},Int}()
        for i in eachindex(trace.name)
            name = strip(trace.name[i])
            startswith(name, "[copy ") || continue
            key = (name, Int(trace.size[i]))
            counts[key] = get(counts, key, 0) + 1
        end
        isempty(counts) && error("CUPTI recorded no copies")
        for ((direction, bytes), calls) in sort!(collect(counts); by = first)
            println((; n, rel, stages, direction, bytes, calls))
        end
    end
    flush(stdout)
    return (a.fields, a.species, a.ledger.kinetic, a.ledger.field_energy, a.time)
end

function cycle_accuracy()
    for rel in (false, true)
        truth = reference(2048; rel)
        errors = map((2, 4, 8, 16)) do subcycles
            st = capacitor(8, 1, 0.25, rel; subcycles)
            step!(st)
            check(st, truth; n = 8, markers = 1, rel)
        end
        orders = log2.(errors[1:end-1] ./ errors[2:end])
        println((; rel, orders))
        @test all(1.94 .< orders .< 2.06)
        @test last(errors) < (rel ? 2e-5 : 4e-5)
    end
end

if isempty(ARGS)
    @testset "PEC fine interval refinement" cycle_accuracy()
elseif length(ARGS) == 2 && first(ARGS) in ("write", "read")
    first(ARGS) == "write" && mkdir(last(ARGS))
    @testset "Subcycled PEC fresh process" histories(ARGS...; subcycles = 4)
elseif ARGS == ["--cost"]
    @testset "Matched fine updates" begin
        for pair = 0:2, n in (8, 256), rel in (false, true)
            endpoints = map(isodd(pair) ? (4, 1) : (1, 4)) do stages
                mktempdir(dir -> compare_cycles(n, rel, stages, pair, dir))
            end
            @test isequal(endpoints...)
        end
    end
else
    error("pass --cost, write DIR, read DIR or no arguments")
end
