# Short controls, separate from the Case 42/46 profile comparison.
# Run from root with julia --project=validation --threads=1,0 probe.jl OUTPUT SEED
using LinearAlgebra, Test, SHA
length(ARGS) >= 2 || error("Usage: probe.jl OUTPUT SEED [SEED ...]")
include("setup.jl")

function probe(seed, settings, params)
    (cell, protons, helium), (reflect, eta) = settings, params
    st, ions = initial(settings..., seed, params...)
    initial_bytes = Base.summarysize((st, ions))
    id = "s$(seed)_h$(cell)_p$(protons)_r$(Int(reflect))_e$(eta)"
    path = joinpath(ROOT, id * ".bin")
    calls = 0
    births = 0
    exits = 0
    elapsed = 0.0
    bytes = 0
    initial_hash = bytes2hex(
        sha256(
            reinterpret(
                UInt8,
                vcat((v for ion in ions for v in (ion.x..., ion.v..., ion.weight))...),
            ),
        ),
    )
    println("start ", (; id, initial_hash, initial_bytes, st.sat_speeds))
    flush(stdout)
    ispath(path) && error("choose a fresh output directory, $path already exists")
    open(path, "w") do io
        emit(io, st, ions, 0)
        step!(st, ions, DT)
        calls += st.last_report.rhs_evaluations
        births += st.last_report.births
        exits += st.last_report.exits
        for i = 2:STOP
            stats = @timed step!(st, ions, DT)
            elapsed += stats.time
            bytes += stats.bytes
            calls += st.last_report.rhs_evaluations
            births += st.last_report.births
            exits += st.last_report.exits
            if i % SKIP == 0
                emit(io, st, ions, i)
                flush(io)
            end
            i % 100 == 0 && (println(id, " ", i, " ", round(elapsed; digits = 3)); flush(stdout))
        end
    end
    population = sum(p -> length(p.weight), ions)
    @test population == Int(LENGTH * WIDTH / cell^2) * (protons + helium) + births - exits
    final_bytes = Base.summarysize((st, ions))
    digest = bytes2hex(open(sha256, path))
    println(
        "done ",
        (;
            id,
            initial_hash,
            initial_bytes,
            final_bytes,
            calls,
            births,
            exits,
            population,
            elapsed,
            bytes,
            digest,
        ),
    )
    flush(stdout)
    return initial_hash
end
mkpath(ROOT)
@testset "Oblique startup and upstream observations" begin
    @test VERSION >= v"1.13"
    @test Base.ENDIAN_BOM == 0x04030201
    @test Threads.nthreads() == BLAS.get_num_threads() == 1
    for seed in parse.(Int, ARGS[2:end]), s in CASES
        ids = String[]
        for p in PARAMS
            push!(ids, probe(seed, s, p))
            GC.gc(true)
        end
        @test allequal(ids)
    end
end
