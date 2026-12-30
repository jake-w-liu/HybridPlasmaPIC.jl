# Use the same driver on both revisions in fresh processes.
using HybridPlasmaPIC, LinearAlgebra, Serialization, Test
include("transverse.jl")
const P = TransversePair
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath("src/HybridPlasmaPIC.jl") == realpath(pathof(HybridPlasmaPIC))

function record(f, trial, stage)
    cost = @timed f()
    println((; trial, stage, cost.time, cost.bytes, cost.compile_time, peak = Sys.maxrss()))
    return cost.value
end

function simulate(trial, dir, writing)
    st, rows = record(() -> P.build(8, :east), trial, :build)
    h = 1 / 64
    step!(st, rows, h)
    record(() -> regrid!(st, rows, P.mesh(8, :south)), trial, :regrid)
    record(() -> step!(st, rows, h), trial, :step)
    d = record(() -> P.observe(st, rows), trial, :diagnostics)
    path = joinpath(dir, "record")
    if writing && trial == 0
        save_checkpoint(path, st, rows)
        serialize(path * ".diag", d)
    end
    @test P.same(deserialize(path), HybridPlasmaPIC._checkpoint_state(st, rows))
    @test P.same(deserialize(path * ".diag"), d)
    @test all(iszero, d.harmonic_mean_field)
    @test Sys.maxrss() <= 4 * 2^30
    flush(stdout)
end

@testset "Matched regrid, advance and diagnostic cost" begin
    mode, dir = ARGS
    @assert mode in ("write", "check")
    mode == "write" && mkdir(dir)
    for trial = 0:9
        GC.gc()
        simulate(trial, dir, mode == "write")
    end
end
