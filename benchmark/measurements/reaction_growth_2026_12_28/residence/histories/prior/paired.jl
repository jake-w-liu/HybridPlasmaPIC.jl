# One independent Julia process per revision, each with a private project.
using LinearAlgebra, Test
const SIDE, INPUT, COMMON = ARGS
@assert SIDE in ("before", "after")
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
const PEER = SIDE == "before" ? "after" : "before"
const PATH = joinpath(COMMON, SIDE)
mkpath(PATH)
let file = joinpath(pwd(), "benchmark", "ionizing_electrostatic.jl")
    source = first(split(read(file, String), "const NAMES = keys(sources())"))
    source = replace(
        source,
        "include(\"source_restart.jl\")" => "include(joinpath(pwd(),\"benchmark/source_restart.jl\"))",
    )
    Base.include_string(@__MODULE__, source, file)
end
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@show VERSION pathof(HybridPlasmaPIC) SIDE FFTW.get_num_threads()
function signal(key)
    touch(joinpath(PATH, key))
end
function wait_peer(key)
    file = joinpath(COMMON, PEER, key)
    timedwait(() -> isfile(file), 600; pollint = 0.01) == :ok || error("No peer result $file")
end
function sample(name, source, output)
    start = @timed build(name)
    run = start.value
    restore = @timed load_checkpoint!(run..., source)
    diagnostics = @timed diagnose(run...)
    write = @timed save_checkpoint(output, run...)
    step = @timed advance!(run...)
    return run, diagnostics.value, map(cost, (start, restore, diagnostics, write, step))
end
function measure_pair(name)
    base = joinpath(INPUT, string(name))
    dest = joinpath(PATH, string(name))
    original = deserialize(base)
    after = deserialize(base * ".next")
    diagnostics = deserialize(base * ".diagnostics")
    function trial()
        run, diag, costs = sample(name, base, dest)
        @test same(original, deserialize(dest))
        @test same(diagnostics, diag)
        @test same(after, HybridPlasmaPIC._checkpoint_state(run...))
        costs
    end
    trial()
    trial()
    GC.gc()
    signal("$name-warm")
    wait_peer("$name-warm")
    for j = 1:13
        first = isodd(j) == (SIDE == "before")
        key = "$name-$j"
        first || wait_peer(key)
        costs = trial()
        println((; name, j, costs, peak = Sys.maxrss()))
        flush(stdout)
        signal(key)
        first && wait_peer(key)
    end
end
@testset "Alternating lifecycle costs" begin
    foreach(measure_pair, (:none, :finite_mass, :elastic_gas, :atoms_in_cells, :table))
end
