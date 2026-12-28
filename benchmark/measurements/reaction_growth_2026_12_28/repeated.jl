using HybridPlasmaPIC, Statistics
@assert VERSION == v"1.13.5" && startswith(pathof(HybridPlasmaPIC), pwd())
@show pathof(HybridPlasmaPIC)
empty!(ARGS)
append!(ARGS, ["replay", "../before", "equal_pairs", "gas"])
include(joinpath(pwd(), "benchmark/ionizing_electrostatic.jl"))
# Investigate two isolated single-sample slowdowns with 11 fresh-target
# deliveries of the identical base file. Record GC alongside every sample.
function repeated(name)
    path = "../before/" * string(name)
    state = deserialize(path)
    report = deserialize(path * ".diagnostics")
    times = Float64[]
    diagnostic_times = Float64[]
    for j = 0:11
        run = build(name)
        GC.gc(false)
        r = @timed load_checkpoint!(run..., path)
        d = @timed diagnose(run...)
        @assert same(report, d.value) && same(state, HybridPlasmaPIC._checkpoint_state(run...))
        println((;
            name,
            j,
            load_ms = 1000 * r.time,
            load_alloc = r.bytes,
            load_gc_ms = 1000 * r.gctime,
            diag_ms = 1000 * d.time,
            diag_alloc = d.bytes,
            diag_gc_ms = 1000 * d.gctime,
        ))
        if j > 0
            push!(times, 1000 * r.time)
            push!(diagnostic_times, 1000 * d.time)
        end
    end
    println((;
        name,
        median_load_ms = median(times),
        median_diagnostics_ms = median(diagnostic_times),
    ))
end
foreach(repeated, (:equal_pairs, :gas))
