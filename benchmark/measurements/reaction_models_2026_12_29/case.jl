using HybridPlasmaPIC, FFTW, LinearAlgebra
@assert VERSION == v"1.13.5" && Threads.nthreads() in (1, 4)
@assert FFTW.get_num_threads() == BLAS.get_num_threads() == 1
include(joinpath(pwd(), "validation/49_reaction_statistics/run.jl"))
record = @timed case_49_reaction_statistics(only(ARGS))
@assert length(record.value) == 64 && all(x -> x.status == "pass", record.value)
println((;
    rows = length(record.value),
    successes = count(x -> x.status == "pass", record.value),
    seconds = record.time,
    gc = record.gctime,
    bytes = record.bytes,
    peak = Sys.maxrss(),
))
