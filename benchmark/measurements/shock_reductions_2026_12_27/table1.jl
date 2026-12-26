# julia --project=. --threads=1 --startup-file=no table1.jl NEW_TSV
module Table1
using HybridPlasmaPIC, LinearAlgebra
include(joinpath(pkgdir(HybridPlasmaPIC), "validation", "25_leroy1982_perp_shock", "published.jl"))

# Add the two separate interventions at the actual Table 1 resistivity.
# Every other option, including the seeds and the averaging window, stays
# with the original production case. Record endpoint values, too.
function run(path)
    @assert Threads.nthreads() == BLAS.get_num_threads() == 1
    @assert _LEROY_SAMPLES == 20:96
    ispath(path) && error("results already exist")
    open(path, "w") do io
        println(
            io,
            "fixed_states\tseed\ttime\tovershoot\tpotential\treflected_fraction\tinlet_B\toutlet_B\tinlet_pe\toutlet_pe",
        )
        for fixed_states in (:none, :magnetic, :pressure, :both), seed = 1:8
            ends = NTuple{4,Float64}[]
            function observe(sample, sh, B2)
                @assert sample == _LEROY_SAMPLES[length(ends)+1]
                if fixed_states in (:magnetic, :both)
                    @assert sh.Bz[end] == 1.0 && sh.Bz[1] == B2
                end
                if fixed_states in (:pressure, :both)
                    @assert sh.pe[end] == 0.5 && sh.pe[1] > 0
                end
                push!(ends, (sh.Bz[end], sh.Bz[1], sh.pe[end], sh.pe[1]))
            end
            result =
                @timed _leroy_history(; MA = 6.0, eta_table = 1.2e-4, seed, fixed_states, observe)
            @assert length(result.value) == length(ends) == 77
            for (t, row, endpoints) in zip(_LEROY_SAMPLES, result.value, ends)
                @assert all(isfinite, row) && all(isfinite, endpoints)
                println(io, join((fixed_states, seed, t / 10, row..., endpoints...), '\t'))
            end
            println((; fixed_states, seed, result.time, result.bytes, peak = Sys.maxrss()))
            flush(io)
            flush(stdout)
        end
    end
end

run(only(ARGS))
end
