# Count rejected corrections on the archived solver. The full set of
# checks for the revised method is in weights.jl.
using Test, HybridPlasmaPIC
include("compare.jl")
include("checks.jl")
const TAG = only(ARGS)
@assert NR in (1, 2)
function record()
    @show VERSION BLAS.get_num_threads() FFTW.get_num_threads() Threads.nthreads() pathof(H) NR RANK
    runprimary(TAG, 12:12)
    open(joinpath(@__DIR__, TAG * "-limits-$RANK.log"), "w") do io
        for p in (7, 8, 12), T in (Float32, Float64), limit in (1, 3, 4, 5, 6, 8, 12)
            compare(
                io,
                T,
                NR == 1,
                1,
                0,
                p,
                reference(; power = p);
                max_linear = limit,
                max_jv_shrink = 0,
            )
        end
    end
    flush(stdout)
end
record()
