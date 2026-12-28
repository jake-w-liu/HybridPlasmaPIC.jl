using Test, HybridPlasmaPIC
include("compare.jl")
include("checks.jl")
include(joinpath(pwd(), "test/support/TestSupport.jl"))
const TAG = only(ARGS)
@assert NR in (1, 2)
function runcases()
    @show VERSION BLAS.get_num_threads() FFTW.get_num_threads() Threads.nthreads() pathof(H) NR RANK
    runprimary(TAG, 5:16)
    if NR == 1
        runextra(TAG * "-rect", 5:16)
    else
        open(joinpath(@__DIR__, TAG * "-rect-$RANK.log"), "w") do io
            for p in (5, 6, 7, 8, 12, 14, 16),
                T in (Float32, Float64),
                sh = 0:2,
                layout in ((1, 2), (2, 1)),
                force in (false, true)

                compare(
                    io,
                    T,
                    false,
                    3,
                    sh,
                    p,
                    reference(; power = p);
                    n = (5, 5, 3),
                    layout,
                    component_forcing = force,
                    max_jv_shrink = 0,
                )
            end
        end
    end
    for suff in ("", "-rect")
        rows = readlines(joinpath(@__DIR__, TAG * suff * "-$RANK.log"))
        println((; RANK, suff, n = length(rows), passes = count(x -> occursin(" PASS ", x), rows)))
        @test all(x -> occursin(" PASS ", x), rows)
    end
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
runcases()
@testset "Audit" begin
    include("measure-stiff.jl")
    include("failure.jl")
    include("restore.jl")
end
