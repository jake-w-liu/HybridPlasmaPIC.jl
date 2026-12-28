include("compare.jl")
include("checks.jl")
@show VERSION BLAS.get_num_threads() FFTW.get_num_threads() Threads.nthreads() pathof(H) NR RANK
function extra(tag)
    open(joinpath(@__DIR__, tag * "-$RANK.log"), "w") do file
        for p in (6, 7, 8),
            T in (Float32, Float64),
            sh = 0:2,
            layout in ((1, 2), (2, 1)),
            forcing in (false, true)

            n = (5, 5, 3)
            compare(
                file,
                T,
                false,
                3,
                sh,
                p,
                reference(; power = p);
                n,
                layout,
                component_forcing = forcing,
                max_jv_shrink = 0,
            )
        end
    end
end
function limits(tag)
    open(joinpath(@__DIR__, tag * "-$RANK.log"), "w") do file
        for T in (Float32, Float64), p in (7, 8), limit in (1, 3, 4, 5, 6, 8, 12)
            compare(
                file,
                T,
                false,
                1,
                0,
                p,
                reference(; power = p);
                max_linear = limit,
                max_jv_shrink = 0,
            )
        end
    end
end

tag = only(ARGS)
runprimary(tag, 5:9)
if NR == 1
    runextra(tag * "-rect", 5:8)
    runprimary(tag * "-high", 12:12)
else
    @assert NR == 2
    extra(tag * "-rect")
end
limits(tag * "-limits")
for (name, n) in ((tag, 90), (tag * "-rect", NR == 1 ? 144 : 72))
    lines = readlines(joinpath(@__DIR__, name * "-$RANK.log"))
    @show name length(lines) count(x -> occursin(" PASS ", x), lines)
    @test length(lines) == n && all(x -> occursin(" PASS ", x), lines)
end
