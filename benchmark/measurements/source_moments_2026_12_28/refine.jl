using HybridPlasmaPIC, LinearAlgebra, Random, Test, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert Threads.nthreads() == 4 && FFTW.get_num_threads() == BLAS.get_num_threads() == 1
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
include("moment-oracle.jl")
include("plasma.jl")

function sample(h, pattern, offset, count, parallel)
    y = Array{Float64}(undef, 5, length(TIMES), count)
    if parallel
        Threads.@threads :static for k = 1:count
            y[:, :, k] .= history(1024, h, pattern, offset + k)
        end
    else
        for k = 1:count
            y[:, :, k] .= history(1024, h, pattern, offset + k)
        end
    end
    return y
end

function compare()
    firstbatch(parallel) = sample(1 / 8, MODES[2], 849000, 32, parallel)
    expected = firstbatch(false)
    @test isequal(expected, firstbatch(true))
    for i = 1:3, parallel in (isodd(i), iseven(i))
        GC.gc()
        t = @timed firstbatch(parallel)
        @test isequal(t.value, expected)
        println((; i, parallel, t.time, t.bytes, t.gctime))
        flush(stdout)
    end
end

function statistics(io, h, pattern, offset)
    n = 4096
    t = @timed sample(h, pattern, offset, n, true)
    y = t.value
    for k = 1:n, j in TIMES
        println(io, join((1024, h, pattern[1], offset + k, j, y[:, j, k]...), ","))
    end
    flush(io)
    avg = sum(y; dims = 3) / n
    sigma = sqrt.(sum(abs2, y .- avg; dims = 3) / ((n - 1) * n))
    z = maximum(max.(0.0, abs.(avg .- discrete(1024, h, pattern)) .- 5e-11) ./ sigma)
    target = continuous(1024)
    results = [logerror(y[k, :, :], target[k, :]) for k = 1:3]
    println((; h, pattern, offset, z, results, t.time, t.bytes, t.gctime, peak = Sys.maxrss()))
    flush(stdout)
    @test z <= 6
    return results
end
@testset "Independent histories of the same homogeneous plasma" begin
    compare()
    open(only(ARGS), "w") do io
        println(io, "N,h,opening_factor,seed,t,Ey,E2,Tyy_minus_T3,Dy,D2")
        for (j, pattern) in enumerate(MODES)
            coarse = statistics(io, 1 / 4, pattern, 850000 + 8192 * (j - 1))
            fine = statistics(io, 1 / 8, pattern, 854096 + 8192 * (j - 1))
            for k = 1:3
                target = k == 3 ? 1 : 2
                band = k == 3 ? 0.35 : 0.3
                p = log2(coarse[k].error / fine[k].error)
                se = sqrt(coarse[k].variance + fine[k].variance)
                passed = se <= 0.1 && abs(p - target) <= band
                println((; pattern, observable = NAMES[k], target, p, se, passed))
                @test passed
            end
            flush(stdout)
        end
    end
end
