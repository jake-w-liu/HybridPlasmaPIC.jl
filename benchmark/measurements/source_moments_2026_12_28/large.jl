include("ensemble.jl")

function statistics(io, h, pattern, offset)
    n = 65536
    y = Array{Float64}(undef, 5, length(TIMES), n)
    t = @timed for j = 0:256:n-1
        y[:, :, j+1:j+256] .= sample(h, pattern, offset + j, 256, true)
        if (j + 256) % 8192 == 0
            println((; h, pattern, last_seed = offset + j + 256, peak = Sys.maxrss()))
            flush(stdout)
        end
    end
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
    open(only(ARGS), "w") do io
        println(io, "N,h,opening_factor,seed,t,Ey,E2,Tyy_minus_T3,Dy,D2")
        for (j, pattern) in enumerate(MODES)
            coarse = statistics(io, 1 / 4, pattern, 1000000 + 131072 * (j - 1))
            fine = statistics(io, 1 / 8, pattern, 1065536 + 131072 * (j - 1))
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
