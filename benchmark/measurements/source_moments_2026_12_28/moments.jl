include("begin.jl")
include("moment-oracle.jl")
include("plasma.jl")
const nseeds = 256

function batch(io, N, h, pattern, offset)
    dest = zeros(5, length(TIMES), nseeds)
    for k = 1:nseeds
        seed = offset + k
        result = history(N, h, pattern, seed)
        dest[:, :, k] .= result
        for i in TIMES
            println(io, join((N, h, pattern[1], seed, i, result[:, i]...), ","))
        end
    end
    flush(io)
    disc = discrete(N, h, pattern)
    target = continuous(N)
    avg = sum(dest; dims = 3) / nseeds
    se = sqrt.(sum(abs2, dest .- avg; dims = 3) / ((nseeds - 1) * nseeds))
    z = maximum(max.(0.0, abs.(avg .- disc) .- 5e-11) ./ se)
    norms = [logerror(dest[k, :, :], target[k, :]) for k = 1:3]
    println((; N, h, pattern, offset, z, pass = z <= 6, norms))
    flush(stdout)
    return norms, z
end
function driver()
    oracle()
    history(16, 0.5, MODES[1], 839999)
    println((; rss = Int(Sys.maxrss()), warmup = true))
    flush(stdout)
    offset = 840000
    worst = 0.0
    open(joinpath(@__DIR__, "moments.csv"), "w") do io
        println(io, "N,h,opening_factor,seed,t,Ey,E2,Tyy_minus_T3,Dy,D2")
        for pattern in MODES
            table = []
            for h in (0.5, 0.25, 0.125)
                c = @timed batch(io, 1024, h, pattern, offset)
                result, z = c.value
                push!(table, result)
                worst = max(worst, z)
                offset += nseeds
                println((; c.time, c.bytes, c.gctime, peak = Int(Sys.maxrss())))
                flush(stdout)
            end
            for k = 1:3
                coarse, fine = table[1][k], table[2][k]
                p = log2(coarse.error / fine.error)
                s = sqrt(coarse.variance + fine.variance)
                target = k == 3 ? 1 : 2
                println((;
                    pattern,
                    observable = NAMES[k],
                    p,
                    s,
                    target,
                    pass = s <= 0.1 && abs(p - target) <= (target == 1 ? 0.35 : 0.3),
                ))
            end
        end
        _, z = batch(io, 128, 0.25, MODES[2], offset)
        worst = max(worst, z)
    end
    @assert worst <= 6
    println((; worst, discrete_controls_passed = true))
end
driver()
