module Stress
using LinearAlgebra, Random, Test
BLAS.set_num_threads(1)
println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
module MainPatch
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
end
module Longer
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
end
function draw(rng, n, c)
    # Random interval cuts also support billions of rows without materializing them.
    cuts = sort!(rand(rng, 0:n, c - 1))
    return diff(vcat(0, cuts, n))
end
function direct(rng, ns, c, active, reuse)
    cells = map(n -> draw(rng, n, c), ns)
    p = t = x = 0
    for i = 1:3
        active[i] || continue
        for r in cells[i]
            if r >= 2
                p += iseven(r) ? div(r, 2) : div(r - 3, 2) + 3
                t += isodd(r)
            end
        end
    end
    for (a, b) in zip(cells[1], cells[3])
        x += min(a, b) == 0 ? 0 : reuse ? max(a, b) : min(a, b)
    end
    return p, t, x
end
function validate(M, nums, c, active, reuse, k, last, prior)
    rows = map(n -> (; weight = Base.OneTo(n)), nums)
    total = last .+ prior
    phase = (;
        pair_events = last[1],
        triplets = last[2],
        total_pair_events = total[1],
        total_triplets = total[2],
        cross = (; pair_events = last[3], total_pair_events = total[3]),
    )
    cross = (; species = (1, 3), pairing = reuse ? :reuse : :matched)
    return M._des_coulomb_inventory(i -> active[i], "audit", phase, k + 1, rows, c, cross)
end
function stress()
    rng = Xoshiro(59981)
    large = small = mixed = 0
    nmax = 0
    for i = 1:100000
        ns = if iszero(i % 3)
            large += 1
            ntuple(_ -> rand(rng, 0:Int(typemax(Int32) - 1)), 3)
        elseif (i % 3) == 1
            small += 1
            ntuple(_ -> rand(rng, 0:8), 3)
        else
            mixed += 1
            (rand(rng, 0:8), rand(rng, 0:Int(typemax(Int32) - 1)), rand(rng, 0:8))
        end
        c = rand(rng, 2:16)
        reuse = rand(rng, Bool)
        active = ntuple(_ -> rand(rng, Bool), 3)
        kb = min(Int(typemax(UInt32) - 1), div(typemax(Int), 2 * max(1, sum(ns))) - 1)
        k = rand(rng, (0, 1, 2, 3, 4, 5, 6, 9, 16, kb))
        nmax = max(nmax, k)
        first = rand(rng, 0:k)
        a = direct(rng, ns, c, active, reuse)
        b = direct(rng, ns, c, active, reuse)
        last = direct(rng, ns, c, active, reuse)
        prior = first .* a .+ (k - first) .* b
        validate(MainPatch, ns, c, active, reuse, k, last, prior)
        validate(Longer, ns, c, active, reuse, k, last, prior)
    end
    println((; small, mixed, large, largest_k = nmax))
end
@time stress()
end
