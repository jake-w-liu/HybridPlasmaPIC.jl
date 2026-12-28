using Random
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
function oracle(rng, active, counts, cells, reuse)
    events = triplets = visits = 0
    a, b = zero(1), zero(1)
    bins = zeros(Int, cells)
    for (i, n) in enumerate(counts)
        fill!(bins, 0)
        occupied = rand(rng, 1:cells)
        offset = rand(rng, 0:cells-1)
        for _ = 1:n
            bins[mod1(rand(rng, 1:occupied) + offset, cells)] += 1
        end
        if active[i]
            for pop in bins
                ordinary, extra = divrem(pop, 2)
                if extra == 1 && pop > 1
                    triplets += 1
                    events += ordinary + 2
                else
                    events += ordinary
                end
            end
        end
        if i == 1
            a = copy(bins)
        end
        if i == 2
            for (l, r) in zip(a, bins)
                iszero(l * r) && continue
                visits += reuse ? max(l, r) : min(l, r)
            end
        end
    end
    return events, triplets, visits
end
function test(N)
    rng = Xoshiro(10651)
    @time for i = 1:N
        ns = rand(rng, 2:6)
        cells = rand(rng, (2, 2, 3, 4, 5, 9, 11, 16, 29))
        k = rand(rng, (1, 2, 3, 4, 5, 6, 8, 17))
        reuse = rand(rng, Bool)
        counts = rand(rng, 0:rand(rng, (3, 6, 8, 8, 12, 18, 35)), ns)
        active = rand(rng, Bool, ns)
        E = T = V = 0
        ls = ntuple(_ -> 0, 3)
        for _ = 1:k
            ls = oracle(rng, active, counts, cells, reuse)
            E += ls[1]
            T += ls[2]
            V += ls[3]
        end
        phase = (
            pair_events = ls[1],
            triplets = ls[2],
            total_pair_events = E,
            total_triplets = T,
            cross = (pair_events = ls[3], total_pair_events = V),
        )
        cross = (species = (1, 2), pairing = reuse ? :reuse : :matched)
        species = [(weight = 1:n,) for n in counts]
        try
            _des_coulomb_inventory(i -> active[i], "Cartesian", phase, k, species, cells, cross)
        catch err
            @show i active counts phase k cells cross
            rethrow()
        end
    end
    println("accepted $N constructed legal collision histories")
end
test(200000)
