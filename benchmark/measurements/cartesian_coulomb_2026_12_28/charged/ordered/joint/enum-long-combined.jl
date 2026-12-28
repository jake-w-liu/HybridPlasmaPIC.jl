module More
using LinearAlgebra, Test
BLAS.set_num_threads(1)
println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
module Old
include("before.jl")
end
module New
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
end
function configs(n, c)
    c == 1 && return [[n]]
    return [vcat(i, tail) for i = 0:n for tail in configs(n - i, c - 1)]
end
function count_self(a)
    events = trips = 0
    for n in a
        if n >= 2
            trips += isodd(n)
            events += iseven(n) ? div(n, 2) : 3 + div(n - 3, 2)
        end
    end
    return (events, trips, 0)
end
function visits(a, b, reuse)
    n = 0
    for (i, j) in zip(a, b)
        if min(i, j) > 0
            n += reuse ? max(i, j) : min(i, j)
        end
    end
    return n
end
function inventory(M, c, nums, active, reuse, step, earlier, last)
    rows = map(n -> (; weight = Base.OneTo(n)), nums)
    total = earlier .+ last
    phase = (;
        pair_events = last[1],
        triplets = last[2],
        total_pair_events = total[1],
        total_triplets = total[2],
        cross = (; pair_events = last[3], total_pair_events = total[3]),
    )
    return M._des_coulomb_inventory(
        i -> active[i],
        "audit",
        phase,
        step,
        rows,
        c,
        (; species = (1, 3), pairing = reuse ? :reuse : :matched),
    )
end
function focused()
    @testset "Actual inventory, k accumulated histories and one last interval" begin
        for reuse in (false, true), k in (1, 2, 3, 4)
            n = reuse ? 3 : 2
            good = (4, 1, n)
            prior = (4k, k, n * k)
            bad1 = (4k, k, n * k - 1)
            bad2 = (4, 1, n - 1)
            vals = (2, (3, 1, 2), (true, true, true), reuse, k + 1)
            @test inventory(Old, vals..., bad1, good) === nothing
            @test inventory(Old, vals..., prior, bad2) === nothing
            @test_throws "cross Coulomb counts" inventory(New, vals..., bad1, good)
            @test_throws "cross Coulomb counts" inventory(New, vals..., prior, bad2)
            @test inventory(New, vals..., prior, good) === nothing
            @test inventory(New, vals..., (4k, k, 0), good) === nothing
            @test inventory(New, vals..., prior, (4, 1, 0)) === nothing
            # A non-cross population supplies one pair. The cross sides
            # may now use a (3,0) triplet opposite (1,1) singletons.
            @test inventory(
                New,
                2,
                (3, 2, 2),
                (true, true, true),
                reuse,
                k + 1,
                (4k, k, k * (reuse ? 3 : 1)),
                good,
            ) === nothing
        end
        # No terms have been counted at step zero. Each species can
        # still contain nonempty rows.
        @test inventory(New, 2, (3, 2, 2), (true, true, true), true, 0, (0, 0, 0), (0, 0, 0)) ===
              nothing
        for reuse in (false, true), active in ((false, true, true), (true, true, true))
            @test inventory(New, 2, (0, 0, 2), active, reuse, 1, (0, 0, 0), (1, 0, 0)) === nothing
        end
        n = Int(typemax(Int32) - 2)
        k = Int(typemax(UInt32) - 1)
        for reuse in (false, true)
            @test inventory(
                New,
                n,
                (n, 1, n),
                (true, true, true),
                reuse,
                k + 1,
                (0, 0, k * n),
                (0, 0, n),
            ) === nothing
            @test inventory(
                New,
                2,
                (3, 1, 2),
                (true, true, true),
                reuse,
                k + 1,
                (4k, k, k * (reuse ? 3 : 2)),
                (4, 1, reuse ? 3 : 2),
            ) === nothing
        end
        # Outside the bounded table, all groups are pairs. Each selected
        # cell occupancy must be even in either policy.
        for reuse in (false, true)
            @test inventory(
                New,
                2,
                (10, 1, 10),
                (true, true, true),
                reuse,
                8,
                (70, 0, 70),
                (10, 0, 10),
            ) === nothing
            @test_throws "cross Coulomb counts" inventory(
                New,
                2,
                (10, 1, 10),
                (true, true, true),
                reuse,
                8,
                (70, 0, 69),
                (10, 0, 10),
            )
        end
    end
end
function extra_species()
    checked = valid = outer = excluded = 0
    for c = 2:4
        ways = [configs(n, c) for n = 0:6]
        for a = 1:4,
            b = 1:4,
            reuse in (false, true),
            self_a in (false, true),
            self_b in (false, true)

            self_a || self_b || continue
            capacity = New._des_cross_cap((; pairing = reuse ? :reuse : :matched), a, b)
            cfg = (; a, b, cells = c, self_a, self_b, reuse, capacity)
            grid = New._des_visit_grid(cfg)
            one = Set(
                (self_a ? count_self(A) : (0, 0, 0)) .+ (self_b ? count_self(B) : (0, 0, 0)) .+
                (0, 0, visits(A, B, reuse)) for A in ways[a+1] for B in ways[b+1]
            )
            for extra in (0, 2, 3, 5)
                others = New._des_self_bounds((extra,), c)
                extra_one = Set(count_self(E) for E in ways[extra+1])
                scenarios = Set(f .+ g for f in one for g in extra_one)
                sums = Set([(0, 0, 0)])
                for k = 1:8
                    sums = Set(x .+ y for x in sums for y in scenarios)
                    k <= 4 && continue
                    for (p, t) in Set(s[1:2] for s in sums), x = 0:k*capacity
                        sig = (p, t, x)
                        expected = sig in sums
                        found = New._des_visit_history_fit(grid, others, x, p, t, k)
                        found ||
                            !expected ||
                            error((:mismatch, cfg, extra, k, sig, found, expected))
                        excluded += !found
                        checked += 1
                        valid += expected
                        if expected && mod(x + 3p + 7t, 17) == 1
                            inventory(
                                New,
                                c,
                                (a, extra, b),
                                (self_a, true, self_b),
                                reuse,
                                k + 1,
                                sig,
                                first(scenarios),
                            )
                            outer += 1
                        end
                    end
                end
            end
        end
    end
    println((; checked, valid, outer, excluded))
end
function inspect_vectors()
    cases = 0
    for reuse in (false, true), self_b in (false, true), a = 1:8, b = 1:8, c in (16, 17, 1000000000)
        cfg = (; a, b, cells = c, self_a = true, self_b, reuse)
        grid = New._des_visit_grid(cfg)
        for u = 0:grid.pair_limit, t = 0:grid.triplet_limit
            m = New._des_visit_mask(grid, 1, u, t)
            n = New._des_visit_mask(New._des_visit_grid((; cfg..., cells = a + b)), 1, u, t)
            m == n || error((cfg, u, t, m, n))
            cases += 1
        end
    end
    println((; large_grids = cases))
end
focused()
@time extra_species()
inspect_vectors()
end
