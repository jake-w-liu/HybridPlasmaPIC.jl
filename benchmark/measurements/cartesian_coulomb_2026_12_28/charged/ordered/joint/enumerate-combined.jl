module VerifyHistories
using LinearAlgebra
using Test
BLAS.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
println((; VERSION, Julia_threads = Threads.nthreads(), BLAS_threads = BLAS.get_num_threads()))
module Old
include("before.jl")
end
module New
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
function _audit_exact(bounds, x, p, t, k)
    _des_cross_groups_fit(bounds, bounds.a + bounds.b, x, p, t, k) || return false
    return _des_visit_history_fit(
        _des_visit_grid(bounds),
        _des_self_bounds((), bounds.cells),
        x,
        p,
        t,
        k,
    )
end
end

function configs(n, c)
    c == 1 && return [[n]]
    return [vcat(i, tail) for i = 0:n for tail in configs(n - i, c - 1)]
end
function self(n)
    n < 2 && return (0, 0)
    return iseven(n) ? (n ÷ 2, 0) : (3 + (n - 3) ÷ 2, 1)
end
function occupancy(A, B, active, reuse)
    p = t = x = 0
    for (a, b) in zip(A, B)
        if active[1]
            i, j = self(a)
            p += i
            t += j
        end
        if active[2]
            i, j = self(b)
            p += i
            t += j
        end
        if min(a, b) > 0
            x += reuse ? max(a, b) : min(a, b)
        end
    end
    return p, t, x
end
function inventory(M, cells, nums, active, reuse, steps, earlier, last; ids = (1, 2))
    rows = map(n -> (; weight = Base.OneTo(n)), nums)
    total = earlier .+ last
    phase = (;
        pair_events = last[1],
        triplets = last[2],
        total_pair_events = total[1],
        total_triplets = total[2],
        cross = (; pair_events = last[3], total_pair_events = total[3]),
    )
    cross = (; species = ids, pairing = reuse ? :reuse : :matched)
    M._des_coulomb_inventory(i -> active[i], "audit", phase, steps, rows, cells, cross)
end
function current_accepts(bounds, sig, k)
    p, t, x = sig
    (; a, b, reuse) = bounds
    Old._des_cross_events_fit(bounds, x, p, t, k) || return false
    if reuse
        Old._des_reuse_groups_fit(bounds, a + b, x, p, t, k) || return false
    elseif a == b && x == k * a
        iseven(p) && iseven(t) || return false
    end
    return true
end
function all_cases(; before, limit = 8, cmax = 5, kmax = 4)
    bypolicy = zeros(Int, 2, kmax, 3)
    examples = zeros(Int, 2, kmax)
    witnesses = 0
    for c = 2:cmax
        ways = [configs(n, c) for n = 0:limit]
        for a = 0:limit, b = 0:a, reuse in (false, true)
            active = (true, true)
            scenarios = Set(occupancy(A, B, active, reuse) for A in ways[a+1] for B in ways[b+1])
            witnesses += length(ways[a+1]) * length(ways[b+1])
            cap = Old._des_cross_cap((; pairing = reuse ? :reuse : :matched), a, b)
            bounds = (; a, b, cells = c, reuse, self_a = true, self_b = true, capacity = cap)
            sums = Set([(0, 0, 0)])
            for k = 1:kmax
                sums = Set(v .+ s for v in sums for s in scenarios)
                valid = Set((s[1], s[2]) for s in sums)
                for (p, t) in valid, x = 0:k*cap
                    target = (p, t, x)
                    possible = target in sums
                    accepted = current_accepts(bounds, target, k)
                    if possible && !accepted
                        error(("false rejection", bounds, k, target))
                    end
                    if accepted && !possible && examples[1+reuse, k] < 5 && a >= 2 && b >= 2
                        witness = first(s for s in sums if s[1:2] == (p, t))
                        println((; a, b, c, reuse, k, p, t, impossible = x, possible = witness[3]))
                        inventory(Old, c, (a, b), active, reuse, k + 1, target, first(scenarios))
                        k == 1 &&
                            inventory(Old, c, (a, b), active, reuse, 2, first(scenarios), target)
                        examples[1+reuse, k] += 1
                    end
                    if !before
                        after = New._audit_exact(bounds, x, p, t, k)
                        possible == after ||
                            error(("new disagreement", bounds, k, target, possible, after))
                    end
                    bypolicy[1+reuse, k, 1] += 1
                    bypolicy[1+reuse, k, 2] += possible
                    bypolicy[1+reuse, k, 3] += accepted && !possible
                end
            end
        end
    end
    for reuse in (false, true), k = 1:kmax
        n, v, f = bypolicy[1+reuse, k, :]
        println((; reuse, k, checked = n, valid = v, impossible_admitted_before = f))
    end
    println((;
        witnesses,
        all_checked = sum(bypolicy[:, :, 1]),
        valid = sum(bypolicy[:, :, 2]),
        impossible_admitted_before = sum(bypolicy[:, :, 3]),
    ))
end
@time all_cases(; before = ARGS[1] == "before")
end
