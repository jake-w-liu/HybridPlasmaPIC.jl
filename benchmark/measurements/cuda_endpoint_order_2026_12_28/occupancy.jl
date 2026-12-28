include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
function compositions(n, c)
    c == 1 && return [[n]]
    [vcat(l, r) for l = 0:n for r in compositions(n - l, c - 1)]
end
function stats(x)
    t = count(n -> isodd(n) && n >= 3, x)
    (sum(n -> n ÷ 2, x) + 2t, t)
end
function sumsets(a, b)
    out = empty(a)
    for i in a, j in b
        push!(out, i .+ j)
    end
    out
end
function check()
    checked = 0
    for c = 2:3
        sets = [compositions(n, c) for n = 1:6]
        for a = 1:5, b = 1:5, z in (1, 2, 3, 4, 5, 6), both in (true, false), reuse in (true, false)

            others = Set((e, t, 0) for (e, t) in stats.(sets[z]))
            cross = Set{NTuple{3,Int}}()
            for x in sets[a], y in sets[b]
                f = reuse ? max : min
                visits = sum(i -> iszero(x[i] * y[i]) ? 0 : f(x[i], y[i]), eachindex(x))
                own = stats(x) .+ (both ? stats(y) : (0, 0))
                push!(cross, (own..., visits))
            end
            allsteps = sumsets(cross, others)
            reachable = copy(allsteps)
            cfg = (; species = (1, 2), pairing = reuse ? :reuse : :matched)
            bounds = (;
                a,
                b,
                cells = c,
                self_a = true,
                self_b = both,
                reuse,
                capacity = _des_cross_cap(cfg, a, b),
            )
            grid = _des_visit_grid(bounds)
            other = _des_self_bounds((z,), c)
            for k = 1:4
                for (e, t) in Set((x[1], x[2]) for x in reachable), visits = 0:(bounds.capacity*k)
                    fits = _des_visit_history_fit(grid, other, visits, e, t, k)
                    got = (e, t, visits) in reachable
                    if fits != got
                        @show a b z k c both reuse e t visits fits got
                        error("small table disagreement")
                    end
                    checked += 1
                end
                k < 4 && (reachable = sumsets(reachable, allsteps))
            end
        end
    end
    println(
        "checked $checked reachable self totals crossed with every possible matched/reuse count",
    )
end
@time check()
