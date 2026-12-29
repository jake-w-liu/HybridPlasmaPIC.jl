function forced_oracle(f, rmask, n, b, mins)
    for mask = 0:(1<<n)-1
        count_ones(mask) == b && mask & rmask == rmask || continue
        k = 0
        admissible = true
        for p = 1:n
            if mask & (1 << (p - 1)) != 0
                k += 1
                if !f(p, k)
                    admissible = false
                    break
                end
            elseif k < mins[p]
                admissible = false
                break
            end
        end
        admissible && return true
    end
    return false
end
function dynamic_check()
    count = valid = 0
    function compare(n, b, rmask, mins, f)
        required = BitVector(!iszero(rmask & (1 << (p - 1))) for p = 1:n)
        forced = (p, k) -> k < mins[p]
        oracle = forced_oracle(f, rmask, n, b, mins)
        @assert H._ionizing_es_ordered_births(f, required, b, forced) == oracle
        return oracle
    end
    for n = 0:3, b = 0:n, rmask = 0:(1<<n)-1
        for mins in Iterators.product(ntuple(_ -> 0:b+1, n)...)
            for bits = 0:(1<<(n*b))-1
                f = (p, k) -> !iszero(bits & (1 << ((p - 1) * b + k - 1)))
                valid += compare(n, b, rmask, mins, f)
                count += 1
            end
        end
    end
    rng = Xoshiro(209)
    for _ = 1:50_000
        n = rand(rng, 4:13)
        b = rand(rng, 0:n)
        rmask = rand(rng, 0:(1<<n)-1)
        mins = rand(rng, 0:b+1, n)
        rows = rand(rng, Bool, n, b)
        valid += compare(n, b, rmask, mins, (p, k) -> rows[p, k])
        count += 1
    end
    @show count valid
end
dynamic_check()
