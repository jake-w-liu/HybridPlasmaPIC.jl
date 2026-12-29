using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function windows(atoms, n)
    windows = H._IonizingESResidenceWindow[]
    base = big(0)
    for (x, v) in atoms
        d = length(x)
        base += H._ionizing_es_residence_crossings!(
            windows,
            ntuple(_ -> 3, d),
            Q.(x),
            Q.(v),
            ntuple(_ -> Q(1), d),
            Q(1),
            n,
        )
    end
    return windows, base
end
function check(label, atoms, n, peak)
    patterns, base = windows(atoms, n)
    solve(limit) = H._ionizing_es_residence_excess(patterns, n, limit - base)
    @test !solve(peak)
    @test solve(peak - 1)
    samples = map(1:11) do i
        @timed begin
            patterns, base = windows(atoms, n)
            (
                H._ionizing_es_residence_excess(patterns, n, peak - base),
                H._ionizing_es_residence_excess(patterns, n, peak - 1 - base),
            )
        end
    end
    @test all(t -> t.value == (false, true), samples)
    us = sort(map(t -> t.time * 1e6, samples))[6]
    bytes = sort(map(t -> t.bytes, samples))[6]
    println((; label, donors = length(atoms), n, peak, us, bytes))
    flush(stdout)
end
oneaxis(x, v) = ((x,), (v,))
@testset "Long exact windows and signed face intersections" begin
    q = big(2)^52
    p = q ÷ 4 + 1
    β = 1 // (2q)
    for count in (10^6, 10^12, typemax(Int))
        check(:equal, [oneaxis(β, p // q), oneaxis(β + 1 // 2, p // q)], count, 1)
        check(:opposite, [oneaxis(β, p // q), oneaxis(1 - β, -p // q)], count, 2)
        check(:complementary, [oneaxis(β, p // q), oneaxis(1 - β, (q - p) // q)], count, 1)
        check(:endpoint, [oneaxis(0, 1 // 16), oneaxis(0, 3 // 8)], count, 1)
        check(:corner, [((β, β, β), (p // q, p // q, p // q))], count, 1)
        check(:stagger, [((β, β + 1 // 2, β), (p // q, p // q, p // q))], count, 1)
        check(:stationary, [oneaxis(β, 0), oneaxis(0, 1), oneaxis(0, -1)], count, 0)
        check(:dense, [oneaxis(β + i // 64, p // q) for i = 0:63], count, count >= q ÷ 64 ? 17 : 16)
    end
    for n in (Int(q ÷ 64 - 1), Int(q ÷ 64))
        check(
            :dense_transition,
            [oneaxis(β + i // 64, p // q) for i = 0:63],
            n,
            n >= q ÷ 64 ? 17 : 16,
        )
    end
    shifted = [oneaxis(β, p // q), oneaxis(1 - β - 1 // q, (q - p) // q)]
    first = Int(q - invmod(p, q))
    check(:rare_before, shifted, first, 1)
    check(:rare_at, shifted, first + 1, 2)
    check(:rare_later, shifted, first + 2, 2)
    slow = [oneaxis(1 // 4, 1 // 2 + 1 // (2q)), oneaxis(3 // 4, 1 // 2)]
    check(:slow_before, slow, Int(q ÷ 2), 1)
    check(:slow_after, slow, Int(q ÷ 2 + 2), 2)
    coprime = [2^24 - 1, 2^24]
    paired = [oneaxis(1 // (2u), 1 // u) for u in coprime]
    check(:coprime_before, paired, prod(coprime) - 1, 1)
    check(:coprime_after, paired, prod(coprime) + 1, 2)
    triple = [2^17 - 1, 2^17, 2^17 + 1]
    aligned = [oneaxis(1 // (2u), 1 // u) for u in triple]
    check(:triple_before, aligned, prod(triple) - 1, 2)
    check(:triple_after, aligned, prod(triple) + 1, 3)
    check(
        :huge_exact_rates,
        [oneaxis(β, q^2 + p // q), oneaxis(1 - β, q^3 + (q - p) // q)],
        typemax(Int),
        q^2 + q^3 + 1,
    )
end
function groups(seed, tries)
    rng = Xoshiro(seed)
    misses = 0
    for i = 1:tries
        n = rand(rng, 513:1750)
        visits = zeros(Int, n)
        windows = H._IonizingESResidenceWindow[]
        freq = Tuple{Int,Int}[]
        for j = 1:rand(rng, 1:8)
            a, q = if j > 1 && rand(rng) < 0.4
                rand(rng, freq)
            else
                q = rand(rng, 1750:15000)
                (rand(rng, 1:q÷2), q)
            end
            push!(freq, (a, q))
            l = rand(rng, 0:q-1)
            width = rand(rng, 1:q-1)
            push!(windows, (a, q, l, l + width - 1, 1))
            for k = 0:n-1
                visits[k+1] += mod(a * k - l, q) < width
            end
        end
        peak = maximum(visits)
        misses += argmax(visits) > 32
        for limit in (peak - 1, peak, peak + 1)
            exceeds = H._ionizing_es_residence_excess(windows, n, big(limit))
            exceeds == (peak > limit) || error((; i, n, windows, limit, peak, exceeds))
        end
        i % 500 == 0 && (println("group case ", i); flush(stdout))
    end
    @show tries misses
end
@time groups(0x1934, 2000)
