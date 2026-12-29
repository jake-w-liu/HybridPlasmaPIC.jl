using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function score(q, n, lanes)
    windows = H._IonizingESResidenceWindow[]
    base = 0
    for p in lanes
        base += H._ionizing_es_residence_crossings!(
            windows,
            (4,),
            (Q(1 // (2q)),),
            (Q(p // q),),
            (Q(1),),
            Q(1),
            n,
        )
    end
    @test length(windows) == length(lanes)
    @test iszero(base)
    return windows
end
function sample(q, n, lanes)
    windows = score(q, n, lanes)
    ceiling = length(lanes) - 1
    valid = n < q
    solve() = H._ionizing_es_residence_excess(windows, n, big(ceiling))
    @test solve() == !valid
    @test H._ionizing_es_residence_scan(windows, n, big(ceiling)) == !valid
    results = map(_ -> (@timed solve()), 1:5)
    @test all(t -> t.value == !valid, results)
    us = sort(map(t -> t.time * 1e6, results))[3]
    bytes = sort(map(t -> t.bytes, results))[3]
    println((; q, n, groups = length(H._ionizing_es_residence_groups(windows)), valid, us, bytes))
    flush(stdout)
end
@testset "Both work limits trigger exact sweeps" begin
    for q in (1021, 2053, 4099)
        for n in (q - 1, q)
            sample(q, n, 2:66)
            sample(q, n, [2, 3, ((q÷3):(q÷3+25))...])
        end
    end
end
