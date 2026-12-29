let text = read(joinpath(@__DIR__, "fallback.jl"), String)
    text = first(split(text, "@testset"))
    Base.include_string(@__MODULE__, text, "fallback.jl")
end
function work(q, n, lanes)
    windows = score(q, n, lanes)
    ceiling = length(lanes) - 1
    valid = n < q
    search() = H._ionizing_es_residence_excess(windows, n, big(ceiling))
    sweep() = H._ionizing_es_residence_scan(windows, n, big(ceiling))
    function bench(f)
        @test f() == !valid
        trials = map(_ -> (@timed f()), 1:9)
        @test all(t -> t.value == !valid, trials)
        return (
            us = sort(map(t -> t.time * 1e6, trials))[5],
            bytes = sort(map(t -> t.bytes, trials))[5],
        )
    end
    cost = bench(search)
    direct = q < 10000 ? bench(sweep) : nothing
    println((;
        q,
        n,
        groups = length(H._ionizing_es_residence_groups(windows)),
        valid,
        cost,
        direct,
    ))
    flush(stdout)
end
@testset "Exact search of distinct speeds" begin
    for q in (1021, 2053, 4099, 2^48 + 1)
        for n in (q - 1, q)
            work(q, n, 2:66)
            work(q, n, [2, 3, ((q÷3):(q÷3+25))...])
        end
    end
end
