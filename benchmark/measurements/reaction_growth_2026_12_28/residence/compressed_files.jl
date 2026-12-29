let src = read(joinpath(@__DIR__, "late.jl"), String)
    Base.include_string(@__MODULE__, first(split(src, "function check(T")), "late.jl")
end
const Q = Rational{BigInt}
function compressed(T, exponent)
    period = 1 << exponent
    half = period ÷ 2
    v1, v2 = 3 / period, 5 / period
    x1 = (1 / 2 + 1 / (2period) - v1) / 4
    x2 = (3 / 2 + 1 / (2period) - v2) / 4
    function sim(b)
        pair(T, b; x1, x2, v1, v2)
    end
    source = sim(4)
    step!(source..., 1 / 4)
    @test first(source).recombination.total.events == 2
    for (j, product) in enumerate(
        H._ionizing_es_ballistic_snapshot(
            first(source),
            first(source).recombination.transport,
        ).particles,
    )
        @test product.velocity[1] == Q(j == 1 ? v1 : v2)
        @test product.position[1] == Q((j - 1 / 2 + 1 / (2period)) / 4)
    end
    step!(source..., 1 / 4)
    saved = snapshot(source)
    for (n, limit, expected) in
        ((half - 1, 3, true), (half, 3, false), (half + 1, 3, false), (period + 1, 4, true))
        count = n + 1
        phase = (; saved.source..., time = T(count / 4), step = count)
        transport = (;
            saved.transport...,
            elapsed = big(count) // 4,
            intervals = [(dt = T(1 / 4), count = count)],
        )
        data = (; saved..., source = phase, transport, residence_budget = limit)
        record = deepcopy(data)
        target = sim(limit)
        before = snapshot(target)
        function attempt()
            try
                H._validate_checkpoint_state(data, first(target))
                return true
            catch ex
                ex isa ArgumentError &&
                    occursin("segment budget exhausted", sprint(showerror, ex)) || rethrow()
                return false
            end
        end
        mktempdir() do dir
            raw, arc = joinpath(dir, "state"), joinpath(dir, "archive")
            serialize(raw, data)
            archive_run(arc, source...; rng_seed = 3)
            H.save_run(arc, data, H.load_run(arc).meta)
            @test isequal(H.load_run(arc).state, data)
            for (reader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                replica = sim(limit)
                initial = snapshot(replica)
                if expected
                    reader(replica..., path)
                    @test isequal(snapshot(replica), data)
                    if n == half - 1
                        @test_throws "segment budget exhausted" step!(replica..., 1 / 4)
                        @test isequal(snapshot(replica), data)
                    end
                else
                    @test_throws "segment budget exhausted" reader(replica..., path)
                    @test isequal(snapshot(replica), initial)
                end
                @test !first(replica).busy[]
            end
        end
        @test attempt() == expected
        cost = [@timed attempt() for _ = 1:9]
        @test all(t -> t.value == expected, cost)
        @test isequal(record, data)
        us = sort(map(t -> t.time * 1e6, cost))[5]
        bytes = sort(map(t -> t.bytes, cost))[5]
        println((; T, exponent, n, limit, expected, us, bytes))
        if expected
            H._restore_checkpoint_state!(target..., data)
            @test isequal(snapshot(target), data)
            if n == half - 1
                @test_throws "segment budget exhausted" step!(target..., 1 / 4)
                @test isequal(snapshot(target), data)
            end
        else
            @test_throws "segment budget exhausted" H._restore_checkpoint_state!(target..., data)
            @test isequal(snapshot(target), before)
        end
    end
end
@testset "Compressed source clock reaches its first simultaneous crossing" begin
    compressed(Float32, 18)
    compressed(Float64, 40)
end
