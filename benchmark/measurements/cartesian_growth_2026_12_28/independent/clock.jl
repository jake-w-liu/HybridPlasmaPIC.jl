function crossing(n, T, shape)
    h = T(0.1)
    # Choose h originating in the appropriate precision. Some rounded products
    # at this exact depth lie on the far side of the receipt threshold.
    probe = init!(setup(n, T, shape; dt = h, photoionization = photolaw))
    records = snapshot(probe).photo_source.lifetimes
    for (depth, id) in records[1:2]
        near = Float64(Q(depth) / Q(h))
        for λ in (prevfloat(near), near, nextfloat(near))
            cfg = (; photolaw..., hazard = λ)
            st = init!(setup(n, T, shape; dt = h, photoionization = cfg))
            s = snapshot(step!(st))
            expected = count(r -> Q(first(r)) <= Q(h) * Q(λ), records)
            @test s.photo_source.phase.born == expected
            println((; h, id, depth, λ, rounded = Float64(h) * λ, expected))
        end
    end
    # Check the fixed represented clock against direct sequential addition and
    # exact cumulative counts. Birth limits check earlier nonuniform increments.
    for rate in (10.0, prevfloat(10.0), nextfloat(10.0))
        law = (; pairlaw..., capacity = 56, rate, birth_limit = 2)
        st = init!(setup(n, T, shape; dt = h, pair_supply = law))
        t = zero(T)
        for j = 1:60
            step!(st)
            @test st.pair_supply.last_opening == Float64(t)
            t += h
            @test st.time === t
            @test st.pair_supply.born == min(law.capacity, floor(Int, Q(t) * Q(rate)))
        end
        @test snapshot(st).step == 60
    end
end
@testset "Clock crossings $T" for T in (Float32, Float64)
    crossing((4, 5), T, CIC())
end
flush(stdout)
function check_late_error()
    n = (4, 5)
    T = Float32
    shape = CIC()
    # At a narrow chart, the first representable birth can have a later
    # subnormal companion. Build a deterministic fixture directly from draws.
    L = (16floatmin(T), T(5))
    findbad(k) = any(d -> 0 < expected_x(2k - 1, d, L[d]) < floatmin(T), 1:2)
    firstbad = findfirst(findbad, 1:256)
    @assert firstbad !== nothing
    cfg = (; pairlaw..., rate = 16firstbad, capacity = firstbad, velocity = (0, 0, 0))
    # The grid must still resolve k and 1/k. The narrow first width sets
    # k_max about 0.79/floatmin(T) in the derivative grid.
    st = init!(setup(n, T, shape; L, pair_supply = cfg))
    start = snapshot(st)
    ctx = (CUDA.context(), CUDA.stream())
    for j = 1:2
        @test_throws "source endpoint" step!(st)
        @test isequal(snapshot(st), start)
        @test ctx == (CUDA.context(), CUDA.stream())
        @test !st.busy[]
    end
    println((; L, firstbad))
end
@testset "Late failure after device-side allocation and field solve" begin
    check_late_error()
end
flush(stdout)
