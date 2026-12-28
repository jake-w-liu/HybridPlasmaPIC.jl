@testset "Slab rate source checks every earlier clock interval" begin
    seeds = [ParticleSet{1,Float64}(0; q) for q in (-1, 1)]
    function check(capacity, limit)
        # The first increment > 2 is at step 22, inside a uniform run of
        # represented increments. A cap of 44 makes that batch exactly 2.
        settings = (; rate = 2 + 3 / 64, weight = 1.0, capacity, birth_limit = limit)
        cfg = E._dcp_seed_config(
            (16,),
            (1.0,),
            seeds,
            1.0,
            0.0,
            2,
            :neighbor,
            CIC(),
            nothing,
            settings,
        )
        pair = (
            initial_counts = (0, 0),
            initial_max_id = UInt64(0),
            born = capacity,
            last_born = 0,
            last_opening = 39.0,
        )
        phase = (initialized = true, time = 40.0, step = 40, last_dt = 1.0, pair_supply = pair)
        return E._dcp_checkpoint_phase(phase, (; configuration = cfg))
    end
    @test check(44, 2) === nothing
    @test check(46, 3) === nothing
    @test_throws "earlier pair batch" check(45, 2)
    @test_throws "earlier pair batch" check(46, 2)
end

@testset "Source clocks use rounded additions in $T" for T in (Float32, Float64)
    dt = T(0.1)
    clock = accumulate(+, fill(dt, 400))
    Q = Rational{BigInt}
    for rate in T[10, 20, 24, 31.25]
        totals = [min(250, floor(Int, Q(rate) * Q(t))) for t in clock]
        batches = diff([0; totals])
        high = maximum(batches)
        phase = (born = totals[end], last_born = batches[end])
        policy = (; rate, capacity = 250, birth_limit = high)
        @test E._des_check_pair_history(policy, phase, dt, length(clock)) === nothing
        strict = (; policy..., birth_limit = high - 1)
        @test_throws "earlier pair" E._des_check_pair_history(strict, phase, dt, length(clock))
    end

    # The exposure must reach each depth exactly. The rounded product
    # can already equal that depth when the exact product falls short.
    hazard = T(0.3)
    records = sort!([
        f(hazard * clock[i]) for i in (1, 7, 19, 121, 399) for f in (prevfloat, identity, nextfloat)
    ])
    policy = (; hazard)
    expected = Int[]
    for d in records
        i = findfirst(t -> Q(hazard) * Q(t) >= Q(d), clock[1:end-1])
        i === nothing || push!(expected, i)
    end
    steps = E._des_photo_steps(policy, records, identity, dt, length(clock))
    @test steps == expected
    peak = maximum(i -> count(==(i), expected), unique(expected))
    @test E._des_check_photo_batches(steps, peak) === nothing
    @test_throws "earlier photoionization" E._des_check_photo_batches(steps, peak - 1)
    # Long histories with just two earlier expirations use few clock runs.
    n = 1 << (precision(T) - 1)
    records = T[0.5, 1, nextfloat(one(T))]
    @test E._des_photo_steps((hazard = one(T),), records, identity, inv(T(n)), n + 1) == [n ÷ 2, n]
end
