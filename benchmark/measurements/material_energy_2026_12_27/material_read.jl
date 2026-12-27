# Run in the revised project, with files written by matwrite.jl.
include("witness.jl")
check(:read, only(ARGS))

@testset "cold through near-light" begin
    base = model(Float64, 3, 0.5; birth = false).configuration
    ps = base.initial[1]
    gamma2(v) = inv(1 - v^2)
    old = merge(base, (; policy = :pec_whitney_boris_contacts_v3))
    vx = unique!(
        sort!([
            0.0,
            nextfloat(0.0),
            floatmin(Float64),
            [2.0^-k for k in (999, 845, 650, 500, 320, 150, 93, 64, 53, 33, 16, 10, 7, 5, 2)]...,
            [prevfloat(1.0, n) for n in (1, 2, 3, 5, 10, 20, 30, 300, 900, 10000, 1 << 25)]...,
            [nextfloat(0.75, n) for n in (-70:70)]...,
        ]),
    )
    for m in (0.0, 2.0^-400, 0.125, 1.0, π * 1e110)
        prev = Q(-1)
        for v in vx
            a = (Q(v), Q(0), Q(0))
            p, k = H._my_kinetics(base, ps, m, a)
            @test k >= prev
            @test p == first(H._my_kinetics(old, ps, m, a))
            g = sqrt(BigFloat(gamma2(Q(v))))
            ref = BigFloat(m) * BigFloat(v)^2 * g / (1 + inv(g))
            @test abs(BigFloat(k) - ref) <= abs(ref) * big(2.0)^-126
            prev = k
        end
    end
    a = (Q(0.75), Q(0), Q(0))
    orig = merge(base, (; c = 1.25))
    for n in (1, 2, 4, 16, 64)
        p, k = H._my_kinetics(orig, ps, 1 / n, a)
        @test k == 25 // (64n)
        @test p == (15 // (16n), 0, 0)
    end
end
flush(stdout)

@testset "joint v2 terminal return and updated v4 partitions" begin
    for T in (Float64, Float32), b in (true, false), coef in (0.0, 0.5, 1.0)
        fresh() = model(T, 4, coef; birth = b)
        seed = H._my_payload(fresh())
        current = step!(step!(fresh()))
        now = H._my_payload(current)
        configuration = merge(seed.configuration, (; policy = :pec_whitney_boris_contacts_v2))
        older, _ = H._my_advance(configuration, seed.frame, 1)
        frame, receipt = H._my_advance(configuration, older, 1)
        e = only(receipt.events)
        @test e.elapsed == 1 // 8
        point = map(x -> Q(T(x)), e.point)
        if T === Float64
            @test point != e.point
        end
        receipt.events[1] = merge(e, (; point))
        old = merge(seed, (; configuration, frame, receipt))
        for ranks in (1, 2, 4), rank = 0:ranks-1
            a, u = H._mym_partition(fresh(), old, rank, ranks)
            z, v = H._mym_partition(fresh(), now, rank, ranks)
            @test a.totals == z.totals == current.frame.totals
            @test u.opening.totals == v.opening.totals == current.receipt.opening.totals
            @test u.events == v.events == current.receipt.events
            @test u.work == v.work == current.receipt.work
            @test map(ps -> ps.id, a.species) == map(ps -> ps.id, z.species)
        end
    end
end
