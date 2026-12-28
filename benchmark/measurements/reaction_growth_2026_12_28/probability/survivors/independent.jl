include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/begin.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
# The opening charge and field cancel. Independent one-dimensional CIC:
# the unit four-point grid carries only the pair of +/-1 harmonics.
function electric(ps)
    rho = zeros(Q, 4)
    for pop in ps, k in eachindex(pop.id)
        x = 4Q(pop.x[1][k])
        left = floor(Int, x)
        r = x - left
        for (j, f) in ((mod1(left + 1, 4), 1 - r), (mod1(left + 2, 4), r))
            rho[j] += 4 * Q(pop.q) * Q(pop.weight[k]) * f
        end
    end
    @assert iszero(sum(rho))
    return [sum(Float64(rho[j]) * sinpi((k - j) / 2) for j = 1:4) / (4pi) for k = 1:4]
end
function totals(ps)
    p = zeros(Q, 3)
    K = Q(0)
    charge = Q(0)
    for row in ps, j in eachindex(row.id)
        m = Q(row.m) * Q(row.weight[j])
        charge += Q(row.q) * Q(row.weight[j])
        for c = 1:3
            v = Q(row.v[c][j])
            p[c] += m * v
            K += m * v^2 / 2
        end
    end
    return (; p, K, charge)
end
function manufactured(T, d, shape, k, seed)
    g = FourierGrid(ntuple(_ -> 4, d), ntuple(_ -> one(T), d))
    h = T(1 / 16)
    ps = pair(g, 3; speed = 0, q = T(1 / 4), charge = false)
    e, i = ps
    e.weight .= i.weight .= T[1/2, 3/2, 1]
    e.id .= UInt64[39, 7, 21]
    i.id .= UInt64[9, 11, 12]
    e.x[1] .= i.x[1] .= T[15, 17, 51] ./ 64
    for ax = 2:d
        e.x[ax] .= i.x[ax] .= T(1 / 8)
    end
    e.v[1] .= T[1, -1, -8]
    if d == 1
        e.v[2] .= T[0.5, 0.25, -0.75]
        i.v[2] .= T[-0.25, 0.75, 1.0]
        e.v[3] .= T[0.25, -0.5, 0.125]
        i.v[3] .= T[0.5, 0.25, 1.0]
    end
    rate = T(k / 4^(d - 1))
    config = (; rate, policy = :unequal_weight, rng = Xoshiro(seed), neutral_transport = :ballistic)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        shape,
        neutral_inventory = 0,
        E_iz = 1 / 8,
        cross_section = 0,
        recombination = config,
        rng = Xoshiro(999),
    )
    init!(st, ps)
    @test all(iszero, st.inner.ne) && all(a -> all(iszero, a), st.inner.E)
    before = deepcopy(ps)
    before[1].x[1] .+= h .* before[1].v[1]
    start = totals(before)
    expected = deepcopy(before)
    ne, ni = expected
    used = falses(3)
    rng = Xoshiro(seed)
    ids = Tuple{UInt64,UInt64}[]
    energy = Q(0)
    neutral = Q(0)
    P = zeros(Q, 3)
    for (p, j) in ((1, 2), (2, 1), (3, 2))
        @test floor(Int, 4 * ne.x[1][p]) == floor(Int, 4 * ni.x[1][j])
        used[j] && continue
        we, wi = Q(ne.weight[p]), Q(ni.weight[j])
        prob = -expm1(-T(4^d * Q(h) * Q(rate) * max(we, wi)))
        prob > 0 && rand(rng, T) < prob || continue
        used[j] = true
        push!(ids, (ne.id[p], ni.id[j]))
        debit = min(we, wi)
        ne.weight[p] -= T(debit)
        ni.weight[j] -= T(debit)
        impulse = Q[Q(ne.v[c][p]) + 4Q(ni.v[c][j]) for c = 1:3]
        P .+= debit .* impulse
        neutral += debit
        energy += debit * sum(abs2, impulse) / 10
    end
    step!(st, ps, h)
    record = deepcopy(H._checkpoint_state(st, ps))
    drec = electrostatic_diagnostics(st, ps).recombination
    r = drec.last
    @test map(x -> x.ids, record.events) == ids
    @test same(rng, st.recombination.rng)
    @test r.events == length(ids)
    @test (r.neutral, r.neutral_energy, r.binding_release) == (neutral, energy, neutral / 8)
    @test collect(r.neutral_momentum) == P
    close = totals(ps)
    @test iszero(start.charge) && iszero(close.charge)
    @test close.p + P == start.p
    @test close.K + r.radiation + energy == start.K + neutral / 8
    @test r.removed_kinetic == start.K - close.K
    @test r.radiation >= neutral / 8
    @test st.nextid == 40
    for (a, b) in zip(expected, ps)
        keep = findall(>(0), a.weight)
        @test (a.id[keep], a.weight[keep]) == (b.id, b.weight)
        @test map(x -> x[keep], a.x) == b.x
        @test map(v -> v[keep], a.v) == b.v
    end
    if d == 1 && shape isa CIC
        pre = electric(before)
        field = electric(expected)
        @test maximum(abs, st.inner.E[1] .- field) <= 32eps(T)
        delta = (sum(abs2, field) - sum(abs2, pre)) / 8
        @test abs(Float64(r.field_work) - delta) <= 32eps(T)
        if k == 2^20
            @test abs(delta) > 32eps(T)
            @test maximum(abs, field) > 32eps(T)
            @test norm(P) > 0 && energy > 0
            @test length(ids) == 2
        end
    end
    step!(st, ps, zero(T))
    @test same(record, H._checkpoint_state(st, ps))
    @test_throws ArgumentError step!(st, ps, T(Inf))
    @test same(record, H._checkpoint_state(st, ps))
    H._restore_checkpoint_state!(st, ps, deepcopy(record))
    @test same(record, H._checkpoint_state(st, ps))
    return length(ids)
end
@testset "Independent charged recombination closure" begin
    for T in (Float32, Float64), d = 1:3, shape in (NGP(), CIC(), TSC(), PCS())
        @testset "$T D$d $shape" begin
            n = [
                manufactured(T, d, shape, k, seed) for k in (2.0^-20, 1.0, 2.0, 4.0, 2.0^20) for
                seed = 11:15
            ]
            @test minimum(n) == 0 && maximum(n) == 2
            println((; T, d, shape, n))
            flush(stdout)
        end
    end
end
envcheck()
