include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/begin.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function products(g::FourierGrid{D,T}, shape, area, policy) where {D,T}
    ps = pair(g, 2; speed = 0, q = T(2^-60), charge = false)
    e, i = ps
    for d = 1:D
        e.x[d] .= i.x[d] .= T(1 / 16)
    end
    e.v[1][2] = one(T)
    i.x[1][2] = T(7 / 8)
    rec =
        (rate = T(2^20), policy = :unequal_weight, rng = Xoshiro(8), neutral_transport = :ballistic)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        shape,
        neutral_inventory = 0,
        E_iz = 0,
        cross_section = area,
        recombination = rec,
        reuse_products = policy,
        rng = Xoshiro(0, 1, 0, 0),
    )
    return init!(st, ps), ps
end
function check(T, ::Val{D}, shape, policy) where {D}
    g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> one(T), D))
    h = T(1 // (4 * 4^D))
    tiny = nextfloat(zero(T)) * (policy === true ? 4^D : 1)
    sure = T(2^20)
    # In either model, sigma/V_effective = minsub * 4^D, giving minsub/4.
    @test Q(tiny) * Q(h) * (policy === true ? 1 : 4^D) == Q(nextfloat(zero(T))) / 4
    hit, miss = products(g, shape, sure, policy), products(g, shape, tiny, policy)
    for run in (hit, miss)
        step!(run..., h / 2)
        @test run[1].recombination.last.events == 1
        @test map(s -> s.id, run[2]) == [[2], [4]]
        @test run[1].nextid == 5
        step!(run..., h)
        prev = deepcopy(H._checkpoint_state(run...))
        step!(run..., zero(T))
        @test same(prev, H._checkpoint_state(run...))
        @test_throws ArgumentError step!(run..., T(Inf))
        @test same(prev, H._checkpoint_state(run...))
    end
    @test hit[1].last.events == 1 && miss[1].last.events == 0
    @test map(s -> s.id, hit[2]) == [[2, 5], [4, 6]]
    @test map(s -> s.id, miss[2]) == [[2], [4]]
    @test hit[1].nextid == 7 && miss[1].nextid == 5
    saved = H._checkpoint_state(hit...)
    before = deepcopy(H._checkpoint_state(miss...))
    stale = (; saved..., source = (; saved.source..., cross_section = tiny))
    @test_throws "birth requires a positive probability" H._restore_checkpoint_state!(
        miss...,
        stale,
    )
    @test same(before, H._checkpoint_state(miss...))
    fresh = products(g, shape, sure, policy)
    H._restore_checkpoint_state!(fresh..., saved)
    step!(hit..., h / 2)
    step!(fresh..., h / 2)
    @test same(H._checkpoint_state(hit...), H._checkpoint_state(fresh...))
    return nothing
end
@testset "A178 dimensional underflow and lifecycle controls" begin
    for T in (Float32, Float64),
        d = 1:3,
        shape in (NGP(), CIC(), TSC(), PCS()),
        policy in (true, :cell_local)

        @testset "$T $d $shape $policy" check(T, Val(d), shape, policy)
    end
end
envcheck()
