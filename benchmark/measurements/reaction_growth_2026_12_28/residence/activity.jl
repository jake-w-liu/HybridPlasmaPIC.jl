using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
function active(T, budget, kind)
    g = FourierGrid((4,), (one(T),))
    ps = [
        ParticleSet{1,T}(
            sign == 1 && kind == :partial ? 3 : 2;
            q = sign * 2.0^-60,
            m = sign < 0 ? 1 : 4,
        ) for sign in (-1, 1)
    ]
    ps[2].id .+= 2
    for p in ps
        p.weight .= 1
        p.x[1][1] = 5 / 8
        p.v[1][1] = 1
    end
    e, i = ps
    if kind in (:exhausted, :partial)
        e.x[1][2] = 7 / 8
        i.x[1][2] = 3 / 8
        i.v[1][2] = 1 / 2
        if kind == :partial
            e.weight[2] = 2
            i.x[1][3] = 3 / 8
        end
    else
        e.x[1][2] = 3 / 8
        e.v[2][2] = 1
        i.x[1][2] = 7 / 8
    end
    section = if kind in (:zeros, :table)
        (energy = (0, 1), cross_section = (0, kind == :zeros ? 0 : 1), above_table = :zero)
    elseif kind == :spent
        2^20
    else
        1 / 1024
    end
    recombination =
        (rate = 2^20, policy = :unequal_weight, rng = Xoshiro(8), neutral_transport = :ballistic)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        E_iz = kind == :spent ? 1 / 8 : 4,
        cross_section = section,
        rng = Xoshiro(3),
        recombination,
        reuse_products = :ballistic_residence,
        residence_budget = budget,
    )
    return init!(st, ps), ps
end
test_snap(run) = deepcopy(H._checkpoint_state(run...))
function test_case(T, kind, cap, steps, valid)
    reference = active(T, 16, kind)
    limited = active(T, cap, kind)
    failed = false
    for h in steps
        step!(reference..., h)
        if !failed
            saved = test_snap(limited)
            try
                step!(limited..., h)
            catch ex
                @test ex isa ArgumentError &&
                      occursin("segment budget exhausted", sprint(showerror, ex))
                @test isequal(test_snap(limited), saved)
                failed = true
            end
        end
    end
    @test failed != valid
    state = test_snap(reference)
    kind == :exhausted && @test isempty(state.source.inner.species[1].id)
    kind == :partial && @test length(state.source.inner.species[1].id) == 1
    kind == :spent &&
        @test state.source.total.events == 1 && iszero(first(reference).product_stock.available[1])
    item = (; state..., residence_budget = cap)
    target = active(T, cap, kind)
    before = test_snap(target)
    if valid
        H._restore_checkpoint_state!(target..., item)
        @test isequal(test_snap(target), test_snap(limited))
    else
        @test_throws "segment budget exhausted" H._restore_checkpoint_state!(target..., item)
        @test isequal(test_snap(target), before)
    end
    println((; T, kind, cap, steps, valid, failed))
end
@testset "Budget activation, depletion and final recombination" begin
    for T in (Float32, Float64)
        test_case(T, :exhausted, 1, (1 / 2, 1 / 2, 1), true)
        test_case(T, :partial, 1, (1 / 2, 1 / 2), false)
        test_case(T, :partial, 3, (1 / 2, 1 / 2), true)
        test_case(T, :spent, 2, (1 / 2, 1 / 4, 1 / 2), true)
        test_case(T, :spent, 1, (1 / 2, 1 / 4, 1 / 2), false)
        test_case(T, :zeros, 1, (1 / 2, 1 / 2, 1), true)
        test_case(T, :table, 1, (1 / 2, 1 / 2), false)
    end
end
