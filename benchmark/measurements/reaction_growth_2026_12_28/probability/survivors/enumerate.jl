include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/begin.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function setup(T, rate, code, ew, iw, seed)
    grid = FourierGrid((4,), (one(T),))
    e, i = pair(grid, 2; speed = 0, q = T(2^-60), charge = false)
    e.id .= UInt64[11, 7]
    i.id .= UInt64[9, 8]
    e.weight .= ew
    i.weight .= iw
    x = T[iszero((code >> j) & 1) ? 1 / 8 : 7 / 8 for j = 0:3]
    e.x[1] .= x[1:2]
    i.x[1] .= x[3:4]
    ps = [e, i]
    re = (; rate, policy = :unequal_weight, rng = Xoshiro(seed), neutral_transport = :ballistic)
    st = IonizingElectrostaticPIC(
        grid,
        ps;
        neutral_inventory = 0,
        E_iz = 0,
        cross_section = 0,
        recombination = re,
        rng = Xoshiro(42),
    )
    return init!(st, ps), ps
end
function possible(T, ps, events, rate)
    e, i = ps
    ids = Dict(row.ids[1] => row.ids[2] for row in events)
    used = falses(2)
    for p = 1:2
        here = findall(j -> !used[j] && e.x[1][p] == i.x[1][j], 1:2)
        depth = Q(rate) * sum((max(Q(e.weight[p]), Q(i.weight[j])) for j in here); init = Q(0)) / 4
        # Only the intentional tiny lanes round near a midpoint. They fit
        # exactly in a few subnormal spacings, rounded ties to even.
        prob = if depth < Q(1) / 1024
            tiny = Q(nextfloat(zero(T)))
            !iszero(round(Int, depth / tiny)) ? 0.5 : 0.0
        else
            -expm1(-T(depth))
        end
        if haskey(ids, e.id[p])
            j = findfirst(==(ids[e.id[p]]), i.id)
            prob > 0 && j in here || return false
            used[j] = true
        elseif prob == 1
            return false
        end
    end
    return true
end
function examine(T)
    weights = ((one(T), one(T)), (T(0.5), T(1.5)))
    tiny = nextfloat(zero(T))
    rates = (tiny, 2tiny, 3tiny, T(80), T(2^20))
    ok = bad = 0
    for source in (tiny, T(2.75), T(2^20)), ew in weights, iw in weights, code = 0:15
        state = setup(T, source, code, ew, iw, 11 + code)
        ps = deepcopy(last(state))
        step!(state..., T(1 / 16))
        stored = deepcopy(H._checkpoint_state(state...))
        for rate in rates
            dst = setup(T, rate, code, ew, iw, 300)
            before = deepcopy(H._checkpoint_state(dst...))
            candidate = (; stored..., configuration = before.configuration)
            expect = possible(T, ps, stored.events, rate)
            result = try
                H._restore_checkpoint_state!(dst..., candidate)
                true
            catch err
                err isa ArgumentError || rethrow()
                false
            end
            if result != expect
                @show T ew iw code source rate expect result stored.events
            end
            @test result == expect
            @test same(result ? candidate : before, H._checkpoint_state(dst...))
            result ? (ok += 1) : (bad += 1)
        end
    end
    @show T ok bad
    @test ok > 0 && bad > 0 && ok + bad == 960
end
@testset "Small ballistic records and independent hazard support" begin
    foreach(examine, (Float32, Float64))
end
envcheck()
