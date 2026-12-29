include("../startup.jl")
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function fresh(T, policy, w)
    g = FourierGrid((2,), (one(T),))
    ps = [ParticleSet{1,T}(3; q = -1, m = 1), ParticleSet{1,T}(3; q = 1, m = 4)]
    for (k, p) in enumerate(ps)
        p.x[1] .= T(0.25)
        p.id .= UInt64.(3(k - 1) .+ (1:3))
        p.weight .= T[w, 1, 1]
    end
    ps[2].x[1][3] = T(0.75)
    ps[1].v[2][3] = one(T)
    # first particle pairs with first ion
    seed = first(i for i = 1:100 if begin
        r = Xoshiro(i)
        rand(r, T)
        rand(r, UInt64) < (UInt64(1) << 63)
    end)
    rec = (
        rate = T(128),
        policy = :unequal_weight,
        rng = Xoshiro(seed),
        neutral_transport = :ballistic,
    )
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        cross_section = T(128),
        E_iz = 0,
        rng = Xoshiro(4096),
        recombination = rec,
        reuse_products = policy,
    )
    return init!(st, ps), ps
end
function exercise(T, policy, w)
    run = fresh(T, policy, w)
    step!(run..., one(T))
    @assert run[1].last.events == 0
    step!(run..., one(T))
    @assert run[1].last.events == 1
    ck = H._checkpoint_state(run...)
    @assert map(e -> e.debit, ck.events) == [w, one(T)]
    @assert only(ck.product_uses).product == 1
    m = Q(prevfloat(one(T)))
    possible = m * (Q(w) + 1) >= Q(w)
    @assert possible == (w < 2^precision(T))
    damaged = deepcopy(ck)
    damaged.product_uses[1] = merge(only(ck.product_uses), (product = 2,))
    dest = fresh(T, policy, w)
    before = H._checkpoint_state(dest...)
    accepted = try
        H._restore_checkpoint_state!(dest..., damaged)
        @assert isequal(H._checkpoint_state(dest...), damaged)
        true
    catch e
        @assert e isa ArgumentError
        @assert isequal(before, H._checkpoint_state(dest...))
        @show e
        false
    end
    @show T policy w m possible accepted
    flush(stdout)
    return possible == accepted
end
hits = [
    exercise(T, policy, T(2^precision(T) - offset)) for T in (Float32, Float64),
    policy in (true, :cell_local), offset in (0, 1)
]
@show hits
@show Sys.maxrss()
@assert only(ARGS) in ("before", "current")
@assert count(!, hits) == (only(ARGS) == "before" ? 4 : 0)
