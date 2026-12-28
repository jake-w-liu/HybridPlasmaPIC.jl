include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/begin.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function starts(T, kind, rate; candidates = 1, seed = 3, rate0 = 2^20)
    k = kind in (:common, :partial, :ballistic) ? 0 : candidates
    h = T(1 / 16)
    grid = FourierGrid((4,), (one(T),))
    e, i = pair(grid, k + 1; speed = 0, q = T(2^-60), charge = false)
    e.x[1] .= i.x[1] .= T(1 / 8)
    if !iszero(k)
        e.v[2][end] = one(T)
        i.x[1][end] = T(7 / 8)
    end
    rr = iszero(k) ? rate : T(rate0)
    re = (rate = rr, policy = :unequal_weight, rng = Xoshiro(8))
    rrng = seed isa Integer ? Xoshiro(seed) : deepcopy(seed)
    if kind == :common
        re = (rate = rr, weight = one(T), rng = Xoshiro(8))
    elseif kind != :partial
        re = (; re..., neutral_transport = :ballistic)
    end
    src = iszero(k) ? (reuse_products = false,) : (reuse_products = kind == :hom ? true : kind,)
    if kind == :ballistic_residence
        src = (; src..., residence_budget = 16)
    end
    ps = [e, i]
    st = IonizingElectrostaticPIC(
        grid,
        ps;
        neutral_inventory = 0,
        E_iz = 0,
        cross_section = iszero(k) ? 0 : rate,
        recombination = re,
        rng = rrng,
        src...,
    )
    init!(st, ps)
    for _ = 1:(iszero(k) ? 1 : 2)
        step!(st, ps, h)
    end
    return st, ps
end
function changelaw(state, kind, rate)
    if kind in (:common, :partial, :ballistic)
        return (; state..., configuration = (; state.configuration..., rate))
    end
    return (; state..., source = (; state.source..., cross_section = rate))
end
hits(s, k) = k in (:common, :partial, :ballistic) ? s.recombination.last.events : s.last.events
function verify(T, kind, rate, other, loader)
    proper = starts(T, kind, rate)
    prior = starts(T, kind, other)
    @assert hits(first(proper), kind) != hits(first(prior), kind)
    snapshot = deepcopy(H._checkpoint_state(proper...))
    changed = changelaw(H._checkpoint_state(prior...), kind, rate)
    filename = joinpath(TMP, "file")
    if loader == load_checkpoint!
        serialize(filename, changed)
    else
        H.archive_run(filename, prior...; rng_seed = 1)
        H.save_run(filename, changed, H.load_run(filename).meta)
    end
    result = try
        loader(proper..., filename)
        "ACCEPTED"
    catch e
        sprint(showerror, e)
    end
    unchanged = same(snapshot, H._checkpoint_state(proper...))
    println((;
        T,
        kind,
        rate,
        loader,
        expected = hits(first(starts(T, kind, rate)), kind),
        claimed = hits(first(prior), kind),
        result,
        unchanged,
    ))
    flush(stdout)
    return result, unchanged
end
for T in (Float32, Float64),
    kind in (:hom, :cell_local, :ballistic_residence),
    loader in (load_checkpoint!, load_archive!)

    result, unchanged = verify(T, kind, T(2^20), nextfloat(zero(T)), loader)
    if "check" in ARGS
        @assert unchanged && occursin("ArgumentError", result)
    end
end
envcheck()
