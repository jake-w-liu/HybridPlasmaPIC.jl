include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/begin.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function create(T, kind, rate; dim = 1, shape = CIC(), transport = true, winners = 1)
    n = kind in (:escape, :surplus) ? 2 : kind == :earlier ? 1 : 3
    g = FourierGrid(ntuple(_ -> 4, dim), ntuple(_ -> one(T), dim))
    h = T(1 // (4 * 4^dim))
    e, i = pair(g, n; speed = 0, q = T(2^-60), charge = false)
    for d = 1:dim
        e.x[d] .= i.x[d] .= T(1 / 8)
    end
    e.id .= reverse(e.id)
    rng = Xoshiro(0, 1, 0, 0)
    if kind in (:escape, :surplus)
        i.x[1][end] = T(7 / 8)
        if kind == :surplus
            i.weight .= T[1.5, 0.5]
        end
        for seed = 11:512
            sample = Xoshiro(seed)
            if rand(sample, T) > T(0.65) && rand(sample, T) < T(0.4)
                rng = Xoshiro(seed)
                break
            end
        end
    elseif kind == :weighted
        e.weight .= i.weight .= T[1/4, 1, 1/4]
        e.x[1][2:end] .= T(7 / 8)
    elseif kind in (:separate, :common)
        e.x[1][2:end] .= T(5 / 8)
        i.x[1][2:end] .= T[3/8, 7/8]
    elseif kind == :combined
        e.x[1][2:end] .= T(7 / 8)
    elseif kind == :earlier
    else
        error(kind)
    end
    re = (; rate, policy = :unequal_weight, rng)
    if kind == :common
        re = (; rate, weight = one(T), rng)
    elseif transport
        re = (; re..., neutral_transport = :ballistic)
    end
    ps = [e, i]
    st = IonizingElectrostaticPIC(
        g,
        ps;
        shape,
        neutral_inventory = 0,
        E_iz = 0,
        cross_section = 0,
        recombination = re,
        rng = Xoshiro(3),
    )
    init!(st, ps)
    step!(st, ps, h)
    if kind == :earlier
        step!(st, ps, 4h)
        step!(st, ps, h / 2)
    end
    return (st, ps)
end
function check(T, kind, transport, loader; verify = false)
    high = T(2^20)
    low = nextfloat(zero(T))
    target_rate, source_rate =
        kind in (:escape, :surplus) ? (high, T(4log(2) / (kind == :escape ? 1 : 1.5))) : (low, high)
    actual = create(T, kind, target_rate; transport)
    source = create(T, kind, source_rate; transport)
    old = H._checkpoint_state(source...)
    @assert length(old.events) == 1
    if kind in (:escape, :surplus)
        @assert only(old.events).ids[1] == 1
        @assert only(first(actual).recombination.events).ids[1] == 2
    elseif kind == :earlier
        @assert only(first(actual).recombination.events).step == 2 && only(old.events).step == 1
    else
        @assert iszero(first(actual).recombination.total.events)
    end
    snapshot = deepcopy(H._checkpoint_state(actual...))
    wrong = (; old..., configuration = snapshot.configuration)
    path = joinpath(TMP, "state")
    if loader === load_archive!
        archive_run(path, source...; rng_seed = 3)
        H.save_run(path, wrong, H.load_run(path).meta)
        @assert same(H.load_run(path).state, wrong)
    else
        serialize(path, wrong)
    end
    result = try
        loader(actual..., path)
        "ACCEPTED"
    catch e
        e isa ArgumentError || rethrow()
        sprint(showerror, e)
    end
    unchanged = same(snapshot, H._checkpoint_state(actual...))
    println((; T, kind, transport, loader, claimed = only(old.events).ids, result, unchanged))
    flush(stdout)
    if verify
        @assert unchanged && occursin("ArgumentError", result)
    end
end
for T in (Float32, Float64)
    valid = create(T, :combined, nextfloat(zero(T)))
    @assert first(valid).recombination.last.events == 1
    H._restore_checkpoint_state!(valid..., H._checkpoint_state(valid...))
    for loader in (load_checkpoint!, load_archive!),
        kind in (:separate, :weighted, :earlier, :escape, :surplus, :common),
        transport in (true, false)

        !transport && kind in (:earlier, :escape) && continue
        transport && kind == :common && continue
        check(T, kind, transport, loader; verify = "check" in ARGS)
    end
end
envcheck()
