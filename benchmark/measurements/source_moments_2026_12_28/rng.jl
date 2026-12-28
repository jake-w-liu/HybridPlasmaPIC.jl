include("transport.jl")
function probe_rng(target)
    s, p = model(Float64; n = Random.MT_CACHE_F ÷ 2, rng = MersenneTwister(107))
    step!(s, p, 1 / 64)
    step!(s, p, 1 / 128)
    for ps in p
        @. ps.v[1] = 2 * rem(2 - ps.x[1], 4, RoundNearest) / (1 / 64)
    end
    a = target === :phase ? s.phase_work[1] : s.inner.Ep[1]
    backup = s.transaction.rng.vals
    s.transaction.rng.vals = copyto!(a, backup)
    live = deepcopy(s.rng)
    before = deepcopy((p, s.inner.fields.B, s.inner.fields.E, s.source_time, s.source_count))
    err = try
        step!(s, p, 1 / 64)
        "no error"
    catch e
        sprint(showerror, e)
    end
    s.transaction.rng.vals = backup
    err_live = try
        H._validate_collisional_rng(s.rng)
        nothing
    catch e
        sprint(showerror, e)
    end
    delta = count(i -> !isequal(s.rng.vals[i], live.vals[i]), (live.idxF+1):length(live.vals))
    println((;
        target,
        err,
        err_live,
        delta,
        total = length(live.vals) - live.idxF,
        rng_unchanged = isequal(s.rng, live),
        s.source_count,
    ))
end
probe_rng(:phase)
probe_rng(:gather)
