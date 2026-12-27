# Run in the prior environment with "prior", then in the revised environment
# with "current". Each invocation creates its own disposable checkpoints.
using HybridPlasmaPIC, FFTW, Random, Serialization
@assert Threads.nthreads() == 1 && only(ARGS) in ("prior", "current")
FFTW.set_num_threads(1)
const PRIOR = only(ARGS) == "prior"

function particles(T)
    rows = [ParticleSet{1,T}(1; q = -1, m = 1), ParticleSet{1,T}(1; q = 1, m = 4)]
    for (k, ps) in enumerate(rows)
        ps.x[1][1] = 1 / 4
        ps.id[1] = k
        ps.weight[1] = 1
    end
    return rows
end

function coupled(T)
    rows = particles(T)
    rows[1].v[2][1] = 2
    g = FourierGrid((4,), (one(T),))
    recombination = (rate = 1, weight = 1, rng = Xoshiro(3))
    st = IonizingElectrostaticPIC(
        g,
        rows;
        recombination,
        neutral_inventory = 1,
        E_iz = 1 / 2,
        cross_section = 2^20,
        rng = Xoshiro(77),
    )
    return init!(st, rows), rows
end

function rejects(f, message)
    try
        f()
        return false
    catch err
        err isa ArgumentError && occursin(message, sprint(showerror, err)) || rethrow()
        return true
    end
end

function surviving_rows(T, file)
    st, ps = coupled(T)
    for _ = 1:2
        step!(st, ps, T(1 / 1024))
    end
    @assert ps[1].id == [1, 3] && ps[2].id == [2, 4]
    save_checkpoint(file, st, ps)
    # The recombined atom keeps 1/5 of the transverse speed. The
    # kinetic release is 1/2 v² - 5/2 (v/5)², in addition to binding.
    v = Rational{BigInt}(first(ps[1].v[2]))
    expected = 1 // 2 + 2 * v^2 / 5
    step!(st, ps, T(1 / 8))
    @assert only(ps[1].id) == 3 && st.recombination.last.radiation == expected
    s = deserialize(file)
    e = s.source.inner.species[1]
    for a in (e.x..., e.v..., e.weight, e.id, e.tag)
        reverse!(a)
    end
    bad = file * ".changed"
    serialize(bad, s)
    u, q = coupled(T)
    message = "survivors violate birth order"
    rejected = rejects(() -> load_checkpoint!(u, q, bad), message)
    @assert rejected != PRIOR && !u.busy[]
    if PRIOR
        step!(u, q, T(1 / 8))
        @assert only(q[1].id) == 1 && u.recombination.last.radiation == 1 // 2
    else
        @assert u.step == 0 && length(q[1].id) == 1
        load_checkpoint!(u, q, file)
        step!(u, q, T(1 / 8))
        @assert only(q[1].id) == 3 && u.recombination.last.radiation == expected
    end
    println((;
        T,
        rejected,
        expected,
        remaining = only(q[1].id),
        release = u.recombination.last.radiation,
    ))

    load_checkpoint!(u, q, file)
    for a in (q[1].x..., q[1].v..., q[1].weight, q[1].id, q[1].tag)
        reverse!(a)
    end
    for writer in (p -> save_checkpoint(p, u, q), p -> archive_run(p, u, q; rng_seed = 77))
        write(bad, "prior generation")
        @assert rejects(() -> writer(bad), message) != PRIOR
        PRIOR || @assert read(bad, String) == "prior generation"
    end
end

function pairs(T, n)
    g = FourierGrid((4,), (one(T),))
    return PairedEMPICStepper(
        g,
        particles(T);
        pair_rate = 0,
        pair_capacity = 4,
        pair_weight = 1,
        n_sub = n,
    )
end

function opening(T, n, file)
    st = init!(pairs(T, n))
    lower = 2n * floatmin(T)
    step!(st, lower)
    step!(st, T(1 / 8))
    @assert st.clock[1] == T(1 / 8) && st.last_birth.opening_time == lower
    save_checkpoint(file, st)
    u = pairs(T, n)
    load_checkpoint!(u, file)
    @assert u.last_birth.opening_time == lower
    s = deserialize(file)
    r = s.last_birth
    bad = file * ".changed"
    for t in (nextfloat(zero(T)), prevfloat(lower))
        report = typeof(r)(t, r.born, r.carried_energy_change, r.carried_momentum_change)
        serialize(bad, merge(s, (last_birth = report,)))
        message = "latest fast-clock transition differs"
        rejected = rejects(() -> load_checkpoint!(u, bad), message)
        @assert rejected != PRIOR && !u.busy[]
        @assert u.last_birth.opening_time == (PRIOR ? t : lower)
        println((; T, n, lower, t, rejected))
        u.last_birth = report
        @assert rejects(() -> step!(u, 0), message) != PRIOR
        @assert rejects(() -> electromagnetic_diagnostics(u), message) != PRIOR
        for writer in (p -> save_checkpoint(p, u), p -> archive_run(p, u; rng_seed = 1))
            write(bad, "prior generation")
            @assert rejects(() -> writer(bad), message) != PRIOR
            PRIOR || @assert read(bad, String) == "prior generation"
        end
        load_checkpoint!(u, file)
    end
    step!(u, T(1 / 8))
    @assert u.clock[2] == 3
end

mktempdir() do dir
    file = joinpath(dir, "checkpoint")
    for T in (Float32, Float64)
        surviving_rows(T, file)
        for n in (1, 2)
            opening(T, n, file)
        end
    end
end
