using HybridPlasmaPIC, Random, Serialization, FFTW
@assert Threads.nthreads() == 1 && only(ARGS) in ("prior", "current")
FFTW.set_num_threads(1)
const PRIOR = only(ARGS) == "prior"
const GRID = FourierGrid((4,), (1.0,))

function stream(rng, word)
    return Xoshiro(rng.s0, rng.s1, rng.s2, rng.s3, word)
end

function single(ion, rec, partial; area = 2)
    rows = [ParticleSet{1,Float64}(1; q = -1, m = 1), ParticleSet{1,Float64}(1; q = 1, m = 4)]
    for (k, ps) in enumerate(rows)
        ps.x[1][1] = 1 / 8
        ps.id[1] = k
        ps.weight[1] = 1
    end
    rows[1].v[2][1] = 2
    law =
        partial ? (rate = 1, policy = :unequal_weight, rng = rec) :
        (rate = 1, weight = 1, rng = rec)
    st = IonizingElectrostaticPIC(
        GRID,
        rows;
        rng = ion,
        recombination = law,
        neutral_inventory = 1,
        E_iz = 1 / 2,
        cross_section = area,
    )
    return init!(st, rows), rows
end

function observed(partial, duplicate)
    accepted = births = matched = 0
    count = 256
    for k = 1:count
        ion = Xoshiro(k)
        rec = duplicate ? stream(ion, ~ion.s4) : stream(Xoshiro(1000 + k), ion.s4)
        matched += rand(copy(ion)) == rand(copy(rec))
        run = try
            single(ion, rec, partial)
        catch err
            err isa ArgumentError && duplicate && !PRIOR || rethrow()
            continue
        end
        accepted += 1
        step!(run..., 1 / 8)
        births += run[1].last.events
    end
    p = -expm1(-0.5)
    q = p * (1 - p)
    z = (births - count * q) / sqrt(count * q * (1 - q))
    println((;
        partial,
        duplicate,
        accepted,
        matched,
        births,
        expected = count * q,
        z = accepted == count ? z : nothing,
    ))
    if duplicate
        @assert matched == count && accepted == (PRIOR ? count : 0) && births == 0
    else
        @assert matched == 0 && accepted == count && abs(z) <= 4.5
    end
end

function refused(f)
    try
        f()
        return false
    catch err
        err isa ArgumentError && occursin("RNG", sprint(showerror, err)) || rethrow()
        return true
    end
end

function continuation(partial, file)
    base = Xoshiro(1)
    run = single(base, stream(Xoshiro(1001), base.s4), partial)
    save_checkpoint(file, run...)
    s = deserialize(file)
    serialize(file, merge(s, (rng = stream(s.source.rng, ~s.source.rng.s4),)))
    rejected_restore = refused(() -> load_checkpoint!(run..., file))
    @assert rejected_restore != PRIOR

    # The recombination draw advances exactly once. Ionization is disabled.
    lagging = Xoshiro(1)
    leading = copy(lagging)
    rand(leading)
    advanced = single(leading, lagging, partial; area = 0)
    st = first(advanced)
    rejected_step = refused(() -> step!(advanced..., 1 / 8))
    @assert rejected_step != PRIOR
    if rejected_step
        @assert st.rng == leading && st.recombination.rng == lagging
        @assert !st.busy[] && st.step == 0 && st.time == 0 && st.nextid == 3
    else
        @assert st.rng == st.recombination.rng
    end
    println((; partial, rejected_restore, rejected_step))
end

mktempdir() do dir
    for partial in (false, true)
        observed(partial, false)
        observed(partial, true)
        continuation(partial, joinpath(dir, "state"))
    end
end
