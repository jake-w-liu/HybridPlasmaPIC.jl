# Run once under each of the two environments, in the same order as the measurements.
using FFTW, HybridPlasmaPIC, Random, Serialization
include("../../source_restart.jl")
const H = HybridPlasmaPIC

function charged(T, alternate)
    g = FourierGrid((64, 9), (T(1), T(1.5)))
    if alternate
        flags = FFTW.ESTIMATE | FFTW.NO_SIMD
        p = plan_fft!(g.cbuf; flags)
        q = plan_ifft!(g.cbuf; flags)
        g = typeof(g)(
            g.n,
            g.L,
            g.dx,
            g.midx,
            g.kfull,
            g.ik,
            g.kvec,
            p,
            q,
            g.cbuf,
            g.tbuf,
            g.abuf,
            g.sbuf,
        )
    end
    rng = Xoshiro(328)
    sets = [ParticleSet{2,T}(64; q = q / 8, m) for (q, m) in ((-1, 1), (1, 4))]
    for (a, ps) in enumerate(sets)
        ps.id .= (a - 1) * 64 .+ (1:64)
        for d = 1:2
            ps.x[d] .= g.L[d] .* rand(rng, T, 64)
        end
        ps.weight .= T(1) / 64
        ps.v[2] .= a == 1 ? 2 : 0
    end
    st = IonizingElectrostaticPIC(
        g,
        sets;
        shape = PCS(),
        neutral_inventory = 16,
        cross_section = 1,
        E_iz = 1 / 8,
        rng = Xoshiro(93),
    )
    return init!(st, sets), sets
end

function save_prior(T, file)
    r = charged(T, true)
    for h in (1 / 128, 1 / 64, 1 / 32)
        step!(r..., T(h))
    end
    println((
        T,
        policy = "NO_SIMD",
        step = r[1].step,
        events = r[1].total.events,
        last = r[1].last.events,
    ))
    save_checkpoint(file, r...)
    archive_run(file * ".archive", r...; rng_seed = 93)
end

function load_prior(T, file)
    saved = deserialize(file)
    a, b = charged(T, false), charged(T, false)
    for (r, load!, full) in ((a, load_checkpoint!, file), (b, load_archive!, file * ".archive"))
        load!(r..., full)
        @assert same(saved, H._checkpoint_state(r...))
    end
    work = H._espic_collection_fields!(a[1].inner, a[2])
    @assert isequal(saved.inner.ne, work.ne)
    delta = maximum(maximum.(abs, map(-, saved.inner.E, work.E)))
    ratio = delta / (eps(T) * maximum(maximum.(abs, work.E)))
    step!(a..., T(1 / 256))
    step!(b..., T(1 / 256))
    @assert same(H._checkpoint_state(a...), H._checkpoint_state(b...))
    println((
        T,
        policy = "default after NO_SIMD",
        delta,
        ratio,
        first_postload_step = a[1].step,
        exact_restore = true,
        next_agrees = true,
    ))
end

# Enumerate every possible subset of primaries at each earlier interval.
# Retain the ordered sequence of their weights, capped at five births.
function extend(seeds, histories)
    out = copy(histories)
    for earlier in histories
        available = vcat(seeds, earlier)
        for mask = 1:(2^length(available)-1)
            count_ones(mask) + length(earlier) <= 5 || continue
            selected = [w for (j, w) in enumerate(available) if isodd(mask >> (j - 1))]
            push!(out, vcat(earlier, selected))
        end
    end
    return out
end

function accepts(seeds, earlier, step)
    n = length(seeds)
    try
        H._ionizing_es_validate_batch(
            (; cross_section = 1.0),
            step,
            (n, n),
            (; events = 0),
            (; events = length(earlier)),
            n + length(earlier),
        )
        H._ionizing_es_previous_primaries(vcat(seeds, earlier), n, length(earlier), step)
        return true
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
end

function exhaustive()
    checked = valid = 0
    weights(n, bits) = Float64[1 + isodd(bits >> j) for j = 0:(n-1)]
    for n = 1:3, bits = 0:(2^n-1)
        seeds = weights(n, bits)
        histories = Set([Float64[]])
        for step = 1:4
            for m = 0:5, b = 0:(2^m-1)
                earlier = weights(m, b)
                expected = earlier in histories
                @assert accepts(seeds, earlier, step) == expected (seeds, earlier, step)
                checked += 1
                valid += expected
            end
            step < 4 && (histories = extend(seeds, histories))
        end
    end
    println((; checked, valid, invalid = checked - valid))
end

# Isolate the additional private field solve on each measured checkpoint.
# The benchmark uses a one-dimensional CIC grid for all 18 workloads.
function field_cost(name, record)
    phase = haskey(record, :source) ? record.source : record
    saved = (haskey(phase, :ionization) ? phase.ionization : phase).inner
    species = H._checkpoint_populations(saved.species, Val(1), Float64)
    es = ElectrostaticPIC(FourierGrid(saved.ncell, saved.L), species)
    H._ionizing_es_replay_fields(saved, es)
    samples = [(@timed H._ionizing_es_replay_fields(saved, es)) for _ = 1:9]
    ms = 1e3 * sort!([s.time for s in samples])[5]
    bytes = minimum(s.bytes for s in samples)
    println((; name, field_median_ms = ms, field_min_bytes = bytes))
end

mode, directory = ARGS
@assert mode in ("prior", "current")
for T in (Float32, Float64)
    file = joinpath(directory, "advanced-" * string(T))
    mode == "prior" ? save_prior(T, file) : load_prior(T, file)
end
if mode == "current"
    exhaustive()
    names = filter(name -> !occursin('.', name), readdir(joinpath(directory, "prior")))
    @assert length(names) == 18
    for name in names
        for suffix in ("", ".next", ".diagnostics")
            old, new = (
                deserialize(joinpath(directory, dir, name * suffix)) for
                dir in ("prior", "current")
            )
            @assert same(old, new) (name, suffix)
            isempty(suffix) && field_cost(name, new)
        end
        println(name, " matched all saved values, diagnostics and next step across builds")
    end
end
