# Run from the checkout root. The 1,024-cell benchmark supplies 65,536 markers of each
# species, Xoshiro seeds 1–4, masses 1 and 2 and a step of 1/256. Combine its two-weight
# electron loading and unequal recombination law with its moving ionizable gas.
using HybridPlasmaPIC, FFTW, Random, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const script = read(joinpath(pwd(), "benchmark", "ionizing_electrostatic.jl"), String)
include_string(Main, first(split(script, "function build(name)")), "benchmark_mixed_head.jl")

function build(name)
    opts = sources()
    species = particles(; unequal = true)
    g = FourierGrid((CELLS,), (1.0,))
    st = IonizingElectrostaticPIC(
        g,
        species;
        rng = Xoshiro(2),
        opts.gas...,
        recombination = opts.unequal_pairs.recombination,
    )
    init!(st, species)
    return st, species
end
diagnose(st, species) = electrostatic_diagnostics(st, species)
advance!(st, species) = step!(st, species, STEP)
include(joinpath(pwd(), "benchmark", "source_restart.jl"))
cost(t) = (ms = 1e3 * t.time, bytes = t.bytes, gc_ms = 1e3 * t.gctime)

function observe(name, folder)
    path = joinpath(folder, name)
    nstep = parse(Int, name)
    build(name)
    setup = @timed build(name)
    model = setup.value
    st, (e, i) = model
    advance!(model...)
    samples = map(_ -> cost(@timed advance!(model...)), 2:nstep)
    @assert allunique([e.id; i.id])
    @assert maximum([e.id; i.id]) < st.nextid
    @assert all(id -> id < st.nextid, e.id)
    @assert sum(Q, e.weight) == sum(Q, i.weight)
    diagnose(model...)
    report = @timed diagnose(model...)
    births = st.recombination.births
    mixed = filter(s -> length(unique(b.weight for b in births if b.step == s)) > 1, 1:nstep)
    @assert length(mixed) == nstep
    @assert length(births) == st.total.events
    @assert st.total.neutral == sum(b -> Q(b.weight), births)
    @assert st.total.binding == st.total.neutral / 8
    @assert st.recombination.total.neutral == sum(z -> Q(z.debit), st.recombination.events)
    @assert sum(Q, e.weight) == 1 + st.total.neutral - st.recombination.total.neutral
    println((;
        name,
        mixed = length(mixed),
        steps = nstep,
        births = length(births),
        removals = length(st.recombination.events),
        electron_rows = length(e.id),
        ion_rows = length(i.id),
        charge = 0,
        setup = cost(setup),
        diagnostics = cost(report),
    ))
    println((; name, samples))
    save_checkpoint(path, model...)
    load_checkpoint!(build(name)..., path)
    for k = 1:5
        fresh = build(name)
        save = @timed save_checkpoint(path, model...)
        load = @timed load_checkpoint!(fresh..., path)
        @assert same(diagnose(fresh...), report.value)
        println((;
            name,
            iteration = k,
            save = cost(save),
            load = cost(load),
            file_bytes = filesize(path),
            peak = Sys.maxrss(),
        ))
    end
    serialize(path * ".diagnostics", report.value)
    archive_run(path * ".archive", model...; rng_seed = 2)
    advance!(model...)
    save_checkpoint(path * ".next", model...)
end

op, folder = ARGS
@assert op in ("measure", "replay", "cross")
for name in ("6", "48")
    if op == "measure"
        observe(name, folder)
    elseif op == "replay"
        replay(Symbol(name), folder)
    else
        for suffix in ("", ".next", ".diagnostics")
            a, b = (
                deserialize(joinpath(folder, d, name * suffix)) for
                d in ("mixed-prior", "mixed-current")
            )
            @assert same(a, b)
        end
        println(name, " mixed-weight raw state, diagnostics and next step agreed across builds.")
    end
    flush(stdout)
end
