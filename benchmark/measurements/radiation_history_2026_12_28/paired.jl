using Test, HybridPlasmaPIC, LinearAlgebra, Serialization, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(HybridPlasmaPIC)
include(joinpath(pkgdir(HybridPlasmaPIC), "test", "models", "support", "radiating_empic.jl"))
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "source_restart.jl"))
const DELTA = 1 / 512
const LIMIT = 1 // 4096
const FRAC = 3 // 4
const POWER = 1 // 1024
@assert length(ARGS) == 2 && first(ARGS) in ("before", "candidate")
const LEGACY = first(ARGS) == "before"
const HERE = joinpath(ARGS[2], ARGS[1])
const BEFORE = joinpath(ARGS[2], "before")
build(name) = beam(;
    receiver = (capacity = LIMIT, fraction = FRAC, cooling_power = (name === :cool ? POWER : 0)),
)
advance!(st, ps) = step!(st, ps, DELTA)
diagnose(st, ps) = electromagnetic_diagnostics(st, ps)
cost(t) = (
    allocations = Base.gc_alloc_count(t.gcstats),
    bytes = t.bytes,
    ms = 1000t.time,
    compile_ms = 1000 * (t.compile_time + t.recompile_time),
)
function testpair(name)
    warm = build(name)
    advance!(warm...)
    advance!(warm...)
    diagnose(warm...)
    path = joinpath(HERE, string(name))
    archive = path * ".archive"
    save_checkpoint(path, warm...)
    archive_run(archive, warm...; rng_seed = 0)
    load_checkpoint!(build(name)..., path)
    load_archive!(build(name)..., archive)
    init = @timed build(name)
    st, ps = init.value
    println((; name, init = cost(init)))
    U = zero(Q)
    mom = (U, U, U)
    seen = 0
    for i = 1:512
        step = @timed advance!(st, ps)
        kick = st.ledger.last
        aftercool = max(zero(Q), U - (name === :cool ? Q(POWER) * Q(DELTA) : zero(Q)))
        U = min(Q(LIMIT), aftercool + Q(FRAC) * kick.energy)
        share = iszero(kick.energy) ? zero(Q) : (U - aftercool) / kick.energy
        mom = map((u, p) -> u + p * share, mom, kick.momentum)
        seen += 0 < share < FRAC
        if i in (16, 64, 128, 256, 512)
            diag = @timed diagnose(st, ps)
            d = diag.value
            s = d.radiation
            t = s.receiver.total
            @assert s.receiver.stored_energy == U
            @assert t.absorbed.momentum == mom
            @assert U + t.released + t.escaped.energy == s.total.energy
            @assert t.absorbed.momentum .+ t.escaped.momentum == s.total.momentum
            @assert iszero(d.net_charge)
            save = @timed save_checkpoint(path, st, ps)
            arc = @timed archive_run(archive, st, ps; rng_seed = 0)
            other = build(name)
            load = @timed load_checkpoint!(other..., path)
            @assert same(H._checkpoint_state(other...), H._checkpoint_state(st, ps))
            restore = @timed load_archive!(other..., archive)
            @assert same(H._checkpoint_state(other...), H._checkpoint_state(st, ps))
            println((;
                name,
                i,
                seen,
                bits = ndigits(denominator(mom[1]); base = 2),
                history = Base.summarysize(st.receiver_history),
                raw_bytes = filesize(path),
                archive_bytes = filesize(archive),
                peak = Sys.maxrss(),
            ))
            println((;
                step = cost(step),
                diagnostic = cost(diag),
                save = cost(save),
                archive = cost(arc),
                load = cost(load),
                restore = cost(restore),
            ))
            i == 512 && serialize(path * ".diagnostics", d)
            flush(stdout)
        end
    end
    advance!(st, ps)
    save_checkpoint(path * ".next", st, ps)
    if !LEGACY
        replay(name, BEFORE)
        for ext in ("", ".next", ".diagnostics")
            @assert same(deserialize(path * ext), deserialize(joinpath(BEFORE, string(name)) * ext))
        end
        println(
            name,
            " baseline and candidate match on the 512-step state, diagnostics and the next step",
        )
    end
end
mkpath(HERE)
for name in (:cool, :sealed)
    testpair(name)
end
