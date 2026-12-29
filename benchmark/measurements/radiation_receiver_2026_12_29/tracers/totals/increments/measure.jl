using Test, HybridPlasmaPIC, LinearAlgebra, Serialization, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    HybridPlasmaPIC,
) Sys.cpu_info()[1].model
include(joinpath(pwd(), "test", "models", "support", "radiating_empic.jl"))
include(joinpath(pwd(), "benchmark", "source_restart.jl"))
const DELTA = 1 / 512
const CAP = Q(1) / 4096
const FRAC = Q(3) / 4
const POWER = Q(1) / 1024
const FLAG = ARGS[1]
const BEFORE = joinpath(ARGS[2], "baseline")
const HERE = mkpath(joinpath(ARGS[2], FLAG))
function build(name)
    options = name === :pulse ? (; species_dt = [2DELTA, 0], event_budget = 16) : (;)
    return beam(
        options;
        receiver = (
            capacity = CAP,
            fraction = FRAC,
            cooling_power = (name === :sealed ? 0 : POWER),
        ),
    )
end
advance!(st, ps) = step!(st, ps, DELTA)
diagnose(st, ps) = electromagnetic_diagnostics(st, ps)
function cost(a)
    med(q) = sort!(collect(q))[cld(length(a), 2)]
    return (
        med(t.time * 1e6 for t in a),
        med(t.bytes for t in a),
        med(Base.gc_alloc_count(t.gcstats) for t in a),
        max((t.compile_time + t.recompile_time for t in a)...),
    )
end
function bench(f)
    f()
    GC.gc()
    vals = [@timed f() for _ = 1:21]
    return cost(vals)
end
function check_other(name, old, record, diag, next)
    for (reader, file) in ((load_checkpoint!, old), (load_archive!, old * ".ar"))
        dest = build(name)
        reader(dest..., file)
        @assert same(record, H._checkpoint_state(dest...))
        @assert same(diag, diagnose(dest...))
        advance!(dest...)
        @assert same(next, H._checkpoint_state(dest...))
    end
end
function check(name, nmax)
    warm = build(name)
    for _ = 1:3
        advance!(warm...)
    end
    diagnose(warm...)
    radiation_ledger(first(warm))
    path = joinpath(HERE, string(name))
    save_checkpoint(path, warm...)
    archive_run(path * ".ar", warm...; rng_seed = 1)
    check_other(
        name,
        path,
        deepcopy(H._checkpoint_state(warm...)),
        diagnose(warm...),
        begin
            advance!(warm...)
            H._checkpoint_state(warm...)
        end,
    )
    st, ps = build(name)
    U = zero(Q)
    E = zero(Q)
    R = zero(Q)
    mom = ntuple(_ -> zero(Q), 3)
    partial = 0
    GC.gc()
    beats = NamedTuple[]
    for i = 1:nmax
        tick = @timed advance!(st, ps)
        push!(beats, tick)
        length(beats) > 21 && popfirst!(beats)
        kick = st.ledger.last
        cool = min(U, (name === :sealed ? 0 : POWER * Q(DELTA)))
        heat = min(CAP - U + cool, FRAC * kick.energy)
        U = U - cool + heat
        E += heat
        R += cool
        f = iszero(heat) ? zero(Q) : heat / kick.energy
        impulse = map(j -> f * j, kick.momentum)
        mom = mom .+ impulse
        partial += 0 < f < FRAC
        if i in (32, 512, 2048, 4096, 4097, nmax)
            diag = diagnose(st, ps)
            sink = diag.radiation
            rec = sink.receiver
            @assert same(sink, radiation_ledger(st))
            @assert same(sink, radiation_ledger(st) do snap
                snap.radiation
            end)
            @assert rec.stored_energy == U
            @assert rec.last.released == cool &&
                    rec.last.absorbed.energy == heat &&
                    rec.last.absorbed.momentum == impulse
            @assert rec.total.released == R &&
                    rec.total.absorbed.energy == E &&
                    rec.total.absorbed.momentum == mom
            @assert rec.total.absorbed.momentum .+ rec.total.escaped.momentum == sink.total.momentum
            @assert rec.last.absorbed.momentum .+ rec.last.escaped.momentum == kick.momentum
            @assert rec.last.absorbed.energy + rec.last.escaped.energy == kick.energy
            @assert U + R + rec.total.escaped.energy == sink.total.energy
            @assert iszero(diag.net_charge)
            d = map(denominator, mom)
            bits = map(x -> ndigits(x; base = 2), d)
            h = st.receiver_history
            sz = Base.summarysize(h)
            reduced = Base.summarysize((h.before, rec.last.absorbed, rec.last.released))
            println((;
                name,
                i,
                partial,
                bits,
                eq = d[1] == d[2],
                ratbits = ndigits(numerator(d[1] // d[2]); base = 2),
                sz,
                reduced,
                peak = Sys.maxrss(),
            ))
            diagt = bench(() -> diagnose(st, ps))
            ledgt = bench(() -> radiation_ledger(st))
            validt = bench(() -> H._validate_radiating_empic_boundary(st))
            println(
                "BENCH ",
                name,
                ' ',
                i,
                " step ",
                join(cost(beats), ' '),
                " diag ",
                join(diagt, ' '),
                " ledger ",
                join(ledgt, ' '),
                " validate ",
                join(validt, ' '),
            )
            key = string(name, "_", i)
            file = joinpath(HERE, key)
            save = @timed save_checkpoint(file, st, ps)
            arc = @timed archive_run(file * ".ar", st, ps; rng_seed = 1)
            copy = build(name)
            raw = @timed load_checkpoint!(copy..., file)
            record = H._checkpoint_state(st, ps)
            @assert same(record, H._checkpoint_state(copy...))
            @assert same(record, deserialize(file))
            recraw = @timed load_archive!(copy..., file * ".ar")
            @assert same(record, H._checkpoint_state(copy...))
            @assert same(diag, diagnose(copy...))
            advance!(copy...)
            next = H._checkpoint_state(copy...)
            println(
                "WALL ",
                name,
                ' ',
                i,
                " file ",
                filesize(file),
                ' ',
                filesize(file * ".ar"),
                " allocations ",
                join(map(t -> t.bytes, (save, arc, raw, recraw)), ' '),
                " ms ",
                join(map(t -> t.time * 1000, (save, arc, raw, recraw)), ' '),
            )
            if FLAG == "baseline"
                serialize(file * ".diag", diag)
                serialize(file * ".next", next)
            else
                old = joinpath(BEFORE, key)
                @assert same(record, deserialize(old))
                @assert same(diag, deserialize(old * ".diag"))
                @assert same(next, deserialize(old * ".next"))
                check_other(name, old, record, diag, next)
                println(
                    "EQUAL ",
                    key,
                    " baseline every leaf, diagnostics, raw and archive continued",
                )
            end
            flush(stdout)
        end
    end
end
check(:cool, 4096)
check(:sealed, 512)
check(:pulse, 2048)
