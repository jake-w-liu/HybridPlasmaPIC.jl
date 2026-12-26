# Run with the old and new package projects in separate processes. See README.md.
using HybridPlasmaPIC, Random, SHA, Serialization
include("../../source_restart.jl")
const H = HybridPlasmaPIC
const CURRENT = isdefined(H, :_sg_pair_event)
const CASES = (:cross, :heat, :coupled, :channels)
const HSTEP = 1 / 32
const POLICY = :xoshiro_refined_v1
const LEGACY = :xoshiro_single_v1

function example(name, T, rare)
    # Each list has length one. The first uniform decides the cross event.
    populations = [GyrocentreSet{T}(1; q, m) for (q, m) in ((1, 1), (-1, 0.5))]
    for (i, p) in enumerate(populations)
        p.X[1][1], p.X[2][1], p.X[3][1] = (0.125, 0.375 + i / 16, 0.5)
        p.mu[1], p.vpar[1] = i / 16, 0.25 - i / 4
    end
    collision_rng = rare ? Xoshiro(0, 1 << 62, 0, 0) : Xoshiro(197)
    rate = rare ? T(2.0^(-precision(T) - 5)) : T(64)
    pair = if name === :channels
        (; pair_collision_channels = ((; populations = (1, 2), rate),))
    else
        (; pair_collision_populations = (1, 2), pair_collision_rate = rate)
    end
    fields = if name === :cross
        (;)
    elseif name === :heat
        (; permeability = 0.5, electromagnetic_gyroaverage = :zero_larmor)
    else
        reference = (; temperatures = (1, 2), parallel_edges = (0,), moment_edges = (1,))
        (;
            permeability = 0.5,
            pair_collision_law = :coupled_ring_parallel,
            electromagnetic_free_energy = reference,
        )
    end
    g = FourierGrid((3, 3, 3), T.((3, 3, 3)))
    return init!(
        SlabGyrokineticPIC(
            g,
            populations;
            B0 = 1,
            nring = 4,
            permittivity = 1,
            collision_rng,
            fields...,
            pair...,
        ),
    )
end

function sampled(st)
    r = st.pair.report[]
    hasproperty(r, :total) && return r.total.sampled
    hasproperty(r, :sampled_pairs) && return r.sampled_pairs
    return sum(r.relaxed_pairs)
end

function record(st)
    state = H._checkpoint_state(st, st.owners)
    # Compare every value other than the new version tag. Check that separately.
    cfg = Base.structdiff(state.configuration, (; pair_draw_policy = nothing))
    return (; state..., configuration = cfg)
end

advance!(st) = step!(st, st.owners, HSTEP)

function produce(name, T, rare, path)
    st = example(name, T, rare)
    rng = copy(st.pair.rng)
    first, second = rand(rng, T), rand(rng, T)
    advance!(st)
    observed = sampled(st)
    if rare
        iszero(first) && second > 1 / 8 || error("Changed Xoshiro prefix")
        observed == !CURRENT || error("Wrong rare-event decision")
    end
    save_checkpoint(path, st)
    archive_run(path * ".archive", st; rng_seed = 197)
    saved = record(st)
    report = slab_gyrokinetic_diagnostics(st)
    advance!(st)
    serialize(path * ".expected", (; saved, report, after = record(st)))
    println((; name, T, rare, first, second, observed, schema = saved.schema))
end

function check(name, T, rare, path, reject)
    expected = deserialize(path * ".expected")
    saved = deserialize(path)
    migrated = !haskey(saved.configuration, :pair_draw_policy)
    for (read!, ext) in ((load_checkpoint!, ""), (load_archive!, ".archive"))
        st = example(name, T, rare)
        if reject
            before = record(st)
            err = try
                read!(st, path * ext)
                nothing
            catch e
                e
            end
            err isa ArgumentError && occursin("field policy differs", err.msg) ||
                error("Old reader failed to refuse new policy")
            same(before, record(st)) || error("Reader changed state on rejection")
            continue
        end
        read!(st, path * ext)
        same(expected.saved, record(st)) || error("Different restored phase")
        same(expected.report, slab_gyrokinetic_diagnostics(st)) || error("Different report")
        resaved = path * ".again"
        save_checkpoint(resaved, st)
        policy = get(deserialize(resaved).configuration, :pair_draw_policy, nothing)
        if !CURRENT
            advance!(st)
            same(expected.after, record(st)) || error("Different original continuation")
            continue
        end
        policy === (migrated ? LEGACY : POLICY) || error("Lost opening policy")
        twin = example(name, T, rare)
        load_checkpoint!(twin, resaved)
        for model in (st, twin)
            advance!(model)
            same(expected.after, record(model)) || error("Different continuation")
            H._sg_configuration(model).pair_draw_policy === POLICY || error("Old next law")
        end
    end
    println((; name, T, rare, migrated, reject, formats = 2))
end

function samples(n)
    rng = Xoshiro(197)
    p = H._sg_ring_probability(Float32, 1.0f0, Float32(2.0^-34))
    hits = 0
    for _ = 1:n
        hits += CURRENT ? H._sg_pair_event(rng, p) : rand(rng, Float32) < p
    end
    return (; n, p, expected = p * n, hits)
end

cost(t) = (ms = 1000t.time, bytes = t.bytes)

function trial(name, T, path)
    setup = @timed example(name, T, false)
    st = setup.value
    step = @timed advance!(st)
    report = @timed slab_gyrokinetic_diagnostics(st)
    raw = @timed save_checkpoint(path, st)
    archive = @timed archive_run(path * ".archive", st; rng_seed = 197)
    other = example(name, T, false)
    restored = @timed load_checkpoint!(other, path)
    same(record(st), record(other)) || error("Different raw state")
    reopened = @timed load_archive!(other, path * ".archive")
    same(record(st), record(other)) || error("Different archived state")
    return (;
        setup = cost(setup),
        step = cost(step),
        diagnostics = cost(report),
        save = cost(raw),
        archive = cost(archive),
        load = cost(restored),
        reopen = cost(reopened),
        sampled = sampled(st),
    )
end

function main(mode, directory)
    Threads.nthreads() == 1 || error("Use one Julia thread")
    println((; julia = VERSION, cpu = Sys.cpu_info()[1].model, current = CURRENT))
    for file in (
        "models/slab_gyrokinetic_pairs.jl",
        "models/slab_gyrokinetic_pic.jl",
        "models/slab_gyrokinetic_em_coupled_pairs.jl",
        "io/slab_gyrokinetic_checkpoint.jl",
    )
        path = joinpath(dirname(pathof(H)), file)
        digest = bytes2hex(sha256(replace(read(path, String), "\r\n" => "\n")))
        println((; file, digest))
    end
    if mode == "cost"
        samples(100)
        calls = @timed samples(2^27)
        println((; calls.value..., seconds = calls.time, bytes = calls.bytes))
        mktempdir() do dir
            for name in (:cross, :channels)
                file = joinpath(dir, string(name))
                trial(name, Float32, file)
                GC.gc()
                for i = 1:7
                    result = trial(name, Float32, file)
                    println((; name, i, result...))
                end
            end
        end
        println((; peak_bytes = Sys.maxrss()))
        return
    end
    if mode == "compare"
        for name in CASES, T in (Float32, Float64)
            file = string(name, T, false, ".expected")
            old = deserialize(joinpath(directory, "old", file))
            new = deserialize(joinpath(directory, "new", file))
            same(old, new) || error("Different control records for $name $T")
            println((; name, T, control = true))
        end
        return
    end
    mode in ("write", "read", "reject") || error("Use write/read/reject/cost DIR")
    mode == "write" && mkdir(directory)
    for name in CASES, T in (Float32, Float64), rare in (false, true)
        path = joinpath(directory, string(name, T, rare))
        if mode == "write"
            produce(name, T, rare, path)
        else
            check(name, T, rare, path, mode == "reject")
        end
    end
end
main(ARGS...)
