# Compare the pre-change and revised package projects in separate Julia processes.
using HybridPlasmaPIC, Random, SHA, Serialization
include("../../source_restart.jl")
const H = HybridPlasmaPIC
const Q = H._exact_rational
const NEW = isdefined(H, :_sg_narrow_pair_sample)
const DELTAS = (1.0, 1 / 4, 1 / 16, 1 / 32)
const HSTEP = 2.0^-105

function example(T, delta)
    p = GyrocentreSet{T}(2; q = 1, m = 1)
    L = T(2π)
    B = sqrt(2.0)
    for (row, value) in zip(p.X, (0.125, 0.125, L / 4))
        fill!(row, T(value))
    end
    p.mu .= T(1 / 1024)
    p.vpar .= delta * sqrt(2B / 1024) - 2B
    grid = FourierGrid((3, 3, 3), (L, L, L))
    st = SlabGyrokineticPIC(
        grid,
        [p];
        B0 = 1,
        Te = 1000,
        mirror_amplitude = 1,
        mirror_y_amplitude = 1,
        pair_collision_rate = 2.0^115,
        pair_collision_law = :mirror_thermal,
        collision_rng = Xoshiro(1),
        nring = 4,
    )
    return init!(st)
end

function shell(st)
    p = only(st.owners)
    T = eltype(p.mu)
    f = H._sg_mirror_field(st.mirror, p.X[3][1], st.g.L[3], one(T))
    mean = Q(first(p.vpar))
    scale = H._scaled_positive_rational_root(T, 8f.B * Q(first(p.mu)), RoundDown) / 2
    jacobian = (Q(1), f, Q(1), f)
    return (T, jacobian, mean, scale, scale)
end

function short_trials(delta)
    params = shell(example(Float64, delta))
    _, (_, f, _, _), mean, scale, _ = params
    width = Float64((f.B + mean * f.torsion) / (scale * f.torsion))
    # Probability under the old flat-law proposal, dropping the squared-B cut.
    p = width^3 * (1 - width^2 / 5) / (1 + width)^2
    println((; delta, width, estimated_old_trials = inv(p)))
    (!NEW && delta < last(DELTAS)) && return
    draw(seed) = H._sg_jacobian_pair_sample(Xoshiro(seed), params...)
    draw(103)
    GC.gc()
    for i = 1:7
        t = @timed draw(i)
        x, split = t.value
        abs(Float64(x)) < width && 0 <= split < 1 || error("Outside shell")
        println((; delta, i, us = t.time * 1e6, t.bytes, x = Float64(x)))
    end
end

function snapshot(st)
    s = H._checkpoint_state(st, st.owners)
    cfg = Base.structdiff(s.configuration, (; next_pair_proposal = nothing))
    return (; s..., configuration = cfg)
end

function advance!(st)
    p = only(st.owners)
    before = deepcopy(p.X)
    step!(st, st.owners, HSTEP)
    p.X == before || error("Positions moved on the short step")
    st.pair.report[].relaxed_pairs == (1, 1) || error("Did not sample both halves")
    for i in eachindex(p.mu)
        f = H._sg_mirror_field(st.mirror, p.X[3][i], st.g.L[3], one(eltype(p.mu)))
        v = Q(p.vpar[i])
        a = f.torsion * v
        f.B + a > 0 && (a >= 0 || a^2 < f.squared_B) || error("B* changed sign")
    end
end

cost(t) = (ms = 1000t.time, bytes = t.bytes)

function trial(T, delta, file)
    setup = @timed example(T, delta)
    st = setup.value
    step = @timed advance!(st)
    report = @timed slab_gyrokinetic_diagnostics(st)
    raw = @timed save_checkpoint(file, st)
    archive = @timed archive_run(file * ".archive", st; rng_seed = 1)
    saved = snapshot(st)
    other = example(T, delta)
    restored = @timed load_checkpoint!(other, file)
    same(saved, snapshot(other)) || error("Raw mismatch")
    reopened = @timed load_archive!(other, file * ".archive")
    same(saved, snapshot(other)) || error("Archive mismatch")
    return (;
        setup = cost(setup),
        step = cost(step),
        diagnostics = cost(report),
        save = cost(raw),
        archive = cost(archive),
        load = cost(restored),
        reopen = cost(reopened),
    )
end

function benchmark()
    for delta in (DELTAS..., 1.0e-5)
        short_trials(delta)
    end
    mktempdir() do dir
        for delta in (NEW ? (1.0, 1 / 32, 1.0e-5) : (1.0, 1 / 32))
            file = joinpath(dir, "state")
            trial(Float64, delta, file)
            GC.gc()
            for i = 1:7
                row = trial(Float64, delta, file)
                println((; delta, i, row...))
            end
        end
    end
end

function produce(T, delta, file)
    st = example(T, delta)
    advance!(st)
    save_checkpoint(file, st)
    archive_run(file * ".archive", st; rng_seed = 1)
    saved = snapshot(st)
    report = slab_gyrokinetic_diagnostics(st)
    advance!(st)
    serialize(file * ".expected", (; saved, report, after = snapshot(st)))
    println((; T, delta, schema = saved.schema, advanced = true))
end

function check(T, delta, file, reject)
    expected = deserialize(file * ".expected")
    migrated = NEW && !haskey(deserialize(file).configuration, :next_pair_proposal)
    after = nothing
    for (reader, ext) in ((load_checkpoint!, ""), (load_archive!, ".archive"))
        st = example(T, delta)
        if reject
            before = snapshot(st)
            e = try
                reader(st, file * ext)
                nothing
            catch err
                err
            end
            e isa ArgumentError && occursin("field policy differs", e.msg) ||
                error("Expected rejection")
            same(before, snapshot(st)) || error("Mutation on rejection")
            continue
        end
        reader(st, file * ext)
        same(expected.saved, snapshot(st)) || error("Different state")
        same(expected.report, slab_gyrokinetic_diagnostics(st)) || error("Different report")
        resaved = file * ".again"
        save_checkpoint(resaved, st)
        twin = example(T, delta)
        load_checkpoint!(twin, resaved)
        for model in (st, twin)
            advance!(model)
            candidate = snapshot(model)
            if !migrated || delta == 1
                same(expected.after, candidate) || error("Different continuation")
            end
            after === nothing || same(after, candidate) || error("Different replay")
            after = candidate
        end
    end
    println((; T, delta, migrated, reject, formats = 2, legacy_next = same(after, expected.after)))
end

function main(mode, directory)
    Threads.nthreads() == 1 || error("Use one thread")
    println((; julia = VERSION, cpu = Sys.cpu_info()[1].model, revised = NEW))
    for file in ("models/slab_gyrokinetic_pairs.jl", "io/slab_gyrokinetic_checkpoint.jl")
        source = read(joinpath(dirname(pathof(H)), file), String)
        println((; file, digest = bytes2hex(sha256(replace(source, "\r\n" => "\n")))))
    end
    if mode == "cost"
        benchmark()
    else
        mode == "write" && mkdir(directory)
        for T in (Float32, Float64)
            tail = T === Float32 ? 1 / 1024 : 1.0e-5
            for delta in (1.0, 1 / 32, tail)
                file = joinpath(directory, string(T, delta))
                delta == tail && mode == "write" && !NEW && continue
                delta == tail && mode != "write" && !isfile(file) && continue
                if mode == "write"
                    produce(T, delta, file)
                elseif mode in ("read", "reject")
                    check(T, delta, file, mode == "reject")
                else
                    error("Use write, read, reject or cost")
                end
            end
        end
    end
    println((; peak_bytes = Sys.maxrss()))
end
main(ARGS...)
