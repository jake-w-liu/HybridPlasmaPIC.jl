# Run "write" and "read" in separate processes, using the same directory.
include("../../../validation/48_collision_split_order/run.jl")
using SHA

const H = HybridPlasmaPIC
const POLICIES = (:coulomb_field_coulomb, :coulomb_boris_coulomb, :coulomb_joined_boris_coulomb)
const STEPS = (1 / 3, 1 / 6)
const SEED = 593

function start(split)
    input = (; _SPLIT_SETTING..., per_cell = 1024, hybrid_split = split)
    return _split_model(:hybrid, _SPLIT_RUNS.unequal, input, first(STEPS), SEED)
end

function advance!(s, ions, steps)
    for i = 1:steps
        h = STEPS[mod1(s.source_count + 1, 2)]
        _split_step!(:hybrid, s, ions, h)
    end
    return nothing
end

function digest(s, ions)
    io = IOBuffer()
    serialize(io, H._checkpoint_state(s, ions))
    return bytes2hex(sha256(take!(io)))
end

function continuation(mode, directory, policy)
    for count in (0, 1, 3)
        path = joinpath(directory, "$policy-$count")
        if mode == "write"
            st, ions = start(policy)
            advance!(st, ions, count)
            opening = digest(st, ions)
            save_checkpoint(path, st, ions)
            archive_run(path * ".archive", st, ions; rng_seed = SEED)
            advance!(st, ions, 8 - count)
            closing = digest(st, ions)
            write(path * ".sha", opening * " " * closing)
            println((; mode, policy, count, opening, closing))
        else
            expected = split(read(path * ".sha", String))
            for (kind, file, restore!) in
                ((:raw, path, load_checkpoint!), (:archive, path * ".archive", load_archive!))
                st, ions = start(policy)
                # Restore over a different live interval and an advanced RNG.
                advance!(st, ions, 2)
                restore!(st, ions, file)
                opening = digest(st, ions)
                @assert opening == first(expected)
                advance!(st, ions, 8 - count)
                closing = digest(st, ions)
                @assert closing == last(expected)
                println((; mode, kind, policy, count, opening, closing))
            end
        end
    end
end

function sample(policy, path)
    setup = @timed start(policy)
    st, ions = setup.value
    steps = @timed advance!(st, ions, 8)
    diagnostics =
        @timed (collisional_hybrid_phase(st, ions), H.collisional_hybrid_collision_work(st, ions))
    raw = @timed save_checkpoint(path, st, ions)
    archive = @timed archive_run(path * ".archive", st, ions; rng_seed = SEED)
    expected = digest(st, ions)
    fresh, particles = start(policy)
    load = @timed load_checkpoint!(fresh, particles, path)
    @assert digest(fresh, particles) == expected
    fresh, particles = start(policy)
    resume = @timed load_archive!(fresh, particles, path * ".archive")
    @assert digest(fresh, particles) == expected
    @assert st.source_count == 8
    costs = (; setup, steps, diagnostics, raw, archive, load, resume)
    return (;
        seconds = map(c -> c.time, costs),
        bytes = map(c -> c.bytes, costs),
        peak = Sys.maxrss(),
        expected,
    )
end

function profile(directory)
    path = joinpath(directory, "sample.bin")
    expected = map(p -> sample(p, path).expected, POLICIES)
    GC.gc()
    for trial = 1:9, i in circshift(collect(eachindex(POLICIES)), trial)
        policy = POLICIES[i]
        result = sample(policy, path)
        @assert result.expected == expected[i]
        println((; trial, policy, result...))
    end
end

function main(mode, directory)
    mkpath(directory)
    println((; mode, version = VERSION, threads = Threads.nthreads(), cpu = Sys.CPU_NAME))
    if mode == "cost"
        profile(directory)
    elseif mode == "legacy-read"
        # Under a checkout predating the initial half kick, verify the old
        # policies' payloads and independent continuations against the new writer.
        foreach(p -> continuation("read", directory, p), POLICIES[1:2])
    else
        mode in ("write", "read") || error("use write, read, legacy-read or cost")
        foreach(p -> continuation(mode, directory, p), POLICIES)
    end
    println((; peak = Sys.maxrss()))
end
main(ARGS...)
