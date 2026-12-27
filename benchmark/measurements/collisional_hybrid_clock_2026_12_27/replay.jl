# First save and advance a trajectory, then read each format in a new process.
# Use the same directory for both runs. Each model is built independently.
module Replay
include("timing.jl")
using SHA
function digest(s, P)
    io = IOBuffer()
    payload = (
        H._hybrid_field_state(s.inner.fields),
        s.inner.fields.floor_count[],
        s.inner.time[],
        s.inner.step[],
        s.inner.last_dt[],
        s.source_count,
        s.source_time,
        s.rng,
        s.phase,
        P,
    )
    serialize(io, payload)
    return bytes2hex(sha256(take!(io)))
end
function record(dir, n, h, mode)
    path = joinpath(dir, "case-$n")
    s, P = setup(n, h)
    if mode == "write"
        pulse!(s, P, 6)
        @assert s.source_time == foldl(+, fill(h, 6))
        save_checkpoint(path, s, P)
        archive_run(path * ".archive", s, P; rng_seed = 42)
        opening = digest(s, P)
        before = s.source_time
        pulse!(s, P, 1)
        closing = digest(s, P)
        @assert opening != closing
        println((; n, h, opening, closing, before, after = s.source_time))
        write(path * ".sha", opening * " " * closing)
    else
        mode == "read" || error("expected write or read")
        saved = split(read(path * ".sha", String))
        for (name, file, restore) in
            (("raw", path, load_checkpoint!), ("archive", path * ".archive", load_archive!))
            r, Q = setup(n, h)
            restore(r, Q, file)
            @assert digest(r, Q) == first(saved)
            clock = r.source_time
            rng = copy(r.rng)
            r.source_time = r.inner.time[] = nextfloat(clock)
            try
                step!(r, Q, h)
                error("invalid clock accepted")
            catch e
                e isa ArgumentError && occursin("clock differs from replay", e.msg) || rethrow()
            end
            @assert r.rng == rng && r.source_count == 6 && !r.busy[]
            r.source_time = r.inner.time[] = clock
            @assert digest(r, Q) == first(saved)
            pulse!(r, Q, 1)
            @assert digest(r, Q) == last(saved)
            println((;
                n,
                h,
                name,
                opening = first(saved),
                closing = last(saved),
                before = clock,
                after = r.source_time,
            ))
        end
    end
end
function execute()
    mode, dir = ARGS
    mkpath(dir)
    for (n, h) in ((4, 0.1), (1024, 1 / 128))
        record(dir, n, h, mode)
    end
    println((; peak = Sys.maxrss(), version = VERSION))
end
execute()
end
