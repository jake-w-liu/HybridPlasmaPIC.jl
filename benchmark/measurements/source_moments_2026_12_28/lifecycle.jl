include("transport.jl")
using SHA, Serialization
const steps = (1 / 64, 1 / 128, 1 / 64, 1 / 64, 1 / 256, 1 / 128)
function digest(st, p)
    io = IOBuffer()
    serialize(io, H._checkpoint_state(st, p))
    return bytes2hex(sha256(take!(io)))
end
function opening_failure(st, ps, h)
    before = digest(st, ps)
    old = map(p -> copy(p.v[1]), ps)
    for p in ps
        @. p.v[1] = 2 * rem(2 - p.x[1], 4, RoundNearest) / h
    end
    at_failure = digest(st, ps)
    error = try
        step!(st, ps, h)
        "no error"
    catch err
        sprint(showerror, err)
    end
    println((; st.split, st.source_count, error))
    @assert occursin("midpoint density", error)
    @assert at_failure == digest(st, ps)
    for (p, v) in zip(ps, old)
        copyto!(p.v[1], v)
    end
    @assert before == digest(st, ps)
end
function life(policy, mode)
    dir = joinpath(@__DIR__, "life")
    mkpath(dir)
    name = joinpath(dir, string(policy))
    fresh() = model(Float64, policy)
    if mode == "write"
        s, p = fresh()
        original, other = fresh()
        marks = String[digest(s, p)]
        for (j, h) in enumerate(steps)
            if j == 3
                save_checkpoint(name * ".raw", s, p)
                archive_run(name * ".archive", s, p; rng_seed = 107)
                opening_failure(s, p, h)
            end
            step!(s, p, h)
            step!(original, other, h)
            @assert digest(s, p) == digest(original, other)
            @assert s.source_count == j
            @assert H.collisional_hybrid_phase(s, p).source_closing == sum(steps[1:j])
            @assert all(isone, s.inner.fields.B[1])
            push!(marks, digest(s, p))
        end
        write(name * ".sha", join(marks, " "))
        println((; mode, policy, opening = marks[3], closing = last(marks)))
    else
        marks = split(read(name * ".sha", String))
        for (label, load!) in (("raw", load_checkpoint!), ("archive", load_archive!))
            s, p = fresh()
            for h in (1 / 32, 1 / 64, 1 / 128)
                step!(s, p, h)
            end
            load!(s, p, name * "." * label)
            @assert digest(s, p) == marks[3]
            opening_failure(s, p, steps[3])
            for j = 3:length(steps)
                step!(s, p, steps[j])
                @assert digest(s, p) == marks[j+1]
            end
            println((; mode, policy, label, opening = marks[3], closing = last(marks)))
        end
    end
    flush(stdout)
end
for policy in (:coulomb_boris_coulomb, :coulomb_joined_boris_coulomb, :coulomb_field_coulomb)
    life(policy, ARGS[1])
end
