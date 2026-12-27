# Invoke with the parent output directory followed by the ordinary
# "replay" arguments of empic_restart.jl for the repaired run.
const PARENT = popfirst!(ARGS)
@assert first(ARGS) == "replay"
include("../../empic_restart.jl")

function compare_fields(name, step, old, new)
    println((; name, step, identical = same(old, new)))
    for role in (:E, :B, :J, :rho_n, :rho_np1)
        a, b = getproperty(old.inner.fields, role), getproperty(new.inner.fields, role)
        isequal(a, b) && continue
        delta = if a isa Tuple
            maximum(maximum(abs, x .- y) for (x, y) in zip(a, b))
        else
            maximum(abs, a .- b)
        end
        println((; name, step, role, delta))
    end
end

function compare_restart(name)
    parent = joinpath(PARENT, name)
    candidate = joinpath(ARGS[2], name)
    saved = deserialize(parent)
    previous = deserialize(parent * ".next")
    compare_fields(name, 6, saved, deserialize(candidate))
    compare_fields(name, 7, previous, deserialize(candidate * ".next"))
    report = deserialize(parent * ".diagnostics")
    println((; name, diagnostics_identical = same(report, deserialize(candidate * ".diagnostics"))))
    next = nothing
    for (load!, path) in ((load_checkpoint!, parent), (load_archive!, parent * ".archive"))
        run = build(Symbol(name))
        load!(run..., path)
        @assert same(saved, HybridPlasmaPIC._checkpoint_state(run...))
        @assert same(report, diagnose(run...))
        advance!(run...)
        after = HybridPlasmaPIC._checkpoint_state(run...)
        if next === nothing
            compare_fields(name, :resumed, previous, after)
            next = after
        else
            @assert same(next, after)
        end
    end
    println(name, " imported both original files and reproduced the same continuation")
end

foreach(compare_restart, ARGS[3:end])
