# From the root of either checkout, use the same two local input directories.
@assert length(ARGS) == 2
candidate, parent_dir = ARGS
empty!(ARGS)
append!(ARGS, ["replay", parent_dir, "equal_pairs", "unequal_pairs", "gas"])
include(joinpath(pwd(), "benchmark/ionizing_electrostatic.jl"))

function report(name, stage, i, r)
    println(join((name, stage, i, 1e3 * r.time, 1e3 * r.gctime, r.bytes, Sys.maxrss()), '\t'))
end
function compare_services(name, out)
    previous = joinpath(parent_dir, name)
    expected = deserialize(previous)
    reference = deserialize(previous * ".diagnostics")
    for suffix in ("", ".diagnostics", ".next")
        @assert same(
            deserialize(previous * suffix),
            deserialize(joinpath(candidate, name * suffix)),
        )
    end
    model = build(Symbol(name))
    load_checkpoint!(model..., previous)
    path = joinpath(out, name)
    for i = 0:31
        setup = @timed build(Symbol(name))
        diag = @timed diagnose(model...)
        @assert same(diag.value, reference)
        save = @timed save_checkpoint(path, model...)
        load = @timed load_checkpoint!(setup.value..., previous)
        @assert same(deserialize(path), expected)
        @assert same(diagnose(setup.value...), reference)
        for (stage, r) in (("setup", setup), ("diag", diag), ("save", save), ("load", load))
            i > 0 && report(name, stage, i, r)
        end
        flush(stdout)
    end
end
println("name\tstage\ti\tms\tgc_ms\tbytes\tpeak")
mktempdir() do d
    for name in ARGS[3:end]
        compare_services(name, d)
    end
end
