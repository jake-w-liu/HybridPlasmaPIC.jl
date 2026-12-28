# All setups and diagnostics, plus the three flagged raw restores.
@assert length(ARGS) == 21
candidate = popfirst!(ARGS)
include("../../ionizing_electrostatic.jl")

function repeat_services(name, folder)
    path = joinpath(folder, name)
    for suffix in ("", ".diagnostics", ".next")
        @assert same(deserialize(path * suffix), deserialize(joinpath(candidate, name * suffix)))
    end
    model = build(Symbol(name))
    load_checkpoint!(model..., path)
    ref = deserialize(path * ".diagnostics")
    for j = 0:31
        setup = @timed build(Symbol(name))
        diagnostic = @timed diagnose(model...)
        @assert same(diagnostic.value, ref)
        for (op, t) in (("setup", setup), ("diag", diagnostic))
            j > 0 && report_cost(name, op, j, t)
        end
        if name in ("cells", "elastic", "warm_cells")
            loaded = @timed load_checkpoint!(setup.value..., path)
            @assert same(diagnose(setup.value...), ref)
            j > 0 && report_cost(name, "load", j, loaded)
        end
    end
    flush(stdout)
end

function report_cost(name, op, j, cost)
    println(
        join((name, op, j, 1000 * cost.time, 1000 * cost.gctime, cost.bytes, Sys.maxrss()), '\t'),
    )
end

println("name\top\tsample\tms\tgc_ms\tbytes\tpeak")
for name in ARGS[3:end]
    repeat_services(name, ARGS[2])
end
