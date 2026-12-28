# Verify every serialized value before timing the lifecycle operations
# flagged by the first paired run. The included benchmark also advances
# every saved state once from both checkpoint formats.
@assert length(ARGS) == 8 && first(ARGS) == "replay"
include("../../ionizing_electrostatic.jl")

function services(name, directory)
    for suffix in ("", ".diagnostics", ".next")
        old, new = map(("before", "after")) do revision
            deserialize(joinpath(directory, revision, name * suffix))
        end
        @assert same(old, new)
    end
    model = build(Symbol(name))
    load_checkpoint!(model..., joinpath(directory, "before", name))
    reference = deserialize(joinpath(directory, "before", name * ".diagnostics"))
    for j = 0:31
        setup = @timed build(Symbol(name))
        cost = @timed diagnose(model...)
        @assert same(cost.value, reference)
        iszero(j) && continue
        println(
            join(
                (
                    name,
                    j,
                    1000 * setup.time,
                    1000 * setup.gctime,
                    setup.bytes,
                    1000 * cost.time,
                    1000 * cost.gctime,
                    cost.bytes,
                    Sys.maxrss(),
                ),
                '\t',
            ),
        )
    end
    flush(stdout)
end

println(
    "name\tsample\tsetup_ms\tsetup_gc_ms\tsetup_bytes\tdiag_ms\tdiag_gc_ms\tdiag_bytes\tpeak_bytes",
)
for name in ARGS[3:end]
    services(name, dirname(ARGS[2]))
end
