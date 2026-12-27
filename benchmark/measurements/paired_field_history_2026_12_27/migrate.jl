# Each run first checks the raw and archived schema 2 records. Compare
# their entire physical contents with earlier schema 1 files and exercise
# the migration on the same trajectories.
const LEGACY = popfirst!(ARGS)
@assert ARGS[1] == "replay"
include("../../empic_restart.jl")

function earlier(s)
    @assert s.schema === 2
    return merge(Base.structdiff(s, (; field_sha256 = nothing)), (schema = 1,))
end

function confirm(name)
    old = joinpath(LEGACY, name)
    new = joinpath(ARGS[2], name)
    for suffix in ("", ".next")
        @assert same(deserialize(old * suffix), earlier(deserialize(new * suffix)))
    end
    report = deserialize(old * ".diagnostics")
    @assert same(report, deserialize(new * ".diagnostics"))
    for (restore!, file) in ((load_checkpoint!, old), (load_archive!, old * ".archive"))
        run = build(Symbol(name))
        restore!(run..., file)
        state() = HybridPlasmaPIC._checkpoint_state(run...)
        @assert same(state(), deserialize(new))
        @assert same(diagnose(run...), report)
        advance!(run...)
        @assert same(state(), deserialize(new * ".next"))
    end
    println(name, " imported schema 1 checkpoint and archive, including the next step")
end

function digest_cost(name)
    st = first(build(Symbol(name)))
    fields = st.inner
    bytes = 11 * sizeof(fields.rho_np1)
    count = 1024
    key = st.field_sha256
    for sample = 0:7
        result = @timed for _ = 1:count
            @assert key === HybridPlasmaPIC._paired_empic_field_sha256(fields)
        end
        sample == 0 && continue
        row = (
            name,
            sample,
            bytes,
            1e6result.time / count,
            1e6result.gctime / count,
            result.bytes / count,
        )
        println(join(row, '\t'))
    end
end

foreach(confirm, ARGS[3:end])
println("model\tsample\tphysical_bytes\tμs\tgc_μs\tallocated_bytes")
foreach(digest_cost, ARGS[3:end])
