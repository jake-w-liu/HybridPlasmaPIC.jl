# Run with one Julia, FFTW and BLAS thread. Include the continuation checks
# so a timing always carries the corresponding acceptance decisions.
include("split.jl")
using Statistics
function sample(second, shift)
    st, ps, h = varying(Float32, (3,), 14, 1, shift, :slow, 12, false, 12)
    if !iszero(second)
        step!(st, ps, h)
        h = h / Float32(second)
    end
    t = @timed advance(st, ps, h)
    r = st.last_report
    counts =
        t.value == :ok ?
        (r.newton_iterations, r.linear_iterations, r.residual_evaluations, r.backtracks) : nothing
    return (; outcome = t.value, counts, seconds = t.time, bytes = t.bytes)
end
for second in (0, 1024, 256), shift = 0:2
    for _ = 1:4
        sample(second, shift)
    end
    GC.gc()
    a = [sample(second, shift) for _ = 1:21]
    outcome = only(unique(x.outcome for x in a))
    counts = only(unique(x.counts for x in a))
    ms = 1000median(x.seconds for x in a)
    bytes = median(x.bytes for x in a)
    println((; second, shift, outcome, counts, ms, bytes, samples = a))
    flush(stdout)
end
