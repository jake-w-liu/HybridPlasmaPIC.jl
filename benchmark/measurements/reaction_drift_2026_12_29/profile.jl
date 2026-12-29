using HybridPlasmaPIC, Test, Statistics
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function controls(n::NTuple{D,Int}, moments::Bool) where {D}
    g = FourierGrid(n, ntuple(d -> 1.0, D))
    v = ntuple(d -> d > D ? 0.0 : (isodd(d) ? 1.0 : -1.0) / n[d], 3)
    x = Q[1 + sin(j / 40)^2 for j = 1:prod(n)]
    fraction = 1 // 8
    shift = H._ionizing_es_cell_displacement(g, v, fraction)
    z = H._ionizing_es_translate_cells(x, n, shift)
    y = H._ionizing_es_translate_cells(z, n, shift)
    run(a, b) = H._ionizing_es_check_cold_mixing(
        n,
        v,
        2,
        a,
        b;
        moments,
        H._ionizing_es_cold_motion(g, v, Q(1, 4), 0, 2)...,
    )
    @assert run(x, y) === nothing
    @assert sum(x) == H._ionizing_es_sum_weights(x)
    probes = (
        (:baseline, () -> run(x, y)),
        (:sum, () -> sum(x)),
        (:dyadic, () -> H._ionizing_es_sum_weights(x)),
        (:extrema, () -> extrema(x)),
    )
    for (label, f) in probes
        f()
        GC.gc()
        records = map(1:15) do _
            t = @timed f()
            (; ms = 1e3t.time, bytes = t.bytes)
        end
        println((;
            n,
            moments,
            label,
            med_ms = median(getfield.(records, :ms)),
            min_bytes = minimum(getfield.(records, :bytes)),
            records,
        ))
    end
    flush(stdout)
end
for n in ((1024,), (32, 32), (8, 8, 16)), moments in (false, true)
    controls(n, moments)
end
