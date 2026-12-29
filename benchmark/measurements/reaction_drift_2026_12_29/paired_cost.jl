using HybridPlasmaPIC, Test, Statistics
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
module ParentDrift
using HybridPlasmaPIC
import HybridPlasmaPIC:
    _exact_rational,
    _exact_binary_scale,
    _DyadicSum,
    _IonizingESQ,
    _IONIZING_ES_STOCK_BITS,
    _ionizing_es_sum_weights,
    _ionizing_es_transport_region
file = joinpath(only(ARGS), "src/integrators/ionizing_es_cell_reservoir.jl")
code =
    "function _ionizing_es_cold_motion(" * split(
        split(read(file, String), "function _ionizing_es_cold_motion(")[2],
        "function _ionizing_es_validate_cell_reservoir(",
    )[1]
Base.include_string(@__MODULE__, code, file)
end
function measure(f, copies)
    t = @timed for i = 1:copies
        f()
    end
    (; ms = 1000t.time, bytes = t.bytes, gc_ms = 1000t.gctime)
end
function compare(n, moments, label, a::A, b::B, copies) where {A,B}
    measure(a, 4)
    measure(b, 4copies)
    GC.gc()
    p = map(1:11) do j
        if isodd(j)
            old = measure(a, 4)
            new = measure(b, 4copies)
        else
            new = measure(b, 4copies)
            old = measure(a, 4)
        end
        println((; n, moments, label, j, old, new))
        (old.ms, new.ms, old.bytes, new.bytes)
    end
    x, y, xa, ya = map(i -> getindex.(p, i), 1:4)
    ratio, paired, bytes = median(y) / median(x), median(y ./ x), minimum(ya) / minimum(xa)
    screen = copies == 2 ? min(ratio, paired) > 1.5 : max(ratio, paired) <= 1.5
    println(
        "SUMMARY ",
        (;
            n,
            moments,
            label,
            ratio,
            paired,
            bytes,
            old_ms = median(x) / 4,
            new_ms = median(y) / 4,
            old_bytes = minimum(xa) / 4,
            new_bytes = minimum(ya) / 4,
            screen,
        ),
    )
    flush(stdout)
end
function cost(n::NTuple{D,Int}, moments) where {D}
    g = FourierGrid(n, ntuple(d -> 1.0, D))
    v = ntuple(d -> d > D ? 0.0 : (isodd(d) ? 1.0 : -1.0) / n[d], 3)
    x = Q[1 + sin(j / 40)^2 for j = 1:prod(n)]
    shift = H._ionizing_es_cell_displacement(g, v, 1 // 8)
    z = H._ionizing_es_translate_cells(x, n, shift)
    y = H._ionizing_es_translate_cells(z, n, shift)
    before() = ParentDrift._ionizing_es_check_cold_mixing(
        n,
        v,
        2,
        x,
        y;
        moments,
        ParentDrift._ionizing_es_cold_motion(g, v, Q(1, 4), 0, 2)...,
    )
    after() = H._ionizing_es_check_cold_mixing(
        n,
        v,
        2,
        x,
        y;
        moments,
        H._ionizing_es_cold_motion(g, v, Q(1, 4), 0, 2)...,
    )
    @assert before() === after() === nothing
    compare(n, moments, :same, before, before, 1)
    compare(n, moments, :double, before, before, 2)
    compare(n, moments, :changed, before, after, 1)
end
for n in ((1024,), (32, 32), (8, 8, 16)), moments in (false, true)
    cost(n, moments)
end
