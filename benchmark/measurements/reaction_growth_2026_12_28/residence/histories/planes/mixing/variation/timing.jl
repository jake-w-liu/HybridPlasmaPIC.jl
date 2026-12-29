using HybridPlasmaPIC, Statistics, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const _ionizing_es_transport_region = H._ionizing_es_transport_region
const _exact_binary_scale = H._exact_binary_scale
const _IONIZING_ES_STOCK_BITS = H._IONIZING_ES_STOCK_BITS
const _IonizingESQ = Q
function original_check(
    shape::NTuple{D,Int},
    velocity,
    steps,
    initial,
    opening;
    moments = false,
) where {D}
    regions = _ionizing_es_transport_region(velocity, shape)
    axes_moved = count(d -> regions[d] != shape[d], 1:D)
    factor = _exact_binary_scale(steps, 1 - _IONIZING_ES_STOCK_BITS)
    global_error = moments ? factor * sum(initial) : zero(_IonizingESQ)
    seeds, saved = reshape(initial, shape), reshape(opening, shape)
    for region in CartesianIndices(regions)
        cells = ntuple(Val(D)) do d
            iszero(velocity[d]) ? (region[d]:region[d]) : (1:shape[d])
        end
        start = view(seeds, cells...)
        lo, hi = extrema(start)
        margin = moments || lo == hi ? global_error : factor * axes_moved * sum(start)
        values = view(saved, cells...)
        if moments && prod(regions) > 1
            abs(sum(values) - sum(start)) <= global_error ||
                throw(ArgumentError("cold cell transport changed a region's mass"))
        end
        low, high = extrema(values)
        lo - margin <= low && high <= hi + margin ||
            throw(ArgumentError("periodic transport cannot concentrate or dilute this cold gas"))
    end
    return nothing
end


function cost(n, uniform, moments)
    v = (1, 1, 1)
    w0 = [Q(uniform ? 1 : 1 + (j % 9)) / 8 for j = 1:prod(n)]
    w = copy(w0)
    for shift in (1 / 3, 1 / 11, 3 / 7)
        w = H._ionizing_es_translate_cells(w, n, map(k -> Q(shift * k), n))
    end
    b = () -> original_check(n, v, 3, w0, w; moments)
    a = () -> H._ionizing_es_check_cold_mixing(n, v, 3, w0, w; moments)
    @test b() === nothing && a() === nothing
    samples = map(1:21) do k
        if isodd(k)
            start = @timed b()
            stop = @timed a()
        else
            stop = @timed a()
            start = @timed b()
        end
        (start.time * 1e3, stop.time * 1e3, start.bytes, stop.bytes)
    end
    med = map(k -> median(getindex.(samples, k)), 1:4)
    println(
        "guard costs ",
        (;
            n,
            uniform,
            moments,
            before_ms = med[1],
            after_ms = med[2],
            before_bytes = med[3],
            after_bytes = med[4],
        ),
    )
end
for n in ((1024,), (32, 32), (8, 8, 16)), uniform in (false, true), moments in (false, true)
    cost(n, uniform, moments)
end
