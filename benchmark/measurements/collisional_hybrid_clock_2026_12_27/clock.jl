using HybridPlasmaPIC, Random
const H = HybridPlasmaPIC
function check(T)
    rng = Xoshiro(20261227)
    inputs = [2floatmin(T), T(0.1), prevfloat(one(T)), one(T), nextfloat(one(T)), T(1 / 3)]
    for _ = 1:1024
        push!(
            inputs,
            ldexp(
                T(1) + rand(rng, T),
                rand(rng, (exponent(floatmin(T))+1):(exponent(floatmax(T))-19)),
            ),
        )
    end
    for h in inputs
        t = zero(T)
        n = rand(rng, 1:10000)
        for _ = 1:n
            t += h
        end
        @assert t === H._fixed_step_replayed_time(h, n)
    end
    n = 1 << precision(T)
    h = T(1 / 8)
    @assert H._fixed_step_replayed_time(h, n) === T(n) * h
    @assert H._fixed_step_replayed_time(h, n - 1) === prevfloat(T(n) * h)
    for count in (n + 1, typemax(Int))
        try
            H._fixed_step_replayed_time(h, count)
            error("clock cannot advance")
        catch e
            e isa ArgumentError || rethrow()
        end
    end
    println((;
        T,
        histories = length(inputs),
        last = n,
        large_ns = 1e9 * (@elapsed H._fixed_step_replayed_time(h, n)),
        large_bytes = (@allocated H._fixed_step_replayed_time(h, n)),
    ))
end
check(Float32)
check(Float64)
