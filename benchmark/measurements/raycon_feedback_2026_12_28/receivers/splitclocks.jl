using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function validate_clocks()
    xoshiro = Xoshiro(226)
    total = 0
    for T in (Float32, Float64), exp = 0:6, repeat = 1:200
        tick = nextfloat(zero(T))
        first = ldexp(floatmin(T), exp)
        h = nextfloat(first, 2rand(xoshiro, 0:8))
        clock = h
        elapsed = Q(h)
        times = [(Q(clock), Q(clock))]
        exact = [(elapsed, elapsed)]
        for k = 1:4
            h = T(2rand(xoshiro, 1:160)) * tick
            if h + clock <= clock
                h = eps(clock)
            end
            clock += h
            elapsed += Q(h)
            push!(times, (Q(clock), Q(clock)))
            push!(exact, (elapsed, elapsed))
        end
        @assert H._tah_ion_rf_release_clock(
            T,
            times[1:end-1],
            elapsed,
            clock,
            true;
            material = true,
        )
        @assert H._tah_ion_rf_release_clock(
            T,
            exact[1:end-1],
            elapsed,
            clock,
            false;
            material = true,
        )
        total += 2
    end
    println("retained ", total, " exact and rounded material clock cases")
    flush(stdout)
end
validate_clocks()
