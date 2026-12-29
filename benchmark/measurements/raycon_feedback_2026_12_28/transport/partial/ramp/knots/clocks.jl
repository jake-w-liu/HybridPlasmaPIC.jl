using Test, HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@assert startswith(pathof(H), pwd())
@show VERSION pathof(H) Threads.nthreads()

# Use exact arithmetic on values, bisecting the interval in real time
# instead of enumerating encodings. A linear gain uses its endpoint
# trapezoid. The largest admissible duration may end on a clock tie.
function reference(t::T, h, safe) where {T}
    safe(h) && return h
    lo, hi = Q(0), Q(h)
    for _ = 1:1200
        mid = (lo + hi) / 2
        rounded = T(mid)
        if safe(rounded)
            !safe(nextfloat(rounded)) && return t + rounded > t ? rounded : min(h, eps(t))
            lo = mid
        else
            hi = mid
        end
    end
    error("Unresolved reference interval")
end

@testset "Independent duration selection" begin
    for T in (Float32, Float64), key = 0:1023
        # A mixture of exact knots, non-binary endpoints, crossing of
        # consecutive clock ticks, unscheduled doses and depleted runs.
        h = ldexp(one(T), key % 17 - 8)
        t = T(mod(71key, 501)) * h / 32
        elapsed = Q(t) + Q(h) / 2^30
        d = Q(h) * (mod(457key, 999) + 1) / 999
        goal = key % 8 == 0 ? Q(t) + Q(eps(t)) / 3 : Q(t) + d
        if t == 0 && key % 8 == 0
            goal = Q(nextfloat(zero(T)))
        end
        a, b = Q(mod(key, 5) + 1), Q(mod(13key, 11))
        integral(z) = z * (a + (a + (b - a) * z / goal)) / 2
        budget = Q(t) + Q(h) * mod(197key, 123) / 123
        limit = if key % 4 == 1
            elapsed + d
        elseif key % 4 == 2
            integral(min(budget, goal))
        elseif key % 4 == 3
            integral(Q(t))
        end
        envelope =
            key % 4 == 1 ? nothing :
            H._AntennaLinearEnvelope(Q[0, goal], Q[a, b], Q[0, integral(goal)])
        function safe(dt)
            envelope === nothing && return elapsed + Q(dt) <= limit
            limit == integral(Q(t)) && return true
            z = max(Q(t + dt), Q(t) + Q(dt))
            return z <= goal && (limit === nothing || integral(z) <= limit)
        end
        selected = H._tah_rf_step_bound((; envelope, exposure_limit = limit), t, elapsed, h)
        expected = reference(t, h, safe)
        @test selected === expected && zero(T) < selected <= h && t + selected > t
    end
end
