using HybridPlasmaPIC, LinearAlgebra, Test, Random
BLAS.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# Brute-force enumeration inside narrow windows around exact and rounded sums.
function independent(::Type{T}, n) where {T}
    rng = Xoshiro(134)
    admitted = refused = 0
    for k = 1:n
        emax = T === Float64 ? 1020 : 125
        p = precision(T)
        x = ldexp(T(1 + rand(rng)), rand(rng, (-emax-p+1):(emax-1)))
        x = max(x, T(64) * nextfloat(zero(T)))
        y = ldexp(x, rand(rng, (-p-1):0)) * T(1 + rand(rng))
        y = max(y, T(2) * nextfloat(zero(T)))
        a, b = rand(rng, Bool) ? (x, y) : (y, x)
        a + b > a && isfinite(a + b) || continue
        lower, upper = minmax(rand(rng, -12:12), rand(rng, -12:12))
        low, high = nextfloat(a, lower), nextfloat(a, upper)
        low > 0 && isfinite(high) || continue
        elapsed = Q(a) + Q(b)
        expected = any(lower:upper) do j
            first = nextfloat(a, j)
            second = elapsed - Q(first)
            second > 0 && Q(T(second)) == second && first + T(second) > first
        end
        answer = H._tah_ion_rf_release_pair(T, elapsed, Q(low), Q(high))
        @test expected == answer
        admitted += expected
        refused += !expected
    end
    @show T admitted refused
end
function profile(::Type{T}, n) where {T}
    rng = Xoshiro(134)
    cases = 0
    for k = 1:n
        h = T(2)^rand(rng, -20:15)
        times = sort!(unique!([zero(T), h, 4h, 6h, 7h, 9h, 13h, 16h]))
        gains = T[rand(rng, 0:5) / 4 for j in times]
        gains[4] = gains[5] = zero(T)
        env = H._tah_rf_envelope((; times, gains), T)
        for a in vcat(times, [h * T(rand(rng, 1:254) / 16) for i = 1:4])
            # Composite trapezoids with exact linear interpolation at a.
            amount = zero(Q)
            for i = 1:length(times)-1
                left, right = Q(times[i]), Q(times[i+1])
                Q(a) > left || break
                d = min(Q(a), right) - left
                f = Q(gains[i])
                e = f + (Q(gains[i+1]) - f) * d / (right - left)
                amount += d * (f + e) / 2
            end
            0 < amount < last(env.prefix) || continue
            range = H._tah_ion_rf_release_times(T, env, amount)
            @test range[1] <= Q(a) <= range[2]
            cases += 1
        end
    end
    @show T cases
end
@testset "Exact independent clocks and scheduled quadrature" begin
    for T in (Float32, Float64)
        independent(T, 2500)
        profile(T, 100)
    end
end
@show Sys.maxrss() Sys.free_memory()
