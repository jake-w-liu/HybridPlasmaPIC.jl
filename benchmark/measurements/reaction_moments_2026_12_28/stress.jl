using HybridPlasmaPIC, Random, LinearAlgebra, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
println("Julia ", VERSION, " threads ", Threads.nthreads(), " BLAS ", BLAS.get_num_threads())
function scaled_random(rng, T)
    low = exponent(nextfloat(zero(T)))
    high = exponent(floatmax(T))
    return ldexp(T(1) + rand(rng, T), rand(rng, low:high))
end
function stress(T)
    rng = Xoshiro(721)
    largest = zero(Q)
    minimum = one(Q)
    count = 0
    count_fast = 0
    for k = 1:3500
        v = ntuple(_ -> copysign(scaled_random(rng, T), randn(rng, T)), 3)
        mass = scaled_random(rng, T)
        kinetic = Q(mass) * sum(abs2, Q.(v)) / 2
        e = if k % 3 == 1
            T(kinetic * Q(rand(rng, T)))
        elseif k % 3 == 2
            T(kinetic * Q(eps(T)) * Q(rand(rng, T)))
        else
            scaled_random(rng, T)
        end
        (isfinite(e) && e > 0 && isfinite(mass) && mass > 0 && Q(e) < kinetic) || continue
        a = sqrt(T(2)) * sqrt(e) / sqrt(mass)
        before = Q.(v)
        after = H._ionization_primary_after(nothing, v, mass, e, a)
        actual = Q(mass) * (sum(abs2, before) - sum(abs2, Q.(after))) / 2
        ratio = actual / Q(e)
        largest = max(largest, ratio)
        minimum = min(minimum, ratio)
        @test 0 <= ratio <= 16
        @test sum(abs2, before .- Q.(after)) * Q(mass) <= 2 * actual
        count += 1
        low, high = H._ionization_energy_bounds(v, mass)
        count_fast += (low > e && isfinite(high) && isfinite(a))
    end
    println(
        T,
        " tested ",
        count,
        " eligible, ",
        count_fast,
        " regular intervals, loss/binding extrema ",
        Float64.((minimum, largest)),
    )
end
@testset "Energy and recoil at extreme exponents" begin
    stress(Float32)
    stress(Float64)
end
