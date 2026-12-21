module ColdChecks
using HybridPlasmaPIC, Test, Random
import ..Oracle
using ..Oracle: Q, oracle_log, oracle_integral
const H = HybridPlasmaPIC
const O = Oracle
@testset "Independent rational logarithm enclosures" begin
    unit = BigInt(1) << 80
    for base in BigInt.([2:64; 2^40 - 1; 2^40 + 1])
        lo, hi = H._scaled_log_bounds(base, 80)
        reflo, refhi = oracle_log(Q(base); bits = 160)
        @test lo // unit <= reflo <= refhi <= hi // unit
        @test hi == lo + 1
        # The lower bound is the floor wherever the oracle settles it.
        settled = floor(BigInt, reflo * unit)
        settled == floor(BigInt, refhi * unit) && @test lo == settled
    end
    @test H._scaled_log_bounds(1, 80) == (0, 0)
    # Bases wider than the requested bound, and signed terms over unequal denominators.
    wide = big(3)^200
    lo, hi = H._scaled_log_bounds(wide, 80)
    reflo, refhi = 200 .* oracle_log(Q(3); bits = 160)
    @test lo // unit <= reflo <= refhi <= hi // unit && hi == lo + 1
    terms = Dict(BigInt(2) => Q(-5, 3), BigInt(3) => Q(7, 8), wide => Q(1, 5))
    lower, upper = H._isothermal_log_bounds(terms, 80)
    two, three = oracle_log(Q(2); bits = 160), oracle_log(Q(3); bits = 160)
    scale = Q(7, 8) + 40
    @test lower <= scale * three[1] - Q(5, 3) * two[2]
    @test scale * three[2] - Q(5, 3) * two[1] <= upper
    @test upper - lower == sum(abs, values(terms)) // (unit << 8)
    # Each bound is exactly the sum of each coefficient times its outer logarithm bound,
    # and signed items with negated coefficients give the same sums.
    outer(b, c, k) = c * H._scaled_log_bounds(b, 88)[(c > 0) == (k == 1) ? 1 : 2]
    sums = ntuple(k -> sum(p -> outer(p.first, p.second, k), terms), 2)
    @test (lower, upper) == sums .// (unit << 8)
    none = zero(Q)
    @test H._isothermal_signed_log_bounds([(b, none, -c) for (b, c) in terms], 80, nothing) ==
          (lower, upper)
    # Paired coefficients enclose their difference, and equal ones cancel exactly.
    pairs = [(b, c + Q(1, 7), Q(1, 7)) for (b, c) in terms]
    @test H._isothermal_signed_log_bounds(pairs, 80, nothing) == (lower, upper)
    equal = [(b, c, c) for (b, c) in terms]
    unused = Dict{UInt64,NTuple{2,BigInt}}()
    @test H._isothermal_signed_log_bounds(equal, 80, unused) == (0, 0) && isempty(unused)
    # Kept bounds of the bases that fit 64 bits give the same enclosure again.
    logs = Dict{UInt64,NTuple{2,BigInt}}()
    @test H._isothermal_log_bounds(terms, 80, logs) == (lower, upper)
    @test sort!(collect(keys(logs))) == [2, 3]
    @test H._isothermal_log_bounds(terms, 80, logs) == (lower, upper)
    @test_throws ArgumentError H._scaled_log_bounds(2, 0)
    @test_throws ArgumentError H._scaled_log_bounds(0, 80)
end

@testset "Isothermal exact zero and logarithm-map contract" begin
    for T in (Float32, Float64), C in (Float32, Float64)
        for n in (T[], T[0, -1, 1], T[2, 0.5, 0.5, 0.5, 0.5], [T(4); fill(T(0.5), 16)])
            @test H._isothermal_exact_energy(n, C(3), (T(2),)) === zero(T)
            @test H._isothermal_exact_energy(n, -C(3), (T(2),)) === zero(T)
        end
        @test H._isothermal_exact_energy(T[3, 4], zero(C), (floatmax(T),)) === zero(T)
        @test_throws ArgumentError H._isothermal_exact_energy(T[Inf], C(1), (one(T),))
        @test_throws ArgumentError H._isothermal_exact_energy(T[1], C(NaN), (one(T),))
        @test_throws ArgumentError H._isothermal_exact_energy(T[1], C(1), (T(Inf),))
    end
    @test_throws ArgumentError H._isothermal_finish_log_energy(
        Float64,
        Dict(UInt64(3) => Q(1), UInt64(9) => Q(-1)),
    )
    @test_throws ArgumentError H._isothermal_finish_log_energy(Float64, Dict(UInt64(4) => Q(1)))
    @test_throws ArgumentError H._isothermal_finish_log_energy(Float64, Dict(UInt64(1) => Q(1)))
end

@testset "Complete isothermal pressure, volume and result ranges" begin
    for T in (Float32, Float64)
        cases = [
            (T[2], floatmax(T), (T(0.25),)),
            (T[0.5], nextfloat(zero(T)), (floatmax(T),)),
            (T[0.5], -nextfloat(zero(T)), (floatmax(T),)),
            (T[2], floatmax(T), (floatmax(T),)),
            (T[0.5], floatmax(T), (floatmax(T),)),
            (T[2], nextfloat(zero(T)), (T(0.5),)),
            (T[0.5], nextfloat(zero(T)), (one(T),)),
            (T[prevfloat(one(T)), nextfloat(one(T)), T(1.5)], one(T), (one(T),)),
            (T[0.75, 3, 9, 0, -1], T(0.125), (T(0.5), T(2), T(0.25))),
        ]
        for (n, temperature, dx) in cases
            before = copy(n)
            bounds = oracle_integral(n, temperature, dx)
            result = H._isothermal_exact_energy(n, temperature, dx)
            @test O.rounded(result, bounds...)
            @test isequal(n, before)
            @test isequal(H._isothermal_exact_energy(view(n, :), temperature, dx), result)
        end
        for C in (Float32, Float64)
            n = T[0.75, 1.5, 3]
            temperature = C(0.7)
            @test O.rounded(
                H._isothermal_exact_energy(n, temperature, (T(0.125),)),
                oracle_integral(n, temperature, (T(0.125),))...,
            )
        end
    end
end
println("ISOTHERMAL_EXACT_PROTOTYPE_COMPLETE")

end
