# The accuracy of the Boris kick, and the certificates that admit its plain formula.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/exact_steps.jl")

exact_ratio(factor) = factor isa Number ? Q(factor) : Q(factor.q) / Q(factor.m)

"Arithmetic that notes each result."
struct Recorder <: H._ScalarOps
    results::Vector{Any}
end
note(ops, x) = last(push!(ops.results, x))
H._scalar_add(ops::Recorder, a, b) = note(ops, a + b)
H._scalar_sub(ops::Recorder, a, b) = note(ops, a - b)
H._scalar_mul(ops::Recorder, a, b) = note(ops, a * b)
H._scalar_div(ops::Recorder, a, b) = note(ops, a / b)

# The stage of the kick to which each operation after the first one belongs. The components of a
# stage share one bound.
const STAGES = vcat(
    1,
    fill(2, 3), # the kick
    fill(3, 3), # the velocity after it
    fill(4, 3), # the rotation vector
    fill(5, 3), # its squares
    6:9, # their sum, the denominator and the factor of the second rotation vector
    fill(10, 3), # the second rotation vector
    repeat([11, 11, 12, 13], 3), # the cross products with the first one
    repeat([14, 14, 15, 16], 3), # and with the second one
    fill(17, 3),
)

"The results of the 48 operations of a kick."
function operations(a...)
    ops = Recorder([])
    H._boris_kick_parts(a..., ops)
    x = ops.results
    # Rational numbers add the three squares, number 12 to 14, in one unreported call.
    length(x) == 48 || splice!(x, 15:14, [x[12] + x[13], x[12] + x[13] + x[14]])
    return x
end

# The public function takes the rounded quotient q/m. The particle push keeps the original
# charge and mass and asks the certificates first.
function check_kick(v::NTuple{3,T}, E, B, factor, dt::T) where {T}
    a, qm = (v..., E..., B...), H._boris_native_factor(factor)
    plain, parts = H._boris_kick_parts(a..., qm, dt)
    exact = exact_kick(v, E, B, exact_ratio(factor), dt)
    factor isa Number && return check_update(boris_kick(a..., qm, dt), plain, exact)
    scales = H._boris_batch_scales(v, E, B, parts[1], 1:1)
    batch, bound = H._boris_batch_admission(parts[1], factor, dt, scales...)
    @test !batch || maximum(abs, plain) <= bound
    first_order = H._boris_first_order_accurate(v, E, B, factor, dt)
    kick = H._kick_eval(Val(true), a..., factor, dt)
    return check_update(kick, plain, exact; batch, first_order)
end

const FLOATS = (Float16, Float32, Float64)
@testset "A $T kick is the plain one if that is accurate, or the rounded exact one" for T in FLOATS
    rng = Xoshiro(1)
    for angle in (0.001, 0.25, 20)
        cases = map(1:60) do i
            q, m, a... = draw(rng, T, (0.001, 1, 30)[mod1(i, 3)], angle)
            named = check_kick(a[1:3]..., q / m, a[4])
            return T === Float16 ? named : check_kick(a[1:3]..., species(q, m), a[4])
        end
        T === Float16 && continue
        # Ordinary numbers stay in the safe range, so the accuracy alone decides.
        @test all(case -> case.kept == case.good, cases)
        # The fast certificates admit ordinary steps, or the push would lose its speed.
        admitted = count(case -> case.first_order, cases)
        @test angle > 1 || admitted >= 0.98count(case -> case.good, cases)
        @test angle > 0.001 || all(case -> case.batch, cases[1:3:end])
    end
end

@testset "A plain result within range is replaced when it misses the accuracy" begin
    q, m, v... = reinterpret.(Float16, (0x3e80, 0x39d7, 0x38b0, 0x3d4c, 0xbe81))
    E = reinterpret.(Float16, (0x3a90, 0xb8e1, 0xbdc8))
    B = reinterpret.(Float16, (0x3e7a, 0x3eb6, 0x3ffc))
    @test !check_kick(v, E, B, q / m, Float16(2)).good
end

@testset "A kick survives overflow and underflow of its intermediate results" begin
    for T in (Float32, Float64)
        top, quantum, z = floatmax(T), nextfloat(zero(T)), (0, 0, 0)
        function check(q, m, v, E, B, dt)
            factor, a = species(T(q), T(m)), (T.(v), T.(E), T.(B))
            isfinite(factor.qm) && check_kick(a..., factor.qm, T(dt))
            return check_kick(a..., factor, T(dt))
        end
        for row in (
            extreme_factors(T)...,
            # The square of the rotation vector overflows, which means half a turn.
            (1, 1, (1, 0.5, 0.25), z, (0, 0, top / 4), 2),
            # The first half kick leaves the range. After half a turn the second one returns.
            (1, 1, (top / 2, 0, 0), (0.75top, 0, 0), (0, 0, exp2(60)), 2),
            # A turn by 2atan(1/2) gives 7/5 and -1/5 of the largest number.
            (1, 1, (top, top, 0), z, (0, 0, 1), 1),
        )
            @test !check(row...).good
        end
        # Subnormal velocities, and equal subnormal charge and mass.
        v, E, B = (0.5, 0.25, 1), (1, 2, 3), (3, 0, 4)
        check(1, 1, (3quantum, 5quantum, 7quantum), z, (1, 1, 0.5), 1)
        @test check(quantum, quantum, v, E, B, 1).kept
        # The first-order certificate knows that nothing happens without charge or time step,
        # and that a particle at rest without an electric field does not notice its turn.
        for (q, u, dt) in ((0, v, 1), (0, z, 1), (1, v, 0), (1, z, 0))
            @test check(q, 1, u, E, B, dt).first_order
        end
        @test check(1, 1, z, z, B, 1).first_order
        # Input that is not finite spreads as in the plain formula.
        @test all(isnan, boris_kick(T.((NaN, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1))...))
        @test all(isnan, boris_kick(T.((1, 1, 1, 1, 1, 1, 0, 0, 0, Inf, 1))...))
    end
end

@testset "The decision about a plain result is sharp at four units in the last place" begin
    for T in (Float32, Float64)
        rng, z = Xoshiro(2), ntuple(_ -> zero(T), 9)
        for i = 1:30, quarters in (-18, -14, 14, 18)
            q, m, v, E, B, dt = draw(rng, T, 1, 1)
            exact, scale = exact_kick(v, E, B, Q(q) / Q(m), dt)
            c = mod1(i, 3)
            # The double-double arithmetic refuses a charge or a mass above 2^100.
            large = isodd(i) ? one(T) : T(2)^110
            moved = nearest(T, exact[c] + quarters * unit(T, scale) / 4)
            out = Base.setindex(nearest.(T, exact), moved, c)
            good = accurate(out, exact, scale)
            # The double-double and the exact arithmetic decide in the same way.
            a = (v..., E..., B..., species(large * q, large * m), dt)
            @test H._boris_kick_dd(out, a...) == (good && isodd(i))
            kept = H._boris_kick_repair(out, a..., true)
            @test isequal(kept, good ? out : nearest.(T, exact))
        end
        # Without velocity and fields the unit is the smallest number.
        still, quantum = (z..., species(one(T), one(T)), one(T)), nextfloat(zero(T))
        keep(n) = first(H._boris_kick_repair((n * quantum, z[1:2]...), still..., true))
        @test (keep(4), keep(5)) == (4quantum, 0)
    end
end

@testset "The error bounds enclose all 48 operations of the kick" begin
    for T in (Float32, Float64)
        rng = Xoshiro(3)
        for kick in (0, 1, 30), angle in (0.01, 1, 20), _ = 1:10
            q, m, v, E, B, dt = draw(rng, T, kick, angle)
            a = (v..., E..., B...)
            for factor in (species(q, m), q / m, species(zero(T), m))
                qm, ratio = H._boris_native_factor(factor), exact_ratio(factor)
                plain, exact = operations(a..., qm, dt), operations(Q.(a)..., ratio, Q(dt))
                errors = [abs(Q(x) - y) for (x, y) in zip(plain, exact)]
                below(x, limits) = all(((e, l),) -> isfinite(l) && e <= Q(l), zip(x, limits))
                # The second operation gives the factor h = q dt/2m.
                _, coefficient, _ = H._boris_coefficient(factor, dt, plain[2])
                largest = map(x -> maximum(abs, x), (v, E, B))
                bounds = H._boris_batch_bounds(plain[2], largest..., coefficient)[STAGES]
                sizes = abs.(Q.(plain[2:end]))
                @test below(sizes, first.(bounds)) && below(errors[2:end], last.(bounds))
            end
        end
    end
end

@testset "The first-order estimate predicts the exact kick" begin
    for T in (Float32, Float64)
        rng = Xoshiro(4)
        for kick in (0.01, 1, 30), angle in (0.01, 0.3), _ = 1:20
            q, m, v, E, B, dt = draw(rng, T, kick, angle)
            ratio, normal = H._first_order_factor(species(q, m))
            a = map(H._first_order, (v..., E..., B...))
            out, _ = H._boris_kick_parts(a..., ratio, H._first_order(dt))
            exact, scale = exact_kick(v, E, B, Q(q) / Q(m), dt)
            # The certificate allows eps/64 of the scale for all that the estimate omits.
            rest = [abs(Q(x.value) + Q(x.error) - y) for (x, y) in zip(out, exact)]
            @test normal && maximum(rest) <= eps(T) * scale / 64
        end
    end
end

@testset "The first-order certificate ends at four units and near the limits of the range" begin
    for T in (Float32, Float64)
        low, high = floatmin(T) / eps(T), floatmax(T) / 64
        number(error) = H._BorisFirstOrder(one(T), T(error))
        within(error, scale) = H._first_order_within(number.((0, error, 0)), T(scale))
        # Four units in the last place of 1.5 are 4eps.
        @test within(3.9eps(T), 1.5) && !within(4.1eps(T), 1.5) && !within(NaN, 1.5)
        @test within(0, 1.01low) && !within(0, low / 1.01)
        @test within(0, high) && !within(0, 1.01high)
        # A length whose square is smaller than `low` counts as zero.
        @test H._boris_norm_lower(sqrt(low) .* T.((3, 0, 4))) ≈ 5sqrt(low)
        @test H._boris_norm_lower(sqrt(low) .* T.((0, 0.99, 0))) == 0
        # The charge and the quotient need all their digits, and the quotient must be finite.
        usable(q, m) = last(H._first_order_factor(species(T(q), T(m))))
        @test usable(low, 1) && !usable(low / 2, 1 / 4) && !usable(2low, 4)
        @test usable(high, 1) && !usable(high, 1 / 128)
    end
end

@testset "No certificate holds while subnormal numbers are flushed to zero" begin
    for T in (Float32, Float64)
        v, z, factor = T.((1, 2, 3)), T.((0, 0, 0)), species(one(T), one(T))
        function certificates()
            case = check_kick(v, z, z, factor, one(T))
            replay = H._boris_kick_dd(v, v..., z..., z..., factor, one(T))
            return case.batch, case.first_order, replay
        end
        @test all(certificates()) && !any(without_subnormals(certificates))
    end
end

@testset "Outward rounding encloses the exact result and marks invalid operands" begin
    rng = Xoshiro(5)
    for _ = 1:100
        b, a = minmax(exp2.(20 .* randn(rng, 2))...)
        for (bound, operation, side) in (
            (H._boris_upper_add, +, 1),
            (H._boris_upper_mul, *, 1),
            (H._boris_lower_difference, -, -1),
            (H._boris_lower_product, *, -1),
        )
            @test 0 <= side * (Q(bound(a, b)) / operation(Q(a), Q(b)) - 1) <= 4eps()
        end
    end
    for bad in (-1.0, Inf, NaN)
        @test H._boris_upper_add(bad, 1.0) == H._boris_upper_mul(1.0, bad) == Inf
        @test H._boris_lower_difference(1.0, bad) == H._boris_lower_product(bad, 1.0) == 0
    end
    @test H._boris_upper_add(0.0, 1.0) == H._boris_upper_add(1.0, 0.0) == 1
    @test H._boris_lower_difference(1.0, 0.0) == 1 && H._boris_lower_difference(1.0, 2.0) == 0
    @test H._boris_upper_mul(0.0, 1.0) == H._boris_lower_product(1.0, 0.0) == 0
    @test H._boris_product_error(0.0, 1.0, 0.0, 0.5, 0.25) == 0
end

@testset "A stored quotient is recognized as exact" begin
    rng = Xoshiro(6)
    tiny = floatmin(Float64)
    factors = [species(tiny, 0.75), species(tiny, 4.0), species(1e300, 1e-300), species(0.0, 3.0)]
    for _ = 1:50
        # The product of two numbers with 24 digits is exact, and so is its quotient.
        a, b = Float64.(rand(rng, Float32, 2)) .+ 1
        append!(factors, (species(a * b, b), species(-a, b)))
    end
    for factor in factors
        exact = isfinite(factor.qm) && Q(factor.qm) * Q(factor.m) == Q(factor.q)
        @test H._rel_prime_exact_coefficient(factor) == exact
    end
end
