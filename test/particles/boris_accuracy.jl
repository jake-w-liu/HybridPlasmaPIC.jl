# The accuracy of the Boris kick, and the certificates that admit its plain formula.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
include("support/exact_steps.jl")

species(q, m) = H._BorisSpeciesFactors(q, m, q / m)
exact_ratio(factor) = factor isa Number ? Q(factor) : Q(factor.q) / Q(factor.m)

# Charge, mass, velocity, fields and time step for half kicks of about `kick` and rotation
# vectors of about `angle`. A component is zero now and then.
function draw(rng, ::Type{T}, kick, angle) where {T}
    q, m, dt = ntuple(_ -> T(exp2(2rand(rng) - 1)), 3)
    h = q / m * dt / 2
    vector(scale) = ntuple(_ -> T(rand(rng) < 0.1 ? 0 : scale * randn(rng)), 3)
    return q, m, vector(1), vector(kick / h), vector(angle / h), dt
end

# The guarded kick must keep the plain result where it is accurate, and otherwise return the
# exact result rounded once. No certificate may admit an inaccurate plain result. Returns
# whether the plain result is accurate, whether it was kept, and what the certificates say.
function check_kick(q::T, m::T, v, E, B, dt::T, factor = species(q, m)) where {T}
    a, qm = (v..., E..., B...), H._boris_native_factor(factor)
    plain, parts, nodes = H._boris_kick_parts(a..., qm, dt, Val(true))
    exact, scale = exact_kick(v, E, B, exact_ratio(factor), dt)
    good = accurate(plain, exact, scale)
    named = factor isa Number
    kick = named ? boris_kick(a..., qm, dt) : H._kick_eval(Val(true), a..., factor, dt)
    kept = isequal(kick, plain)
    @test kept ? good : isequal(kick, nearest.(T, exact))
    scales = H._boris_batch_scales(v, E, B, parts[1], 1:1)
    batch, bound = H._boris_batch_admission(parts[1], factor, dt, scales...)
    first_order = H._boris_first_order_accurate(v, E, B, factor, dt)
    scalar = H._boris_accuracy_scalar(plain, parts, nodes, v, E, B, factor, dt)
    @test good || !(batch || first_order || scalar)
    @test !batch || maximum(abs, plain) <= bound
    return (; good, kept, batch, first_order, scalar)
end

@testset "A kick keeps an accurate plain result and otherwise rounds the exact one" begin
    for T in (Float16, Float32, Float64)
        rng = Xoshiro(1)
        for angle in (0.001, 0.25, 20)
            cases = map(1:60) do i
                q, m, a... = draw(rng, T, (0.001, 1, 30)[mod1(i, 3)], angle)
                check_kick(q, m, a..., q / m)
                check_kick(q, m, a...)
            end
            T === Float16 && continue
            # Ordinary numbers stay in the safe range, so the accuracy alone decides.
            @test all(case -> case.kept == case.good, cases)
            # The fast certificates admit ordinary steps, or the push would lose its speed.
            admitted = count(case -> case.first_order, cases)
            @test angle > 1 || admitted >= 0.98count(case -> case.good, cases)
            @test angle > 0.001 || all(case -> case.batch && case.scalar, cases[1:3:end])
        end
    end
    # With these numbers the plain formula stays in range and still misses the accuracy.
    q, m, v... = reinterpret.(Float16, (0x3e80, 0x39d7, 0x38b0, 0x3d4c, 0xbe81))
    E = reinterpret.(Float16, (0x3a90, 0xb8e1, 0xbdc8))
    B = reinterpret.(Float16, (0x3e7a, 0x3eb6, 0x3ffc))
    @test !check_kick(q, m, v, E, B, Float16(2)).good
end

@testset "A kick survives overflow and underflow of its intermediate results" begin
    for T in (Float32, Float64)
        top, tiny, quantum, z = floatmax(T), floatmin(T), nextfloat(zero(T)), (0, 0, 0)
        function check(q, m, v, E, B, dt)
            a = (T(q), T(m), T.(v), T.(E), T.(B), T(dt))
            isfinite(a[1] / a[2]) && check_kick(a..., a[1] / a[2])
            return check_kick(a...)
        end
        for row in (
            # The factor q dt/m underflows or overflows, but the kicks are 2^-60 and 2^60.
            (tiny, 1, z, (1 / tiny, 0, 0), z, exp2(-60)),
            (1 / tiny, 1, z, (tiny, 0, 0), z, exp2(60)),
            # The quotient q/m alone does, and the kicks are 2^-30 and 2^30.
            (tiny, exp2(60), z, (1 / tiny, 0, 0), z, exp2(30)),
            (1 / tiny, exp2(-60), z, (tiny, 0, 0), z, exp2(-30)),
            # The square of the rotation vector overflows, which means half a turn.
            (1, 1, (1, 0.5, 0.25), z, (0, 0, top / 4), 2),
            # The first half kick leaves the range. After half a turn the second one returns.
            (1, 1, (top / 2, 0, 0), (0.75top, 0, 0), (0, 0, exp2(60)), 2),
            # A turn by 2atan(1/2) gives 7/5 and -1/5 of the largest number.
            (1, 1, (top, top, 0), z, (0, 0, 1), 1),
        )
            @test !check(row...).good
        end
        # Subnormal velocities, equal subnormal charge and mass, no charge and no time step.
        check(1, 1, (3quantum, 5quantum, 7quantum), z, (1, 1, 0.5), 1)
        for (q, m, dt) in ((quantum, quantum, 1), (0, 1, 1), (1, 1, 0))
            @test check(q, m, (0.5, 0.25, 1), (1, 2, 3), (1, 1, 1), dt).kept
        end
        # Input that is not finite spreads as in the plain formula.
        @test all(isnan, boris_kick(T.((NaN, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1))...))
        @test all(isnan, boris_kick(T.((1, 1, 1, 1, 1, 1, 0, 0, 0, Inf, 1))...))
    end
end

@testset "The decision about a plain result is sharp at four units in the last place" begin
    for T in (Float16, Float32, Float64)
        rng = Xoshiro(2)
        for i = 1:30, quarters in (-18, -14, 14, 18)
            q, m, v, E, B, dt = draw(rng, T, 1, 1)
            exact, scale = exact_kick(v, E, B, Q(q) / Q(m), dt)
            c = mod1(i, 3)
            moved = nearest(T, exact[c] + quarters * unit(T, scale) / 4)
            out = Base.setindex(nearest.(T, exact), moved, c)
            good = accurate(out, exact, scale)
            # The double-double and the exact arithmetic decide in the same way.
            a = (v..., E..., B..., species(q, m), dt)
            @test H._boris_kick_dd(out, nothing, a...) == good
            kept = H._boris_kick_repair(out, a..., true)
            @test isequal(kept, good ? out : nearest.(T, exact))
        end
        # Without velocity and fields the unit is the smallest number.
        z, quantum = ntuple(_ -> zero(T), 11), nextfloat(zero(T))
        keep(n) = H._boris_kick_repair((n * quantum, z[1:2]...), z[1:9]..., one(T), one(T), true)
        @test (keep(4)[1], keep(5)[1]) == (4quantum, 0)
    end
end

@testset "The error bounds enclose all 48 operations of the kick" begin
    for T in (Float16, Float32, Float64)
        rng = Xoshiro(3)
        for kick in (0, 1, 30), angle in (0.01, 1, 20), _ = 1:10
            q, m, v, E, B, dt = draw(rng, T, kick, angle)
            a = (v..., E..., B...)
            for factor in (species(q, m), q / m, species(zero(T), m))
                qm, ratio = H._boris_native_factor(factor), exact_ratio(factor)
                _, parts, nodes = H._boris_kick_parts(a..., qm, dt, Val(true))
                exact = last(H._boris_kick_parts(Q.(a)..., ratio, Q(dt), Val(true)))
                errors = [abs(Q(x) - y) for (x, y) in zip(nodes, exact)]
                below(x, limits) = all(((e, l),) -> isfinite(l) && e <= Q(l), zip(x, limits))
                _, coefficient, truezero = H._boris_coefficient(factor, dt, parts[1])
                radii = H._boris_scalar_radii(nodes, v, E, B, coefficient, truezero)
                @test below(errors, radii)
                # An operation with a zero operand has no error.
                @test all(((x, r),) -> !iszero(x) || iszero(r), zip(exact, radii))
                largest = map(x -> maximum(abs, x), (v, E, B))
                bounds = H._boris_batch_bounds(parts[1], factor, dt, largest..., coefficient)
                @test below(abs.(Q.(nodes)), first.(bounds)) && below(errors, last.(bounds))
            end
        end
    end
end

@testset "The first-order estimate predicts the exact kick" begin
    for T in (Float32, Float64)
        rng = Xoshiro(4)
        for kick in (0.01, 1, 30), angle in (0.01, 0.3), _ = 1:20
            q, m, v, E, B, dt = draw(rng, T, kick, angle)
            for factor in (species(q, m), q / m)
                ratio, normal = H._first_order_factor(factor)
                a = map(H._first_order, (v..., E..., B...))
                out, _ = H._boris_kick_parts(a..., ratio, H._first_order(dt))
                exact, scale = exact_kick(v, E, B, exact_ratio(factor), dt)
                # The certificate allows eps/64 of the scale for all that the estimate omits.
                rest = [abs(Q(x.value) + Q(x.error) - y) for (x, y) in zip(out, exact)]
                @test normal && maximum(rest) <= eps(T) * scale / 64
            end
        end
    end
end

@testset "The batch certificate admits each limit and refuses what lies beyond" begin
    for T in (Float32, Float64)
        top, tiny = floatmax(T), floatmin(T)
        certify(h, qm, limits...) = H._boris_batch_certificate(T.((h, qm, 1, limits...))...)
        # With k = 2h max|E| = 1 and tau = 2h max|B| = 1 the speeds stay below
        # 16(max|v| + k)(1 + 2tau)^2 = 288.
        @test certify(1 / 2, 1, 1, 1, 1, 1) == (true, 288)
        @test !first(certify(0, tiny, 1, 1, 1, 1))
        # The columns are max|v|, max|E|, max|B| and the smallest scale.
        for (admitted, refused) in (
            ((1 / 64, 0, sqrt(top) / 4, 1 / 64), (1 / 64, 0, sqrt(top) / 2, 1 / 64)),
            ((top / 16, 0, 0, 1), (top / 8, 0, 0, 1)),
            ((1, 0, 0, 256tiny), (1, 0, 0, 255tiny)),
        )
            @test first(certify(1 / 2, 1, admitted...)) && !first(certify(1 / 2, 1, refused...))
        end
    end
end

@testset "Outward rounding encloses the exact result and marks invalid operands" begin
    rng = Xoshiro(5)
    for _ = 1:100
        b, a = minmax(exp2.(20 .* randn(rng, 2))...)
        for (bound, operation, side) in (
            (H._boris_upper_add, +, 1),
            (H._boris_upper_mul, *, 1),
            (H._boris_upper_div, /, 1),
            (H._boris_lower_difference, -, -1),
            (H._boris_lower_product, *, -1),
        )
            @test 0 <= side * (Q(bound(a, b)) / operation(Q(a), Q(b)) - 1) <= 4eps()
        end
    end
    for bad in (-1.0, Inf, NaN)
        @test H._boris_upper_add(bad, 1.0) == H._boris_upper_mul(1.0, bad) == Inf
        @test H._boris_upper_div(bad, 1.0) == Inf
        @test H._boris_lower_difference(1.0, bad) == H._boris_lower_product(bad, 1.0) == 0
    end
    @test H._boris_upper_div(1.0, 0.0) == H._boris_reciprocal_error(floatmax(), 0.0, 0.0) == Inf
    @test H._boris_upper_add(0.0, 1.0) == H._boris_upper_add(1.0, 0.0) == 1
    @test H._boris_lower_difference(1.0, 0.0) == 1 && H._boris_lower_difference(1.0, 2.0) == 0
    @test H._boris_upper_mul(0.0, 1.0) == H._boris_upper_div(0.0, 1.0) == 0
    @test H._boris_lower_product(1.0, 0.0) == H._boris_product_error(0.0, 1.0, 0.0, 0.5, 0.25) == 0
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
