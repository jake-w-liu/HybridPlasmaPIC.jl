# Conversion between SI units and the units of the solver.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const KINDS = (:length, :time, :velocity, :magnetic, :electric, :density, :current, :pressure)
exactly(f) = setprecision(f, BigFloat, 1000)
# The scales written with the stored numbers. The Alfven speed is v and the gyrofrequency is w.
function scale(kind, u)
    n, B, m, e, mu = map(big, (u.n0, u.B0, u.mi, u.e, u.mu0))
    v, w = B / sqrt(mu * n * m), e * B / m
    scales = (v / w, 1 / w, v, B, v * B, n, B * w / (mu * v), B^2 / mu)
    return NamedTuple{KINDS}(scales)[kind]
end
expected(T, x, kind, u, back) = exactly(() -> T(back ? x / scale(kind, u) : x * scale(kind, u)))
convert_units(back) = back ? to_normalized : to_SI

@testset "The solar wind has the scales of its formulas" begin
    u = PlasmaUnits(n0 = 1_000_000, B0 = 5e-9, mi = 1.6726e-27)
    @test (u.n0, u.B0, u.mi) === (1e6, 5e-9, 1.6726e-27)
    @test (u.e, u.c) == (1.602176634e-19, 299792458)
    @test u.mu0 ≈ 4e-7pi rtol = 1e-9
    @test alfven_speed(u) ≈ 1.0906e5 rtol = 1e-4
    @test gyrofrequency(u) ≈ 0.47894 rtol = 1e-4
    @test inertial_length(u) ≈ 2.2771e5 rtol = 1e-4
    for kind in KINDS, back in (false, true)
        values = [0.0, 1.0, -3.7, 4.2e12]
        converted = convert_units(back)(values, kind, u)
        @test converted ≈ expected.(Float64, values, kind, Ref(u), back) rtol = 8eps()
    end
    # Collisions need the vacuum permittivity and the number of ions in a cube of the length d.
    (; epsilon0, weight_to_number) = coulomb_normalization(u)
    d, w = scale(:length, u), scale(:time, u)
    @test epsilon0 ≈ u.mi * d^3 / (u.e^2 * w^2 * u.mu0 * big(u.c)^2) rtol = 4eps()
    @test weight_to_number ≈ u.n0 * d^3 rtol = 4eps()
end

# The scales or their parts lie outside the range of the stored numbers.
@testset "Extreme references do not lose the result, $T" for T in (Float16, Float32, Float64)
    k = T === Float16 ? 9 : T === Float32 ? 90 : 700
    large, small = T(2)^k, T(2)^-k
    for refs in ((large, large, small), (small, small, large), (small, large, small), (1, small, 1))
        u = PlasmaUnits{T}(refs..., 3 // 4, 5 // 4, 1)
        for (f, kind) in ((alfven_speed, :velocity), (inertial_length, :length))
            @test f(u) ≈ T(scale(kind, u)) rtol = 4eps(T)
        end
        @test gyrofrequency(u) ≈ T(1 / scale(:time, u)) rtol = 4eps(T)
        for kind in KINDS, back in (false, true), x in (T(0.7), -large, small, T(0), T(-0.0))
            value = convert_units(back)(x, kind, u)
            reference = expected(T, x, kind, u, back)
            @test value ≈ reference rtol = 8eps(T) atol = nextfloat(zero(T))
            @test signbit(value) == signbit(x)
        end
    end
end

@testset "Every kind of number can be converted" begin
    ordinary, extreme = map(B -> PlasmaUnits{Float64}(1, B, 1, 1, 1, 1), (3.0, 1e200))
    for u in (ordinary, extreme), back in (false, true)
        change(x) = convert_units(back)(x, :pressure, u)
        for x in (true, 3, big(3), 1 // 3, Float16(3), 3.0f0, big(3.0), big(2)^3000, pi)
            T = promote_type(typeof(x), Float64)
            number = x isa Irrational ? T(x) : x
            @test change(x)::T ≈ expected(T, number, :pressure, u, back) rtol = 4eps(T)
        end
        for x in (Inf, -Inf, NaN, missing)
            @test isequal(change(x), x)
        end
        x, y = 1e-200, -3e-200
        parts = map(a -> expected(Float64, a, :pressure, u, back), (x, y))
        @test change(complex(x, y)) ≈ complex(parts...) rtol = 4eps()
        @test change((x, y)) == change.((x, y))
        @test isequal(change([x missing; y 0]), [change(x) missing; change(y) 0])
        @test change(Float64[]) isa Vector{Float64}
        # Accelerators share this code. A plain array takes the same path.
        for a in ([x, y, 1], [1.0 2.0], [nextfloat(0.0)], fill(x))
            @test H._convert_normalization_device(a, :pressure, u, back) == change(a)
        end
    end
end

@testset "BigFloat references keep their digits" begin
    third = setprecision(() -> big(1) / 3, 300)
    u = PlasmaUnits{BigFloat}(1, third, 1, 1, 1, 1)
    setprecision(BigFloat, 300) do
        @test u.B0 == third
        @test to_SI(3, :magnetic, u) ≈ 1 rtol = 1e-89
        @test to_normalized(third^2, :pressure, u) ≈ 1 rtol = 1e-89
    end
end

@testset "Invalid references and names are refused" begin
    u = PlasmaUnits(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    @test (u.n0, u.B0, u.mi, u.e, u.mu0, u.c) == (1, 2, 3, 4, 5, 6)
    with(i, bad) = () -> PlasmaUnits{Float32}(ntuple(j -> i == j ? bad : 1, 6)...)
    for (i, name) in enumerate(("n0", "B0", "mi", "e", "mu0", "c")), bad in (0, -1, Inf)
        check_inputs("$name must be finite and positive" => with(i, bad))
    end
    check_inputs(
        "n0 must be finite and positive" => () -> PlasmaUnits(n0 = 0.0, B0 = 1, mi = 1),
        "B0 must be finite and positive" => () -> PlasmaUnits(n0 = 1, B0 = -1.0, mi = 1),
        "mi must be finite" => () -> PlasmaUnits(n0 = 1, B0 = 1, mi = NaN),
        "unknown normalization kind :mass" => () -> to_SI(1.0, :mass, u),
        "unknown normalization kind :mass" => () -> to_normalized(Float64[], :mass, u),
        "normalized collision particle count must be finite" =>
            () -> coulomb_normalization(PlasmaUnits{Float32}(1e-30, 1, 1e30, 1, 1, 1e20)),
        "normalized collision permittivity must be finite" =>
            () -> coulomb_normalization(PlasmaUnits{Float32}(1, 1, 1, 1, 1e-10, 1e-15)),
    )
end
