# The arithmetic of the hybrid step: its sums, its half kicks and the energies of its parts.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

@testset "A Runge-Kutta sum outside the ordinary range is rounded from its exact value" begin
    # A quotient by six is never close to a tie of this wide format.
    exact(start, h, divisor, rates, weights) = Q(start) + Q(h) * sum(weights .* Q.(rates)) / divisor
    rounded(T, x) = T(BigFloat(x; precision = 6000))
    weights(rates) = length(rates) == 1 ? (1,) : (1, 2, 2, 1)
    for T in (Float32, Float64)
        most, least, z = floatmax(T), nextfloat(zero(T)), zero(T)
        for (h, divisor, start, rates) in (
            (3least, 2, z, (most / 4,)),
            (3least, 6, z, (most / 8, most / 8, most / 8, most / 8)),
            (T(2), 1, -most, (most,)),
            (T(1), 6, z, (most, most, -most, -most)),
            (T(1), 6, z, (most / 4, T(1), -most / 8, z)),
            (most, 6, z, (least, least, least, least)),
            (T(0.1), 1, -(T(0.1) * T(0.2)), (T(0.2),)),
            (T(2), 1, z, (most,)),
        )
            value = exact(start, h, divisor, rates, weights(rates))
            @test H._RK4Affine(h, divisor)(start, rates...) === rounded(T, value)
        end
        @test isnan(H._RK4Affine(z, 2)(z, T(Inf)))
        # The certificate of a rounding never replaces it by another number and rarely fails.
        certify(start, h, divisor, rates) =
            H._rk4_affine_certified(H._RK4Affine(h, divisor), start, rates, weights(rates))
        rng = Xoshiro(1)
        outcomes = map(1:300) do i
            rates = ntuple(_ -> T(randn(rng) * exp2(rand(rng, -20:20))), isodd(i) ? 1 : 4)
            start, h, divisor = T(randn(rng)), T(exp2(-8rand(rng))), isodd(i) ? 2 : 6
            value, certain = certify(start, h, divisor, rates)
            certain || return missing
            return value === rounded(T, exact(start, h, divisor, rates, weights(rates)))
        end
        @test all(skipmissing(outcomes))
        @test count(ismissing, outcomes) <= 10
        # Ties go to the even neighbor, and an exact zero is certain too.
        half, one = eps(T) / 2, T(1)
        @test certify(one, half, 1, (one,)) === (one, true)
        @test certify(nextfloat(one), half, 1, (one,)) === (nextfloat(one, 2), true)
        @test certify(one, one, 1, (-one,)) === (z, true)
    end
    # The small part of the last rate decides a tie of Float32 that the certificate leaves open.
    op, rates = H._RK4Affine(eps(1.0f0) / 2, 6), (6.0f0, 0.0f0, 0.0f0, 6.0f0 * 2.0f0^-40)
    @test last(H._rk4_affine_certified(op, 1.0f0, rates, (1, 2, 2, 1))) === false
    @test H._rk4_affine_exact(op, 1.0f0, rates, (1, 2, 2, 1)) === nextfloat(1.0f0)
    @test H._RK4Affine(Float16(2), 1)(-floatmax(Float16), floatmax(Float16)) === floatmax(Float16)
    # Plain arithmetic would give 0.21000000000000002.
    @test without_subnormals(() -> H._RK4Affine(0.3, 6)(0.1, 0.1, 0.1, 0.9, 0.1)) === 0.21
    # The arrays of the sheared and annular models use the same sums.
    out, half_step = zeros(2), H._RK4Affine(0.5, 1)
    fill_stage(rates) =
        H._rk4_affine_array!(out, [1.0, 2.0], (rates,), half_step, isfinite, "not finite")
    fill_stage([2.0, 4.0])
    @test out == [2, 4]
    @test_throws "not finite" fill_stage([0.0, Inf])
end

@testset "Half kicks move the velocities to and from the half time level" begin
    # v - h*a and v + h*a with a = q/m*(E + v x B) and q/m = 2, also at the end of the range.
    factor = H._validated_boris_factor(ParticleSet{1,Float64}(1; q = 2))
    vectors(values...) = map(x -> [Float64(x)], values)
    for scale in (1.0, 2.0^1000)
        v = vectors(scale, 2scale, 3scale)
        E, B, ahead = vectors(scale / 2, 0, -scale), vectors(0, 0, 2), vectors(0, 0, 0)
        H._predict_half_kick!(ahead, v, E, B, factor, 1 / 4, 1)
        @test (ahead, v) == (vectors((3.25, 1, 2.5) .* scale...), vectors((1, 2, 3) .* scale...))
        H._prime_leapfrog!(v, E, B, factor, 1 / 4, 1)
        @test v == vectors((-1.25, 3, 3.5) .* scale...)
    end
    # A relativistic kick changes the momentum per mass from (3/4, 0, 0)c to (3/4, 15/16, 0)c
    # for the first ion and to (-3/4, 0, 0)c for the second one.
    for c in (1.0, 2.0^600, 2.0^-600)
        v, still = ([0.6c, 0.6c], zeros(2), zeros(2)), (zeros(2), zeros(2), zeros(2))
        E, B = ([0, 3c], zeros(2), zeros(2)), (zeros(2), zeros(2), [25 / 8, 0])
        prime!(v, E, B) = H._prime_leapfrog!(v, E, B, factor, 1 / 4, 2, true, c)
        prime!(v, E, B)
        @test v[1] ./ c ≈ [0.48, -0.6] rtol = 8eps()
        @test v[2] ./ c ≈ [0.6, 0] rtol = 8eps()
        @test v[3] == [0, 0]
        v[1][2] = c
        @test_throws "must be finite and satisfy |v| < c" prime!(v, still, still)
    end
    # Ions that are much slower than light move as in the first case.
    v = vectors(1, 2, 3)
    H._prime_leapfrog!(v, vectors(0.5, 0, -1), vectors(0, 0, 2), factor, 1 / 4, 1, true, 2.0^40)
    @test v == vectors(-1.25, 3, 3.5)
end

# Ions with the mass m, the weights w and the velocities v, one tuple for each ion.
function ions(m, w, v)
    ps = ParticleSet{1,typeof(m)}(length(w); q = 1, m)
    ps.weight .= w
    foreach(d -> ps.v[d] .= getindex.(v, d), 1:3)
    return ps
end

# A budget needs an energy together with bounds of its exact value. The scale is the sum of
# the absolute values of all contributions.
function check_bounds(state, value, scale = value)
    @test state.value ≈ value rtol = 8eps()
    @test state.lower <= value <= state.upper
    @test state.upper - state.lower <= 64eps() * Float64(scale)
end

# Rounding changes each of k factors by the relative amount u at most. If a sum of positive
# terms is computed as 1, its exact value lies between (1 + u)^-k and (1 - u)^-k. If the terms
# have both signs and their absolute values add up to 1, each contributes (1 + u)^k - 1 at most.
@testset "The bounds of a sum hold for any rounding of its terms" begin
    for (T, k, excess) in (
        (Float64, 2, 3eps()),
        (Float64, 10, 15eps()),
        (Float32, 1_000_000, 0.18),
        (Float32, 3_000_000, 0.45),
        (Float32, 5_000_000, 4.1),
        (Float32, 20_000_000, 33),
    )
        u, count, p = big(eps(T) / 2), Int128(k), precision(T)
        for sign in (1, -1)
            lower, upper = minmax((sign .* H._energy_positive_interval(T(sign), count, p))...)
            @test 1 / (1 + big(excess)) <= lower <= (1 + u)^-k
            @test (1 - u)^-k <= upper <= 1 + big(excess)
        end
        lower, upper = H._energy_reduction_interval(T(0), T(1), count, p)
        @test ((1 + u)^k - 1) / (1 - u)^k <= min(-lower, upper) <= max(-lower, upper) <= excess
    end
    # More operations give no information beyond the sign.
    count = Int128(2)^33
    @test H._energy_positive_interval(1.0f0, count, 24) == (0, Inf)
    @test H._energy_positive_interval(-1.0f0, count, 24) == (-Inf, 0)
    @test H._energy_reduction_interval(0.0f0, 0.0f0, count, 24) == (-Inf, Inf)
    @test H._energy_reduction_interval(NaN, 1.0, Int128(2), 53) == (-Inf, Inf)
    # The spacing of the smallest numbers is absolute.
    tiny = nextfloat(0.0)
    lower, upper = H._energy_positive_interval(16tiny, Int128(10), 53)
    @test 8tiny <= lower <= 15tiny && 17tiny <= upper <= 24tiny
    @test first(H._energy_positive_interval(tiny, Int128(10), 53)) == 0
    @test last(H._energy_positive_interval(-tiny, Int128(10), 53)) == 0
end

# Both ions have the squared speed 5*(s*u)^2. The last digits of u^2 disappear if a product
# with it is smaller than the normal numbers.
@testset "The kinetic energy is exact for factors of any size" begin
    u = 1 + 2.0^-20
    velocities = [(u, 2u, 0), (0, -u, 2u)]
    for (m, s, w) in (
        (4.0, 1, [2, 3]),
        (4.0, 1, [2, -3]),
        (4.0, 1, 2.0^220 .* [2, -3]),
        (4.0, 1, 2.0^220 .* [2, -2]),
        (4.0, 2.0^-100, 2.0^300 .* [2, -3]),
        (4.0, 2.0^-100, 2.0^300 .* [2, -2]),
        (2.0^530, 2.0^-530, 2.0^530 .* [2, 3]),
        (2.0^600, 2.0^-300, 2.0^-430 .* [2, 3]),
        (2.0^-600, 2.0^600, 2.0^-600 .* [2, -3]),
        (2.0^600, 1, 2.0^600 .* [2, 3]),
        (4.0, 0, [2, 3]),
        (4.0, 1, Float64[]),
    )
        ps = ions(m, w, [s .* v for v in velocities[eachindex(w)]])
        half = 5 * big(m) * (big(u) * s)^2 / 2
        energy = Float64(half * sum(big, w; init = 0))
        @test kinetic_energy(ps) == energy
        state = H._kinetic_energy_checked((ps,), Float64, Val(true), Val(true))
        check_bounds(state, energy, half * sum(abs, big.(w); init = 0))
    end
    # The ordinary sums of these ions vanish, because the square of the first speed is rounded.
    for s in (2.0^220, 2.0^300)
        ps = ions(2.0, s .* [1, -1 - 2.0^-29], [(1 + 2.0^-30, 0, 0), (1, 0, 0)])
        @test kinetic_energy(ps) == s * 2.0^-60
    end
    # The absolute values bound the error of a sum with both signs. Above 2^22 terms of Float32
    # this bound exceeds half of their sum, and no sum is certified.
    @test H._kinetic_energy_absolute((ions(4.0, [2, -3], velocities),), Float64) == 50u^2
    single = (ions(4.0f0, [2, 3], velocities),)
    for certified in (H._kinetic_energy_normal_certified, H._kinetic_energy_operations_certified)
        @test certified(single, 50.0f0, Int128(2)) && !certified(single, 50.0f0, Int128(2)^23)
    end
    infinite = ions(1.0, [Inf, 1], velocities)
    @test kinetic_energy(infinite) == Inf
    state = H._kinetic_energy_checked((infinite,), Float64, Val(true), Val(true))
    @test isequal(Tuple(state), (Inf, NaN, NaN))
end

@testset "The kinetic energies of several species are rounded only once" begin
    # Each of the two energies is too large for a number, but their sum is not.
    a = ions(2.0^600, [2.0^425], [(1, 0, 0)])
    b = ions(-2.0^600, [2.0^425 * (1 - 2.0^-24)], [(1, 0, 0)])
    @test kinetic_energy([a, b]) == 2.0^1000
    @test kinetic_energy(typeof(a)[]) == 0
    precise = ions(big(4.0), [2, 3], [(1, 2, 0), (0, 1, 2)])
    @test kinetic_energy(precise) == kinetic_energy([precise]) == 50
end

# The Lorentz factors are 5/4 and 5/3 for the speeds 3/5 and 4/5, and 2/sqrt(3), 4/sqrt(3) and
# 2 for the squares 1/4, 13/16 and 3/4. All speeds change by the factor s, and mass and weight
# by its inverse. This keeps the energy, but the squares can leave the range of the numbers.
@testset "The relativistic energy is exact for a speed of light of any size" begin
    third, near = 1 / sqrt(big(3)), 0.999999
    slow, fast, faster = (1 / 2, 0, 0), (3 / 4, 1 / 2, 0), (1 / 2, 1 / 2, 1 / 2)
    # These squares add up to less than one, but their rounded sum is one.
    limit = (1 / 3, 2 / 3, 2 / 3)
    # The sum of two weights brings the energy of ions with the factor sqrt(2) close to that of
    # one slow ion. A tiny difference remains, because the two square roots are independent.
    root = sqrt(big(2))
    weight = (2third - 1) / (root - 1)
    first = Float64(weight)
    second = Float64(weight - first)
    for (c, w, v, energy) in (
            (5, [3, 1, 0, 7], [(3, 0, 0), (0, 4, 0), (0, 0, 4.5), (0, 0, 0)], big(425) / 12),
            (5, [1], [(4, 2.0^-200, 0)], big(50) / 3),
            (2, [2, 1], [(0, 0, 1), (1, 0, 0)], 12 * (2third - 1)),
            (2.0^30, [1], [(1, 0, 0)], 1 / 2),
            (1, [1], [(0, near, 0)], 1 / sqrt(1 - big(near)^2) - 1),
            (1, [1], [(0, 0, prevfloat(1.0))], 1 / sqrt(1 - big(prevfloat(1.0))^2) - 1),
            (1, [1], [limit], 1 / sqrt(1 - sum(abs2, big.(limit))) - 1),
            (1, [1, -1], [slow, fast], -2third),
            (1, [2, -1, 1], [slow, fast, faster], 0),
            (
                1,
                [1, -first, -second],
                [slow, (1 / 2, 1 / 2, 0), (1 / 2, 0, 1 / 2)],
                (weight - first - second) * (root - 1),
            ),
            # This sum lies halfway between two numbers.
            (1, [2, -1, 2, 3 * 2.0^-53], [slow, fast, faster, faster], 1 + 3 * big(2.0)^-53),
        ),
        s in (1.0, 2.0^600, 2.0^-600)

        ps = ions(1 / s, w ./ s, [s .* x for x in v])
        value = kinetic_energy_relativistic(ps, c * s)
        @test value ≈ energy atol = 8eps() rtol = 8eps()
        s == 1 || @test value == Float64(energy)
    end
    # The square of v, its product with w and the product m*c^2 are too small in turn. The last
    # weight is too small for the arithmetic that keeps the digits of 1 - v^2.
    u = 1 + 2.0^-20
    for (m, w, v, c, energy) in (
        (2.0^600, 2.0^600, 2.0^-600, 1, 0.5),
        (2.0^1000, 2.0^-1000, 2.0^-30 * u, 1, 2.0^-61 * u^2),
        (2.0^-600, 2.0^1000, 3 * 2.0^-300, 5 * 2.0^-300, 6.25 * 2.0^-200),
        (2.0^600, 2.0^-600, near, 1, 1 / sqrt(1 - big(near)^2) - 1),
    )
        @test kinetic_energy_relativistic(ions(m, [w], [(v, 0, 0)]), c) == Float64(energy)
    end
    precise = ions(big(1.0), [3, 1], [(3, 0, 0), (0, 4, 0)])
    @test kinetic_energy_relativistic(precise, 5) ≈ big(425) / 12 rtol = 8eps(BigFloat)
end

@testset "Several species can be combined with an earlier state and a given energy" begin
    a, b = ions(1.0, [3], [(3, 0, 0)]), ions(2.0, [0.5], [(0, 4, 0)])
    @test kinetic_energy_relativistic([a, b], 5) == 425 / 12
    @test kinetic_energy_relativistic(typeof(a)[], 5) == 0
    @test H._relativistic_moment_exact((a, b), 5.0, Val(0), 1 // big(3), (a,)) == 17
    @test H._relativistic_moment_exact((a, b), 5.0, Val(2)) == 20 / 3
end

@testset "Ions that are too fast are rejected at any weight" begin
    energy(w, v) = kinetic_energy_relativistic(ions(1.0, [1, w], [(1, 0, 0), (v, 4, 0)]), 5)
    @test energy(Inf, 0) == Inf
    @test H._relativistic_beta_root(3.0, 0.0, 0.0, 5.0, 1) == (9 / 25, 4 / 5)
    @test H._relativistic_beta_root(1.0, 0.0, 0.0, 2.0, 1) == (1 / 4, sqrt(3 / 4))
    # These squares add up to more than one, but their rounded sum is less than one.
    limit = ions(1.0, [1], [(20 / 33, 25 / 33, 8 / 33)])
    check_inputs(
        "particle 1 has |v| ≥ c" => () -> kinetic_energy_relativistic(limit, 1),
        "particle 2 has |v| ≥ c" => () -> energy(1, 3),
        "particle 2 has |v| ≥ c" => () -> energy(Inf, 3),
        "particle 2 velocity must be finite" => () -> energy(1, NaN),
        "particle 2 velocity must be finite" => () -> energy(Inf, NaN),
        "c must be finite and positive" =>
            () -> kinetic_energy_relativistic(ions(1.0, [1], [(0, 0, 0)]), 0),
    )
end

# The components are proportional to 1, 2 and 3, and the squares of the profile add up to 10.
@testset "The magnetic energy is half the integral of the squared field" begin
    for (T, s, L) in (
        (Float64, 1, 2),
        (Float64, 2.0^-600, 2.0^1000),
        (Float64, 2.0^600, 2.0^-700),
        (Float64, 0, 2),
        (Float64, Inf, 2),
        (Float32, 1, 2),
        (Float32, 2.0^-100, 2.0^120),
        (Float32, Inf, 2),
    )
        B = ntuple(c -> T.(c * s .* [2, 1, -1, -2]), 3)
        g = FourierGrid((4,), (T(L),))
        @test magnetic_energy(B, g) === T(14 * big(s)^2 * 10 / 2 * L / 4)
    end
    g = FourierGrid((4,), (2.0,))
    check_inputs("does not match grid size" => () -> magnetic_energy(ntuple(_ -> ones(3), 3), g))
end

const GRID = FourierGrid((4,), (2.0,)) # The cells have the size 1/2.

@testset "The energy of electrons with a scalar pressure is its integral" begin
    n, pe, B = [1.0, 2, 4, -1], [1.0, 2, 3, 2], ntuple(_ -> ones(4), 3)
    # A cell without electrons does not contribute, and the sum of n*log(n) is 10*log(2).
    for (closure, energy) in (
        EvolvingElectrons(1.5) => 8,
        IsothermalElectrons(0.5) => 2.5 * log(2),
        IsothermalElectrons(big(0.5)) => 2.5 * log(2),
        PolytropicElectrons(3, 2, 2) => 3 * (1 + 4 + 16) / 8,
        PolytropicElectrons(big(3.0), 2, 2) => 3 * (1 + 4 + 16) / 8,
        PolytropicElectrons(3, 2, 1) => 7.5 * log(2),
    )
        options = closure isa EvolvingElectrons ? (; pe) : (;)
        @test electron_internal_energy(n, closure, GRID; options...) ≈ energy rtol = 8eps()
        @test electron_internal_energy(n, B, closure, GRID; options...) ≈ energy rtol = 8eps()
    end
    @test electron_internal_energy([Inf, 1, 1, 1], PolytropicElectrons(3, 2, 2), GRID) == Inf
    # The quotient of the pressure and γ - 1 is too large for a number, but the energy is not.
    γ, s = nextfloat(1.0), 2.0^-100
    small = FourierGrid((4,), (4s,))
    @test electron_internal_energy(n, EvolvingElectrons(γ), small; pe = pe ./ s^10) == 2.0^955
    check_bounds(H._stored_pressure_internal_energy(pe ./ s^10, γ, (s,), Val(true)), 2.0^955)
    state = H._electron_internal_energy_checked(n, EvolvingElectrons(1.5), GRID, pe, Val(true))
    check_bounds(state, 8.0)
    @test state.gamma == 1.5
    check_bounds(H._stored_pressure_internal_energy(zeros(4), 1.5, (0.5,), Val(true)), 0.0)
end

# With the density a*n and the field b*B, the coefficients 2*s/(a*b) and 3*s*b^2/a^3 give the
# pressures 2*s*n*|B| across and 3*s*n^3/|B|^2 along the field for any a, b and s.
@testset "The energy of gyrotropic electrons contains half the parallel pressure" begin
    u = 1 + 2.0^-20
    for (direction, square) in (((3, 4, 12), 169), ((1, 1, 0), 2)),
        n in ([1, 2, 4, 0], [1, 2, -4, 0]),
        (a, b, s) in (
            (1.0, 1.0, 1),
            (2.0^-400, 2.0^-600, 1),
            (2.0^400, 2.0^600, 1),
            # The product of a coefficient with the cube of the density or with the density
            # itself is subnormal and loses digits.
            (2.0^-100, 2.0^-500, 2.0^-60 * u),
            (2.0^-60, 2.0^450, 2.0^-610 * u),
        )

        closure = CGLElectrons{Float64}(2s / a / b, 3s * (b / a)^2 / a)
        density, B = a .* n, map(x -> fill(b * x, 4), direction)
        integral(n) = s * (sum(n) * sqrt(big(square)) + 3 * sum(n .^ 3) / (4 * big(square)))
        energy = Float64(integral(n))
        @test electron_internal_energy(density, B, closure, GRID) ≈ energy rtol = 16eps()
        state = H._cgl_energy_checked(density, B, closure, GRID.dx, Val(true))
        check_bounds(state, energy, integral(abs.(n)))
    end
    # The parallel pressure has no limit where the field vanishes.
    n, B = ones(4), ntuple(_ -> zeros(4), 3)
    @test electron_internal_energy(n, B, CGLElectrons{Float64}(2, 3), GRID) == Inf
    across = CGLElectrons{Float64}(2, 0)
    @test electron_internal_energy(n, B, across, GRID) == 0
    check_bounds(H._cgl_energy_checked(n, B, across, GRID.dx, Val(true)), 0.0)
    # Two cells have the pressure 2, although the square of their field underflows.
    weak = (B[1], [2.0^-600, 2.0^-600, 0, 0], B[3])
    @test electron_internal_energy(n, weak, CGLElectrons{Float64}(2.0^601, 0), GRID) == 2
    @test electron_internal_energy(n, (B[1], n, B[3]), CGLElectrons{BigFloat}(2, 3), GRID) == 7
    @test isnan(electron_internal_energy(n, CGLElectrons{Float64}(2, 3), GRID))
end

@testset "An energy needs the pressure of evolving electrons and no other" begin
    n, B, narrow = ones(4), ntuple(_ -> ones(4), 3), FourierGrid((4,), (2.0f0,))
    energy(closure; options...) = electron_internal_energy(n, closure, GRID; options...)
    evolving, thermal, gyrotropic =
        EvolvingElectrons(), IsothermalElectrons(0.5), CGLElectrons{Float64}(2, 3)
    check_inputs(
        "use gyrotropic_electron_diagnostics" => () -> energy(EvolvingCGLElectrons()),
        "energy requires explicit stored pressure via pe=" => () -> energy(evolving),
        "must match grid precision" => () -> energy(evolving; pe = ones(Float32, 4)),
        "must be finite and nonnegative" => () -> energy(evolving; pe = -n),
        "γ must be greater than one at grid precision" =>
            () -> electron_internal_energy(
                Float32.(n),
                EvolvingElectrons(nextfloat(1.0)),
                narrow;
                pe = Float32.(n),
            ),
        "does not accept an alternate pe" => () -> energy(thermal; pe = n),
        "does not accept an alternate pe" =>
            () -> electron_internal_energy(n, B, gyrotropic, GRID; pe = n),
        "n size (3,)" => () -> electron_internal_energy(ones(3), thermal, GRID),
        "n size (3,)" => () -> electron_internal_energy(ones(3), B, gyrotropic, GRID),
        "B[3] size (3,)" => () -> electron_internal_energy(n, (n, n, ones(3)), thermal, GRID),
        "B[3] size (3,)" => () -> electron_internal_energy(n, (n, n, ones(3)), gyrotropic, GRID),
    )
end

# The field 2*cos(k*x + 0.3) consists of the mode (1, 1) and its conjugate.
@testset "A mode amplitude contains the phase of the mode" begin
    g = FourierGrid((4, 4), (1.0, 2.0))
    field = [2cos(pi / 2 * (i + j) + 0.3) for i = 0:3, j = 0:3]
    @test mode_amplitude(field, g, (1, 1)) ≈ 16cis(0.3) rtol = 16eps()
    @test mode_amplitude(field, g, (-1, -1)) ≈ 16cis(-0.3) rtol = 16eps()
    @test abs(mode_amplitude(field, g, (1, 0))) <= 64eps()
    check_inputs("does not match grid size" => () -> mode_amplitude(ones(4, 3), g, (1, 1)))
end
