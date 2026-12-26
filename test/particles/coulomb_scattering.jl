# The law of Coulomb collisions, and collisions of one population without places.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/collisions.jl")

# Collisions as in the documentation of `collide_coulomb!`: neighbours collide, and three
# particles of an odd number collide in turn, each time with half the variance.
function expected(ps, coefficient, dt, floor, rng, angle_law)
    v, w, draw = velocities(ps), big.(ps.weight), Replay(rng)
    n = length(w)
    odd = isodd(n) ? [(1, 2), (2, 3), (3, 1)] : []
    for (i, j) in [odd; [(k, k + 1) for k = 1+3isodd(n):2:n]]
        speed = max(norm(v[i] - v[j]), floor)
        variance = big(coefficient) * dt * max(w[i], w[j]) / (sum(w) / n) / speed^3
        (i, j) in odd && (variance /= 2)
        scatter!((v[i], v[j]), (big(1), big(1)), (w[i], w[j]), variance, draw; angle_law)
    end
    isempty(draw.left) || error("the source drew more numbers than the formula")
    return v
end
function compare(
    ps::ParticleSet{D,T},
    coefficient,
    dt,
    rng = Draws();
    u_floor = 1e-3,
    angle_law = :takizuka_abe,
    each = false,
    work...,
) where {D,T}
    start = deepcopy(ps)
    @test collide_coulomb!(ps, coefficient, dt; rng, u_floor, angle_law, work...) === ps
    exact = wide(() -> expected(start, T(coefficient), T(dt), T(u_floor), rng, angle_law))
    return worst(ps, exact; each)
end

const CLOUD = [[3, -2, 9], [-11, 4, 2], [8, 8, -5], [0, -6, 1], [2, 1, 13]] ./ 10

@testset "Every pair turns by the published law, $T" for T in (Float32, Float64)
    for weight in (ones(5), [1, 0.5, 2, 3, 0.7], [0, 1, 1, 0, 2]), count in (4, 5)
        cloud() = particles(T, CLOUD[1:count]; weight = weight[1:count])
        # Small angles, angles of any size, and equally likely directions only.
        for coefficient in (0.01, 1.5, 100), seed = 1:4, angle_law in (:takizuka_abe, :exact_mean)
            @test compare(cloud(), coefficient, 0.8, Draws(; seed); angle_law) <= 32
        end
        work, index_work = ntuple(_ -> zeros(T, count), 3), zeros(Int, count)
        @test compare(cloud(), 1, 1; u_floor = 2, work, index_work) <= 32
    end
end

@testset "Numbers far apart keep the angle, $T" for T in (Float32, Float64)
    # The sixth power of `e` lies outside the range of the numbers.
    e = T === Float32 ? 1e7 : 1e60
    turn(normal) = Draws(:normal => normal, :uniform => 0.3)
    function along(speed, rate, dt, rng; options...)
        pair = particles(T, [0, 0, speed / 2], [0, 0, -speed / 2])
        return compare(pair, rate, dt, rng; each = true, options...)
    end
    exact(number) = Draws(:uniform => number, :uniform => 0.3)
    exact_mean = (; angle_law = :exact_mean)
    # The rate or the cube of the speed leaves the range of the numbers, but the angle does not.
    @test along(1, e^-4, e^-4, turn(0.7)) <= 32
    @test along(1, e^-4, e^-4, exact(0.4); exact_mean...) <= 32
    @test along(e^2, e^3, e^3 / 8, turn(-0.4)) <= 32
    @test along(e^2, e^3, e^3 / 8, exact(0.8); exact_mean...) <= 32
    @test along(e^-2, e^-3, e^-3 / 8, turn(2); u_floor = e^-3) <= 32
    @test along(e^-2, e^-3, e^-3 / 8, exact(0.1); u_floor = e^-3, exact_mean...) <= 32
    # The law with the exact mean has a shorter form for collisions weaker than `eps`.
    for rate in (eps(T) / 4, prevfloat(eps(T)), eps(T), 4eps(T))
        @test along(1, rate, 1, exact(0.6); exact_mean...) <= 32
    end
    # The angle can come close to a half turn, where its tangent is large.
    for normal in (1.5, 40, -1e6)
        @test along(1, 0.9, 1, turn(normal)) <= 32
    end
    light = particles(T, [0.1, 0.2, 0.3], [0.3, -0.5, 0.1]; weight = [1, 1 / e^3])
    @test compare(light, 0.01, 1, turn(0.7)) <= 32
    # No angle, no change: the sum and difference of these numbers would lose the small ones.
    ps = particles(T, [e^2, e^-2, -0.0], [-e^-2, e^2, 1])
    start = map(copy, ps.v)
    collide_coulomb!(ps, e^3, e^3; rng = Draws(:normal => 0))
    @test ps.v == start && signbit(ps.v[3][1])
    collide_coulomb!(ps, e^3, e^3; rng = Draws(:uniform => 0), exact_mean...)
    @test ps.v == start && signbit(ps.v[3][1])
end

@testset "The mean angle is that of diffusion on a sphere" begin
    # All pairs have unit speed along the third axis, which then holds half of cosθ.
    pairs, angle_law = 40_000, :exact_mean
    for strength in (0.05, 0.5, 5)
        ps = particles(Float64, repeat([[0, 0, 0.5], [0, 0, -0.5]], pairs))
        collide_coulomb!(ps, strength, 1; rng = Draws(; seed = 11), angle_law)
        cosine = 2 .* ps.v[3][1:2:end]
        second = (3 .* cosine .^ 2 .- 1) ./ 2
        t = tanh(strength)
        # The mean of the second polynomial is exp(-6 strength) up to the third order.
        known = (exp(-2strength), (1 - t) / (1 + t) * (1 - 2t) / (1 + 2t))
        for (values, mean) in zip((cosine, second), known)
            found = sum(values) / pairs
            deviation = sqrt(sum(abs2, values .- found) / pairs^2)
            @test found ≈ mean rtol = 0 atol = 5deviation
        end
    end
    t = tanh(0.01)
    @test (1 - t) / (1 + t) * (1 - 2t) / (1 + 2t) ≈ exp(-0.06) rtol = 20 * 0.01^3
end

@testset "The law changes exactly where the variance exceeds one, $T" for T in (Float32, Float64)
    for (rate, dt) in ((1 + eps(T), 1 - eps(T) / 2), (1 + eps(T), 1 - eps(T)), (one(T), one(T)))
        # All three products are rounded to one, but only the first one exceeds it.
        rng = Draws()
        @test compare(particles(T, [0, 0, 0.5], [0, 0, -0.5]), rate, dt, rng) <= 32
        @test first(rng.record[1]) == (rate * big(dt) > 1 ? :uniform : :normal)
    end
end

@testset "Angle selection uses the original population weights, $T" for T in (Float32, Float64)
    beam(weights) =
        particles(T, [[0, 0, Int(i == 1)] for i in eachindex(weights)]; weight = weights)
    # Dividing the pair weight and the mean separately by five can
    # round the boundary to the isotropic side. Include the half-rate
    # odd triangle, and populations whose unscaled total overflows.
    for (w, edge) in (([1, 1, 5, 5], T(3)), ([1, 1, 7], T(6)))
        for scale in (one(T), ldexp(one(T), exponent(floatmax(T)) - 2))
            weights = scale .* w
            for rate in (prevfloat(edge), edge, nextfloat(edge))
                ps = beam(weights)
                rng = Draws(:normal => 0.5, :uniform => 0.0)
                collide_coulomb!(ps, rate, one(T); rng)
                @test first(rng.record[1]) == (rate <= edge ? :normal : :uniform)
                if rate == edge && iseven(length(w))
                    @test ps.v[3][1] ≈ T(0.8) rtol = 2eps(T)
                end
            end
        end
    end
    rng = Xoshiro(2)
    control = copy(rng)
    @test sort(randperm(control, 4)[1:2]) == [1, 2]
    ps = beam([1, 1, 5, 5])
    collide_coulomb!(ps, T(3), one(T); rng)
    @test ps.v[3][1] ≈ inv(1 + randn(control, T)^2) rtol = 4eps(T)

    # The normalized nonzero pair rounds from 4/3 to one subnormal
    # quantum. Supply the compensating power of two in two factors.
    tiny = nextfloat(zero(T))
    k = -exponent(tiny) - 1
    for (factor, law) in ((T(3 / 8), :normal), (T(7 / 8), :uniform))
        rng = Draws(:normal => 0.5, :uniform => 0.0)
        ps = beam(T[2tiny, 2tiny, 1.5, 1.5])
        a = ldexp(one(T), k ÷ 2)
        b = ldexp(factor, k - k ÷ 2)
        @test compare(ps, a, b, rng) <= 32
        @test first(rng.record[1]) == law
    end
    # Rounding the other way would turn a variance of about 3/4 into 5/4.
    ps = beam(T[3tiny, 3tiny, 5, 5])
    rng = Draws(:normal => 0.5, :uniform => 0.0)
    a = ldexp(T(1.25), exponent(floatmax(T)))
    b = ldexp(one(T), -exponent(tiny) - exponent(floatmax(T)) - 1)
    @test compare(ps, a, b, rng) <= 32
    @test first(rng.record[1]) == :normal
end

@testset "Exact population comparison skips large empty exponent ranges" begin
    tiny = ldexp(BigFloat(1), -10^7)
    terms = H._coulomb_weight_terms(BigFloat[tiny, 1, 1, 0])
    @test !H._coulomb_above_one((big"0.5",), BigFloat(1), 4, BigFloat(1), terms)
    @test H._coulomb_above_one((nextfloat(big"0.5"),), BigFloat(1), 4, BigFloat(1), terms)
end

@testset "Unequal weights accept with the ratio of the weights" begin
    for (light, heavy) in ((0.24, 0.26), (0.26, 0.24))
        ps = particles(Float64, [0, 0, 1], [0, 0, -1]; weight = [4, 1])
        # The first uniform number is the angle around the axis.
        chosen = (:normal => 1, :uniform => 0, :uniform => light, :uniform => heavy)
        collide_coulomb!(ps, 1, 1; rng = Draws(chosen...))
        @test (ps.v[3][1] != 1, ps.v[3][2] != -1) == (light < 1 / 4, true)
    end
end

@testset "Unequal weights below one uniform digit, $T" for T in (Float32, Float64)
    # The first interval of Draws has width eps(T). Its first 1/256 must
    # accept. Both orderings use the other marker's draw to subdivide it.
    light = eps(T) / 256
    for reversed in (false, true), extra in (0.0, 1 / 256, 0.5)
        pair = reversed ? (light, one(T)) : (one(T), light)
        draws = reversed ? (extra, 0.0) : (0.0, extra)
        rng = Draws(:uniform => 0.5, :uniform => 0, :uniform => draws[1], :uniform => draws[2])
        ps = particles(T, [0, 0, 1], [0, 0, 0]; weight = pair)
        collide_coulomb!(ps, 2, 1; rng)
        heavy = reversed ? 2 : 1
        @test (ps.v[3][heavy] == 0.5) == iszero(extra)
        @test ps.v[3][3-heavy] == 0.5
        @test length(rng.record) == 4
    end

    # The uniform interval containing 1/3 is only partly accepted. Its
    # exact accepted fraction is either 1/3 or 2/3, depending on the radix.
    start = fld(1 << (precision(T) - 1), 3) * eps(T)
    for tail in (0.25, 0.75)
        rng = Draws(:uniform => start, :uniform => tail)
        @test H._coulomb_weight_updates(rng, T(3), one(T)) == (tail < 0.5, true)
    end

    # The true quotient underflows. An all-zero prefix can still resolve
    # it in favour of a kick, and one nonzero earlier digit rejects it.
    lo, hi = nextfloat(zero(T)), ldexp(one(T), 8)
    @test iszero(lo / hi)
    count = cld(exponent(hi) - exponent(lo), precision(T) - 1)
    prefix = fill(:uniform => 0.0, count)
    rng = Draws(prefix...)
    @test H._coulomb_weight_updates(rng, hi, lo) == (true, true)
    @test length(rng.record) == count
    prefix[3] = :uniform => 0.5
    @test H._coulomb_weight_updates(Draws(prefix...), lo, hi) == (true, false)
end

@testset "The mean weight keeps the share of many light particles" begin
    exact(w) = sum(Rational{BigInt}, w) / length(w) / Rational{BigInt}(maximum(w))
    for w in (Float32[1; fill(2.0f0^-26, 5000)], Float16[8; fill(0.001, 3000)], [3.0, 0, 1])
        @test H._coulomb_normalized_mean(w, maximum(w)) ≈ exact(w) rtol = 2eps()
    end
    setprecision(BigFloat, 12) do
        w = BigFloat[1; fill(big(2.0)^-13, 5000)]
        # Half a unit of the last of 12 digits.
        @test abs(Rational{BigInt}(H._coulomb_normalized_mean(w, w[1])) / exact(w) - 1) <= 2^-12
        ps = ParticleSet{1,BigFloat}(2)
        ps.v[1] .= (1, -1)
        collide_coulomb!(ps, 100, 1; rng = Xoshiro(3))
        @test ps.v[1] == -reverse(ps.v[1]) && abs(ps.v[1][1]) < 1
    end
end

@testset "Without rate, time, weight or partner nothing is drawn" begin
    rng = Draws()
    pair(weight = 1) = particles(Float64, [1, 0, 0], [0, 1, 0]; weight)
    for (ps, rate, dt) in ((pair(), 0, 1), (pair(), 1, 0), (pair(0), 1, 1))
        start = contents(ps)
        @test contents(collide_coulomb!(ps, rate, dt; rng)) == start
    end
    collide_coulomb!(particles(Float64, [1, 0, 0]), 1, 1; rng)
    collide_coulomb!(particles(Float64, [1, 2, 0], [1, 2, 0]), 1, 1; rng)
    @test isempty(rng.record)
end

@testset "Refused collisions change nothing" begin
    pair(a = [1, 0, 0], b = [0, 1, 0]; weight = 1) = particles(Float64, a, b; weight)
    collide(rate = 1, dt = 1; options...) =
        ps -> collide_coulomb!(ps, rate, dt; rng = Draws(), options...)
    M, space = floatmax(), ntuple(_ -> zeros(2), 3)
    shared = pair()
    (; x, v, weight, id, tag, q, m) = pair()
    overlapping = ParticleSet{1,Float64}(x, (v[1], v[1], v[2]), weight, id, tag, q, m)
    check_unchanged(
        "gcoeff must be finite and non-negative" => (collide(-1), pair()),
        "dt must be finite and non-negative" => (collide(1, -1), pair()),
        "u_floor must be finite and positive" => (collide(; u_floor = 0), pair()),
        "angle_law must be :takizuka_abe or :exact_mean" => (collide(; angle_law = :nanbu), pair()),
        "particle 2 velocity component 1 must be finite" =>
            (collide(), pair([1, 0, 0], [NaN, 0, 0])),
        "particle 1 weight must be finite" => (collide(), pair(; weight = [-1, 1])),
        "below the normalized numeric range" => (collide(), pair(; weight = [1e-200, 1e200])),
        "relative velocity exceeds" => (collide(), pair([M, 0, 0], [-M, 0, 0])),
        "relative speed exceeds" => (collide(), pair([0.9M, 0.9M, 0], [0, 0, 0])),
        # The difference of the velocities turns from the second axis to the first one.
        "scattered velocity must be finite" => (
            collide(M, M; rng = Draws(:normal => sqrt(0.8^3 * M), :uniform => 0.25)),
            pair([0.9M, 0.4M, 0], [0.9M, -0.4M, 0]),
        ),
        "sampled scattering angle must be finite" =>
            (collide(; rng = Draws(:normal => Inf)), pair()),
        "index_work must be an AbstractVector{Int}" => (collide(; index_work = zeros(2)), pair()),
        "index_work axes" => (collide(; index_work = [1]), pair()),
        "index_work must not alias particle" =>
            (collide(; index_work = reinterpret(Int, shared.weight)), shared),
        "index_work must not alias work[2]" =>
            (collide(; index_work = reinterpret(Int, space[2]), work = space), pair()),
        "work must be a 3-tuple" => (collide(; work = space[1:2]), pair()),
        "work[2] must be an AbstractVector" =>
            (collide(; work = (space[1], [1, 2], space[3])), pair()),
        "work[3] axes" => (collide(; work = (space[1:2]..., zeros(3))), pair()),
        "work must not alias particle storage" =>
            (collide(; work = (space[1:2]..., shared.v[1])), shared),
        "work components must not alias" => (collide(; work = space[[1, 2, 1]]), pair()),
        "must support ordinary writes" => (collide(; work = (1.0:2.0, space[2:3]...)), pair()),
        "indices must be distinct and stable" =>
            (collide(; work = (view(zeros(2), [1, 1]), space[2:3]...)), pair()),
        "must not overlap other components" => (collide(), overlapping),
    )
end

@testset "Collisions with given work arrays allocate nothing, $T" for T in (Float32, Float64)
    ps = particles(T, CLOUD)
    options = (; rng = Xoshiro(1), work = ntuple(_ -> zeros(T, 5), 3), index_work = zeros(Int, 5))
    @test allocations(collide_coulomb!, ps, 0.1, 0.1; options...) == 0
    angle_law = :exact_mean
    @test allocations(collide_coulomb!, ps, 0.1, 0.1; options..., angle_law) == 0
end
