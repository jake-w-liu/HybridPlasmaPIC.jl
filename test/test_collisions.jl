# BGK collision operator (§3.3 / §21.5): conservation, isotropization, and
# Maxwellianization. Oracles are the analytic conservation laws (Σ w v, Σ w |v|²)
# and the qualitative relaxation behavior (anisotropy → 0, kurtosis → Maxwellian).

using HybridPlasmaPIC, Test, Random, Statistics

struct ZeroBGKRNG <: AbstractRNG end
Random.rand(::ZeroBGKRNG, ::Type{Float64}) = 0.0
Random.randn(::ZeroBGKRNG, ::Type{Float64}) = 0.0

mutable struct TinyBGKRNG <: AbstractRNG
    draw::Int
end
Random.rand(::TinyBGKRNG, ::Type{Float64}) = 0.0
function Random.randn(rng::TinyBGKRNG, ::Type{Float64})
    rng.draw += 1
    return isodd(rng.draw) ? 1.0e-200 : -1.0e-200
end

mutable struct SubnormalBGKRNG <: AbstractRNG
    draw::Int
end
Random.rand(::SubnormalBGKRNG, ::Type{Float64}) = 0.0
function Random.randn(rng::SubnormalBGKRNG, ::Type{Float64})
    rng.draw += 1
    # With vth = 1e154/√3, this rounds each sampled deviation to √(min subnormal).
    value = sqrt(nextfloat(0.0)) / (1.0e154 / sqrt(3.0))
    return isodd(rng.draw) ? value : -value
end

mutable struct InvalidNeutralRNG <: AbstractRNG
    normal_draw::Int
end
Random.rand(::InvalidNeutralRNG, ::Type{Float64}) = 0.0
function Random.randn(rng::InvalidNeutralRNG, ::Type{Float64})
    rng.normal_draw += 1
    return rng.normal_draw == 4 ? Inf : 0.0
end

mutable struct InvalidCoulombRNG <: AbstractRNG
    inner::MersenneTwister
    normal_draw::Int
end
Random.rand(rng::InvalidCoulombRNG, args...) = rand(rng.inner, args...)
Random.rand(rng::InvalidCoulombRNG, sampler::Random.LessThan) = rand(rng.inner, sampler)
Random.rand(rng::InvalidCoulombRNG, ::Type{Float64}) = rand(rng.inner, Float64)
function Random.randn(rng::InvalidCoulombRNG, ::Type{Float64})
    rng.normal_draw += 1
    return rng.normal_draw == 2 ? Inf : randn(rng.inner)
end

struct NearRangeCoulombRNG <: AbstractRNG
    inner::MersenneTwister
end
Random.rand(rng::NearRangeCoulombRNG, args...) = rand(rng.inner, args...)
Random.rand(rng::NearRangeCoulombRNG, sampler::Random.LessThan) = rand(rng.inner, sampler)
Random.rand(rng::NearRangeCoulombRNG, ::Type{Float64}) = rand(rng.inner, Float64)
Random.randn(::NearRangeCoulombRNG, ::Type{Float64}) = 1.0e154

struct Fixed08RNG <: AbstractRNG end
Random.rand(::Fixed08RNG, ::Type{Float64}) = 0.8
Random.randn(::Fixed08RNG, ::Type{Float64}) = 0.0

# Whole-set weighted totals: momentum (3-vec) and kinetic energy Σ w |v|².
function set_totals(ps)
    w = ps.weight
    vx, vy, vz = ps.v
    px = sum(w .* vx)
    py = sum(w .* vy)
    pz = sum(w .* vz)
    E = sum(@. w * (vx^2 + vy^2 + vz^2))
    return (px, py, pz), E
end

# Per-component weighted variance about the weighted mean (∝ temperature).
function comp_temp(ps, c)
    w = ps.weight
    vc = ps.v[c]
    W = sum(w)
    u = sum(w .* vc) / W
    return sum(@. w * (vc - u)^2) / W
end

# Excess kurtosis of an (unweighted) velocity component: 0 for a Gaussian.
function excess_kurtosis(v)
    μ = mean(v)
    σ2 = mean((v .- μ) .^ 2)
    m4 = mean((v .- μ) .^ 4)
    return m4 / σ2^2 - 3
end

@testset "BGK-001 momentum & energy conservation" begin
    T = Float64
    N = 20_000
    rng = MersenneTwister(2024)
    ps = ParticleSet{1,T}(N)
    # Drifting bi-Maxwellian + nonuniform weights (conservation must be weighted).
    load_maxwellian!(ps, rng, (0.4, -0.3, 0.2), (1.0, 1.6, 0.7))
    for p = 1:N
        ps.weight[p] = 0.5 + rand(rng)            # heterogeneous weights
    end

    P0, E0 = set_totals(ps)
    collide_bgk!(ps, 5.0, 0.1; rng = MersenneTwister(99))   # νdt = 0.5 → ~39% scatter
    P1, E1 = set_totals(ps)

    scale = sqrt(P0[1]^2 + P0[2]^2 + P0[3]^2) + 1.0
    @test abs(P1[1] - P0[1]) / scale < 1e-10
    @test abs(P1[2] - P0[2]) / scale < 1e-10
    @test abs(P1[3] - P0[3]) / scale < 1e-10
    @test abs(E1 - E0) / E0 < 1e-10
end

@testset "BGK-002 conservation with uniform weights & large νdt" begin
    T = Float64
    N = 20_000
    rng = MersenneTwister(7)
    ps = ParticleSet{2,T}(N)
    load_maxwellian!(ps, rng, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    P0, E0 = set_totals(ps)
    # Large νdt → almost all particles scatter (Pcoll ≈ 0.993); still exact.
    collide_bgk!(ps, 100.0, 0.05; rng = MersenneTwister(123))
    P1, E1 = set_totals(ps)
    @test abs(P1[1] - P0[1]) < 1e-9 && abs(P1[2] - P0[2]) < 1e-9 && abs(P1[3] - P0[3]) < 1e-9
    @test abs(E1 - E0) / E0 < 1e-10
end

@testset "BGK conserves energy when selected subset is cold" begin
    T = Float64
    ps = ParticleSet{1,T}(3)
    ps.v[1] .= T[0.0, 0.0, 10.0]
    P0, E0 = set_totals(ps)
    collide_bgk!(ps, 1.0, 1.0; rng = MersenneTwister(4))
    P1, E1 = set_totals(ps)
    @test all(P1[c] ≈ P0[c] for c = 1:3)
    @test E1 ≈ E0 rtol = 1e-14 atol = 1e-14
end

@testset "BGK conserves energy after a zero-variance random draw" begin
    ps = ParticleSet{1,Float64}(2)
    ps.weight .= (1.0, 3.0)
    ps.v[1] .= (-2.0, 4.0)
    ps.v[2] .= (1.0, -1.0)
    ps.v[3] .= (0.5, 2.0)
    P0, E0 = set_totals(ps)

    collide_bgk!(ps, 1.0, 1000.0; rng = ZeroBGKRNG())

    P1, E1 = set_totals(ps)
    @test all(isapprox(P1[c], P0[c]; rtol = 1e-14, atol = 1e-14) for c = 1:3)
    @test E1 ≈ E0 rtol = 1e-14 atol = 1e-14
    @test all(isfinite, Iterators.flatten(ps.v))
end

@testset "BGK stages a no-op when sampled variance underflows" begin
    ps = ParticleSet{1,Float64}(3)
    ps.v[1] .= (-1.0, 0.0, 1.0)
    snap = map(copy, ps.v)
    P0, E0 = set_totals(ps)

    collide_bgk!(ps, 1.0, 1000.0; rng = TinyBGKRNG(0))

    P1, E1 = set_totals(ps)
    @test all(isapprox(P1[c], P0[c]; rtol = 1e-14, atol = 1e-14) for c = 1:3)
    @test E1 ≈ E0 rtol = 1e-14 atol = 1e-14
    @test all(ps.v[c] == snap[c] for c = 1:3)
end

@testset "BGK-003 isotropization of a bi-Maxwellian" begin
    T = Float64
    N = 20_000
    rng = MersenneTwister(31)
    ps = ParticleSet{1,T}(N)
    # Strongly anisotropic: Tx ≫ Ty,Tz.
    load_maxwellian!(ps, rng, (0.0, 0.0, 0.0), (2.0, 0.5, 0.5))

    function anisotropy(ps)
        Tx = comp_temp(ps, 1)
        Tperp = (comp_temp(ps, 2) + comp_temp(ps, 3)) / 2
        return (Tx - Tperp) / (Tx + Tperp)
    end

    A = Float64[anisotropy(ps)]
    crng = MersenneTwister(555)
    for _ = 1:60
        collide_bgk!(ps, 1.0, 0.2; rng = crng)    # νdt = 0.2 per step
        push!(A, anisotropy(ps))
    end
    # initial anisotropy clearly nonzero; decays monotonically toward 0
    @test A[1] > 0.5
    @test A[end] < 0.05
    @test A[end] < A[1]
    # monotone-ish decrease: every block-average shrinks
    @test mean(A[2:11]) > mean(A[21:30]) > mean(A[end-9:end])
end

@testset "BGK-004 two-beam relaxes toward Maxwellian (kurtosis → 0)" begin
    T = Float64
    N = 20_000
    rng = MersenneTwister(101)
    ps = ParticleSet{1,T}(N)
    # Two counter-streaming cold-ish beams in vx → strongly NON-Gaussian (bimodal,
    # negative excess kurtosis). vy,vz thermal.
    half = N ÷ 2
    for p = 1:N
        ps.v[1][p] = (p <= half ? -1.5 : 1.5) + 0.25 * randn(rng)
        ps.v[2][p] = randn(rng)
        ps.v[3][p] = randn(rng)
    end

    k0 = excess_kurtosis(ps.v[1])
    crng = MersenneTwister(777)
    ks = Float64[k0]
    for _ = 1:40
        collide_bgk!(ps, 1.0, 0.25; rng = crng)
        push!(ks, excess_kurtosis(ps.v[1]))
    end
    # bimodal beams start with large negative excess kurtosis; relaxes toward 0
    @test k0 < -0.8
    @test abs(ks[end]) < 0.1
    @test abs(ks[end]) < abs(k0)
end

@testset "BGK-005 no-op edge cases" begin
    T = Float64
    rng = MersenneTwister(1)
    ps = ParticleSet{1,T}(1000)
    load_maxwellian!(ps, rng, (0.1, 0.0, 0.0), (1.0, 1.0, 1.0))
    snap = (copy(ps.v[1]), copy(ps.v[2]), copy(ps.v[3]))
    collide_bgk!(ps, 0.0, 0.1)            # ν = 0 → untouched
    @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    collide_bgk!(ps, 5.0, 0.0)            # dt = 0 → untouched
    @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    @test_throws ArgumentError collide_bgk!(ps, -1.0, 0.1)
    @test_throws ArgumentError collide_bgk!(ps, 1.0, -0.1)
    @test_throws ArgumentError collide_bgk!(ps, Inf, 0.1)
    @test_throws ArgumentError collide_bgk!(ps, 1.0, Inf)
    @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]

    original_weight = ps.weight[2]
    for bad_weight in (-1.0, Inf, NaN)
        ps.weight[2] = bad_weight
        @test_throws ArgumentError collide_bgk!(ps, 1.0, 0.1)
        @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    end
    ps.weight[2] = original_weight
    ps.v[2][2] = Inf
    badsnap = map(copy, ps.v)
    @test_throws ArgumentError collide_bgk!(ps, 1.0, 0.1)
    @test all(isequal(ps.v[c], badsnap[c]) for c = 1:3)
    ps.v[2][2] = snap[2][2]

    # single particle: no fluctuation to relax → no-op, no error
    ps1 = ParticleSet{1,T}(1)
    ps1.v[1][1] = 0.7
    collide_bgk!(ps1, 10.0, 1.0)
    @test ps1.v[1][1] == 0.7
end

@testset "BGK normalizes huge weights and stages sampled updates" begin
    ps = ParticleSet{1,Float64}(2)
    fill!(ps.weight, floatmax(Float64))
    ps.v[1] .= (-1.0, 1.0)
    work = map(similar, ps.v)

    collide_bgk!(ps, 1.0, 1000.0; rng = ZeroBGKRNG(), work)
    @test sum(ps.v[1]) == 0.0
    @test sum(abs2, ps.v[1]) ≈ 2.0
    @test all(iszero, ps.v[2])
    @test all(iszero, ps.v[3])

    ps.v[1] .= (-1.0, 1.0)
    snap = map(copy, ps.v)
    @test_throws ArgumentError collide_bgk!(ps, 1.0, 1000.0; rng = InvalidNeutralRNG(0), work)
    @test all(ps.v[c] == snap[c] for c = 1:3)

    alloc_ps = ParticleSet{1,Float64}(32)
    alloc_ps.v[1] .= range(-1.0, 1.0; length = 32)
    alloc_work = map(similar, alloc_ps.v)
    selection_work = falses(32)
    alloc_rng = MersenneTwister(17)
    collide_bgk!(alloc_ps, 10.0, 1.0; rng = alloc_rng, work = alloc_work, selection_work)
    bytes = @allocated collide_bgk!(
        alloc_ps,
        10.0,
        1.0;
        rng = alloc_rng,
        work = alloc_work,
        selection_work,
    )
    @test bytes == 0
    alloc_snap = map(copy, alloc_ps.v)
    @test_throws DimensionMismatch collide_bgk!(
        alloc_ps,
        10.0,
        1.0;
        work = alloc_work,
        selection_work = falses(31),
    )
    @test all(alloc_ps.v[c] == alloc_snap[c] for c = 1:3)

    cross_work = map(similar, alloc_ps.v)
    foreach(v -> fill!(v, 1.25), cross_work)
    cross_snap = map(copy, cross_work)
    selection_alias = view(reinterpret(Bool, cross_work[1]), 1:nparticles(alloc_ps))
    @test Base.mightalias(selection_alias, cross_work[1])
    @test_throws ArgumentError collide_bgk!(
        alloc_ps,
        10.0,
        1.0;
        work = cross_work,
        selection_work = selection_alias,
    )
    @test all(cross_work[c] == cross_snap[c] for c = 1:3)
    @test all(alloc_ps.v[c] == alloc_snap[c] for c = 1:3)
end

@testset "BGK weighted variance avoids unweighted square overflow" begin
    ps = ParticleSet{1,Float64}(2)
    ps.weight .= (1.0, 1.0e-300)
    ps.v[1] .= (0.0, 1.0e200)
    momentum0 = sum(ps.weight[p] * ps.v[1][p] for p = 1:2)
    energy0 = sum((sqrt(ps.weight[p]) * ps.v[1][p])^2 for p = 1:2)

    collide_bgk!(ps, 1.0, 1000.0; rng = ZeroBGKRNG(), work = map(similar, ps.v))

    momentum1 = sum(ps.weight[p] * ps.v[1][p] for p = 1:2)
    energy1 = sum((sqrt(ps.weight[p]) * ps.v[1][p])^2 for p = 1:2)
    @test all(isfinite, Iterators.flatten(ps.v))
    @test momentum1 ≈ momentum0 rtol = 1.0e-14
    @test energy1 ≈ energy0 rtol = 1.0e-14

    averaged = ParticleSet{1,Float64}(1000)
    averaged.v[1][end] = 1.0e155
    function weighted_mean_and_variance(v, w)
        total_weight = sum(BigFloat(wp) for wp in w)
        μ = sum(BigFloat(w[p]) * BigFloat(v[p]) for p in eachindex(v)) / total_weight
        variance = sum(BigFloat(w[p]) * (BigFloat(v[p]) - μ)^2 for p in eachindex(v)) / total_weight
        return μ, variance
    end
    mean0, variance0 = weighted_mean_and_variance(averaged.v[1], averaged.weight)

    collide_bgk!(averaged, 1.0, 1000.0; rng = ZeroBGKRNG(), work = map(similar, averaged.v))

    mean1, variance1 = weighted_mean_and_variance(averaged.v[1], averaged.weight)
    @test all(isfinite, Iterators.flatten(averaged.v))
    @test mean1 ≈ mean0 rtol = 1.0e-14
    @test variance1 ≈ variance0 rtol = 1.0e-14

    subnormal = ParticleSet{1,Float64}(1025)
    subnormal.weight[end] = nextfloat(0.0)
    subnormal.v[1][end] = 1.0e307
    mean0, variance0 = weighted_mean_and_variance(subnormal.v[1], subnormal.weight)

    collide_bgk!(subnormal, 1.0, 1000.0; rng = ZeroBGKRNG(), work = map(similar, subnormal.v))

    mean1, variance1 = weighted_mean_and_variance(subnormal.v[1], subnormal.weight)
    @test all(isfinite, Iterators.flatten(subnormal.v))
    @test mean1 ≈ mean0 rtol = 1.0e-12
    @test variance1 ≈ variance0 rtol = 1.0e-12

    opposite = ParticleSet{1,Float64}(2)
    opposite.weight .= (1.0, nextfloat(0.0))
    opposite.v[1] .= (-1.0e308, 1.0e308)
    opposite_snap = map(copy, opposite.v)
    mean0, variance0 = weighted_mean_and_variance(opposite.v[1], opposite.weight)

    collide_bgk!(opposite, 1.0, 1000.0; rng = ZeroBGKRNG(), work = map(similar, opposite.v))

    mean1, variance1 = weighted_mean_and_variance(opposite.v[1], opposite.weight)
    @test all(opposite.v[c] == opposite_snap[c] for c = 1:3)
    @test mean1 == mean0
    @test variance1 == variance0

    min_variance = ParticleSet{1,Float64}(4)
    amplitude = sqrt(nextfloat(0.0))
    min_variance.v[1] .= (-amplitude, amplitude, -amplitude, amplitude)
    min_variance_snap = map(copy, min_variance.v)
    mean0, variance0 = weighted_mean_and_variance(min_variance.v[1], min_variance.weight)

    collide_bgk!(min_variance, 1.0, 1000.0; rng = ZeroBGKRNG(), work = map(similar, min_variance.v))

    mean1, variance1 = weighted_mean_and_variance(min_variance.v[1], min_variance.weight)
    @test all(min_variance.v[c] == min_variance_snap[c] for c = 1:3)
    @test mean1 == mean0
    @test variance1 == variance0

    subnormal_sample = ParticleSet{1,Float64}(2)
    subnormal_sample.v[1] .= (-1.0e154, 1.0e154)
    subnormal_sample_snap = map(copy, subnormal_sample.v)
    collide_bgk!(
        subnormal_sample,
        1.0,
        1000.0;
        rng = SubnormalBGKRNG(0),
        work = map(similar, subnormal_sample.v),
    )
    @test all(subnormal_sample.v[c] == subnormal_sample_snap[c] for c = 1:3)

    unrepresentable_weight = ParticleSet{1,Float64}(2)
    unrepresentable_weight.weight .= (floatmax(Float64), nextfloat(0.0))
    unrepresentable_weight.v[1] .= (0.0, 1.0e308)
    unrepresentable_snap = map(copy, unrepresentable_weight.v)
    @test_throws ArgumentError collide_bgk!(unrepresentable_weight, 1.0, 1000.0; rng = ZeroBGKRNG())
    @test all(unrepresentable_weight.v[c] == unrepresentable_snap[c] for c = 1:3)

    dominant_new_weight = ParticleSet{1,Float64}(2)
    dominant_new_weight.weight .= (1.0e-130, 1.0)
    dominant_new_weight.v[1] .= (2.4e142, -1.4e93)
    mean0, variance0 =
        weighted_mean_and_variance(dominant_new_weight.v[1], dominant_new_weight.weight)
    energy0 = variance0 + mean0^2

    collide_bgk!(dominant_new_weight, 1.0, 1000.0; rng = MersenneTwister(9))

    mean1, variance1 =
        weighted_mean_and_variance(dominant_new_weight.v[1], dominant_new_weight.weight)
    energy1 = variance1 + mean1^2
    @test all(isfinite, Iterators.flatten(dominant_new_weight.v))
    @test mean1 ≈ mean0 rtol = 1.0e-14
    @test energy1 ≈ energy0 rtol = 1.0e-14
end

# ---- Takizuka-Abe binary Coulomb collisions (collide_coulomb!) ----------------
# Oracles: exact per-pair (hence whole-set) momentum + energy conservation for EQUAL
# weights (pure rotation about the pair midpoint); conservation in EXPECTATION for
# unequal weights (Higginson et al. 2020 rejection scheme); relaxation rate independent
# of the macro-weight distribution; isotropization monotone in collisionality (isotropic
# large-angle fallback); odd-N triplet so every particle collides at the nominal rate.

@testset "TA-001 Coulomb momentum & energy conservation (equal weights: exact)" begin
    T = Float64
    N = 20_000
    rng = MersenneTwister(2024)
    ps = ParticleSet{1,T}(N)
    load_maxwellian!(ps, rng, (0.4, -0.3, 0.2), (1.0, 1.6, 0.7))
    fill!(ps.weight, 1.0)                         # equal weights ⇒ both partners always
    # accept their update ⇒ each pair is a pure midpoint rotation ⇒ exact conservation
    P0, E0 = set_totals(ps)
    crng = MersenneTwister(99)
    for _ = 1:20
        collide_coulomb!(ps, 0.8, 0.05; rng = crng)
    end
    P1, E1 = set_totals(ps)

    scale = sqrt(P0[1]^2 + P0[2]^2 + P0[3]^2) + 1.0
    @test abs(P1[1] - P0[1]) / scale < 1e-10       # midpoint update ⇒ exact momentum
    @test abs(P1[2] - P0[2]) / scale < 1e-10
    @test abs(P1[3] - P0[3]) / scale < 1e-10
    @test abs(E1 - E0) / E0 < 1e-10                # pure rotation |g'|=|g| ⇒ exact energy
end

@testset "TA-001b Coulomb conservation in expectation (unequal weights)" begin
    # With unequal weights the rejection scheme (Higginson, Holod & Link 2020) conserves
    # Σwv and Σw|v|² in EXPECTATION only; each run's drift is a zero-mean random walk.
    # Measured over the 8 pinned collision seeds below (deterministic): per-run dE/E0
    # std = 4.4e-4, max |dE/E0| = 9.3e-4, max component |dP|/scale = 3.8e-3;
    # mean dE/E0 = -1.7e-4 (1.1 SE from zero), mean dPx/scale = +2.1e-4 (0.6 SE).
    # Bounds: per-run ≥ 3.2x the measured max; means ≈ 3.6-3.9x the measured SE.
    T = Float64
    N = 20_000
    dEs = Float64[]
    dPxs = Float64[]
    dPmaxs = Float64[]
    for seed = 1:8
        ps = ParticleSet{1,T}(N)
        rng = MersenneTwister(2024)
        load_maxwellian!(ps, rng, (0.4, -0.3, 0.2), (1.0, 1.6, 0.7))
        for p = 1:N
            ps.weight[p] = 0.5 + rand(rng)        # heterogeneous weights
        end
        P0, E0 = set_totals(ps)
        crng = MersenneTwister(1000 + seed)
        for _ = 1:20
            collide_coulomb!(ps, 0.8, 0.05; rng = crng)
        end
        P1, E1 = set_totals(ps)
        scale = sqrt(P0[1]^2 + P0[2]^2 + P0[3]^2) + 1.0
        push!(dEs, (E1 - E0) / E0)
        push!(dPxs, (P1[1] - P0[1]) / scale)
        push!(dPmaxs, maximum(abs.(P1 .- P0)) / scale)
    end
    @test maximum(abs.(dEs)) < 3e-3                # per-run energy drift bounded
    @test maximum(dPmaxs) < 1.2e-2                 # per-run momentum drift bounded
    @test abs(mean(dEs)) < 6e-4                    # conserved in expectation (energy)
    @test abs(mean(dPxs)) < 1.2e-3                 # conserved in expectation (momentum)
end

@testset "TA-002 Coulomb isotropization of a bi-Maxwellian" begin
    T = Float64
    N = 20_000
    rng = MersenneTwister(31)
    ps = ParticleSet{1,T}(N)
    load_maxwellian!(ps, rng, (0.0, 0.0, 0.0), (2.0, 0.5, 0.5))   # Tx ≫ Ty,Tz
    fill!(ps.weight, 1.0)

    aniso(ps) = (Tx = comp_temp(ps, 1);
    Tperp = (comp_temp(ps, 2) + comp_temp(ps, 3)) / 2;
    (Tx - Tperp) / (Tx + Tperp))
    _, E0 = set_totals(ps)
    A = Float64[aniso(ps)]
    crng = MersenneTwister(555)
    for _ = 1:150
        collide_coulomb!(ps, 10.0, 0.05; rng = crng)
        push!(A, aniso(ps))
    end
    _, E1 = set_totals(ps)
    # anisotropy relaxes toward isotropy (speed-dependent Coulomb rate)
    @test A[1] > 0.5
    @test A[end] < 0.1
    @test mean(A[2:16]) > mean(A[end-14:end])      # decreasing
    @test abs(E1 - E0) / E0 < 1e-10                # energy conserved throughout relaxation
end

@testset "TA-003 Coulomb edge cases, validation & determinism" begin
    T = Float64
    rng = MersenneTwister(1)
    ps = ParticleSet{1,T}(1000)
    load_maxwellian!(ps, rng, (0.1, 0.0, 0.0), (1.0, 1.0, 1.0))
    fill!(ps.weight, 1.0)
    snap = (copy(ps.v[1]), copy(ps.v[2]), copy(ps.v[3]))
    collide_coulomb!(ps, 0.0, 0.1)                 # gcoeff = 0 → untouched
    @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    collide_coulomb!(ps, 5.0, 0.0)                 # dt = 0 → untouched
    @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    @test_throws ArgumentError collide_coulomb!(ps, -1.0, 0.1)
    @test_throws ArgumentError collide_coulomb!(ps, 1.0, -0.1)
    @test_throws ArgumentError collide_coulomb!(ps, Inf, 0.1)
    @test_throws ArgumentError collide_coulomb!(ps, 1.0, Inf)
    @test_throws ArgumentError collide_coulomb!(ps, 1.0, 0.1; u_floor = 0.0)
    @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    original_weight = ps.weight[2]
    for bad_weight in (-1.0, Inf, NaN)
        ps.weight[2] = bad_weight
        @test_throws ArgumentError collide_coulomb!(ps, 1.0, 0.1)
        @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    end
    ps.weight[2] = original_weight
    ps.v[3][2] = Inf
    badsnap = map(copy, ps.v)
    @test_throws ArgumentError collide_coulomb!(ps, 1.0, 0.1)
    @test all(isequal(ps.v[c], badsnap[c]) for c = 1:3)
    ps.v[3][2] = snap[3][2]
    # single particle: no pair → no-op, no error
    ps1 = ParticleSet{1,T}(1)
    ps1.v[1][1] = 0.7
    collide_coulomb!(ps1, 10.0, 1.0)
    @test ps1.v[1][1] == 0.7
    # deterministic for a fixed rng
    pa = ParticleSet{1,T}(2000)
    load_maxwellian!(pa, MersenneTwister(5), (0.0, 0.0, 0.0), (1.3, 0.6, 0.6))
    fill!(pa.weight, 1.0)
    pb = ParticleSet{1,T}(2000)
    load_maxwellian!(pb, MersenneTwister(5), (0.0, 0.0, 0.0), (1.3, 0.6, 0.6))
    fill!(pb.weight, 1.0)
    for _ = 1:5
        collide_coulomb!(pa, 2.0, 0.05; rng = MersenneTwister(42))
    end
    for _ = 1:5
        collide_coulomb!(pb, 2.0, 0.05; rng = MersenneTwister(42))
    end
    @test pa.v[1] == pb.v[1] && pa.v[2] == pb.v[2] && pa.v[3] == pb.v[3]
end

@testset "Coulomb extreme scales, transactionality, and reusable work" begin
    function scaled_pair(gc, dt, g)
        ps = ParticleSet{1,Float64}(2)
        ps.v[1] .= (0.0, g)
        collide_coulomb!(
            ps,
            gc,
            dt;
            rng = MersenneTwister(71),
            u_floor = 1.0e-250,
            work = map(similar, ps.v),
            index_work = Vector{Int}(undef, 2),
        )
        return map(v -> v ./ g, ps.v)
    end

    baseline = scaled_pair(0.1, 1.0, 1.0)
    for (gc, dt) in ((1.0e300, 1.0e100), (1.0e-300, 1.0e-100))
        g = exp((log(gc) + log(dt) - log(0.1)) / 3)
        extreme = scaled_pair(gc, dt, g)
        @test maximum(abs, reduce(vcat, extreme) .- reduce(vcat, baseline)) < 1.0e-12
    end

    unit = ParticleSet{1,Float64}(4)
    huge = ParticleSet{1,Float64}(4)
    for ps in (unit, huge)
        ps.v[1] .= (-1.0, -0.2, 0.4, 1.5)
        ps.v[2] .= (0.2, 0.1, -0.3, 0.7)
    end
    fill!(unit.weight, 1.0)
    fill!(huge.weight, floatmax(Float64))
    collide_coulomb!(unit, 2.0, 0.05; rng = MersenneTwister(42))
    collide_coulomb!(huge, 2.0, 0.05; rng = MersenneTwister(42))
    @test all(unit.v[c] == huge.v[c] for c = 1:3)

    midpoint = ParticleSet{1,Float64}(2)
    midpoint.v[1] .= (9.0e307, 1.0e308)
    midpoint0 = map(copy, midpoint.v)
    collide_coulomb!(midpoint, 1.0, 1.0; rng = MersenneTwister(1))
    @test all(isfinite, Iterators.flatten(midpoint.v))
    # The variance underflows in Float64, but its square root produces finite
    # transverse kicks. Replay the random events and use independent high-
    # precision trigonometry, rather than requiring those kicks to vanish.
    reference_rng = MersenneTwister(1)
    i, j = randperm(reference_rng, 2)
    draw = randn(reference_rng, Float64)
    phase = (2Float64(pi)) * rand(reference_rng, Float64)
    sp, cp = sincos(phase)
    transverse = setprecision(BigFloat, 4096) do
        g = BigFloat(midpoint0[1][i]) - BigFloat(midpoint0[1][j])
        theta = 2atan(BigFloat(draw) / sqrt(abs(g)^3))
        (g * BigFloat(sp) * sin(theta) / 2, -abs(g) * BigFloat(cp) * sin(theta) / 2)
    end
    @test midpoint.v[1] == midpoint0[1]
    for c = 2:3
        @test !iszero(transverse[c-1])
        @test isapprox(BigFloat(midpoint.v[c][i]), transverse[c-1]; rtol = 32eps(), atol = 0)
        @test isapprox(BigFloat(midpoint.v[c][j]), -transverse[c-1]; rtol = 32eps(), atol = 0)
    end

    near_range = ParticleSet{1,Float64}(2)
    for c = 1:3
        near_range.v[c] .= (5.0e307, -5.0e307)
    end
    g0 = ntuple(c -> near_range.v[c][1] - near_range.v[c][2], 3)
    gmag0 = hypot(g0...)
    collide_coulomb!(
        near_range,
        floatmax(Float64),
        floatmax(Float64);
        rng = NearRangeCoulombRNG(MersenneTwister(73)),
        work = map(similar, near_range.v),
        index_work = Vector{Int}(undef, 2),
    )
    g1 = ntuple(c -> near_range.v[c][1] - near_range.v[c][2], 3)
    @test all(isfinite, Iterators.flatten(near_range.v))
    @test g1 != g0
    @test hypot(g1...) ≈ gmag0 rtol = 8eps()

    transactional = ParticleSet{1,Float64}(4)
    transactional.x[1] .= (0.0, -0.0, 0.4, 0.8)
    transactional.v[1] .= (-1.0, -0.3, 0.4, 1.2)
    snap = map(copy, transactional.v)
    work = map(similar, transactional.v)
    index_work = Vector{Int}(undef, 4)
    invalid_rng = InvalidCoulombRNG(MersenneTwister(8), 0)
    @test_throws ArgumentError collide_coulomb!(
        transactional,
        1.0e-4,
        1.0;
        rng = invalid_rng,
        work,
        index_work,
    )
    @test invalid_rng.normal_draw == 2
    @test all(transactional.v[c] == snap[c] for c = 1:3)

    overflow_pair = ParticleSet{1,Float64}(2)
    overflow_pair.v[1] .= (floatmax(Float64), -floatmax(Float64))
    overflow_snap = map(copy, overflow_pair.v)
    @test_throws ArgumentError collide_coulomb!(overflow_pair, 1.0, 1.0; rng = MersenneTwister(1))
    @test all(overflow_pair.v[c] == overflow_snap[c] for c = 1:3)
    @test_throws ArgumentError collide_coulomb!(transactional, 1.0, 1.0; work = transactional.v)
    @test all(transactional.v[c] == snap[c] for c = 1:3)
    position_snap = copy(transactional.x[1])
    position_work = (transactional.x[1], similar(transactional.v[2]), similar(transactional.v[3]))
    @test_throws ArgumentError collide_coulomb!(transactional, 1.0, 1.0; work = position_work)
    @test transactional.x[1] == position_snap
    @test all(transactional.v[c] == snap[c] for c = 1:3)
    id_snap = copy(transactional.id)
    @test_throws ArgumentError collide_coulomb!(
        transactional,
        1.0,
        1.0;
        index_work = reinterpret(Int, transactional.id),
    )
    @test transactional.id == id_snap
    @test all(transactional.v[c] == snap[c] for c = 1:3)
    cross_work = map(similar, transactional.v)
    foreach(v -> fill!(v, 1.25), cross_work)
    cross_snap = map(copy, cross_work)
    index_alias = reinterpret(Int, cross_work[1])
    @test Base.mightalias(index_alias, cross_work[1])
    @test_throws ArgumentError collide_coulomb!(
        transactional,
        1.0,
        1.0;
        work = cross_work,
        index_work = index_alias,
    )
    @test all(cross_work[c] == cross_snap[c] for c = 1:3)
    @test all(transactional.v[c] == snap[c] for c = 1:3)

    unrepresentable_weight = ParticleSet{1,Float64}(2)
    unrepresentable_weight.weight .= (floatmax(Float64), nextfloat(0.0))
    unrepresentable_weight.v[1] .= (-1.0, 1.0)
    unrepresentable_snap = map(copy, unrepresentable_weight.v)
    @test_throws ArgumentError collide_coulomb!(unrepresentable_weight, 1.0, 1.0)
    @test all(unrepresentable_weight.v[c] == unrepresentable_snap[c] for c = 1:3)

    alloc_ps = ParticleSet{1,Float64}(32)
    alloc_ps.v[1] .= range(-1.0, 1.0; length = 32)
    alloc_work = map(similar, alloc_ps.v)
    alloc_indices = Vector{Int}(undef, 32)
    alloc_rng = MersenneTwister(3)
    collide_coulomb!(
        alloc_ps,
        0.1,
        0.1;
        rng = alloc_rng,
        work = alloc_work,
        index_work = alloc_indices,
    )
    bytes = @allocated collide_coulomb!(
        alloc_ps,
        0.1,
        0.1;
        rng = alloc_rng,
        work = alloc_work,
        index_work = alloc_indices,
    )
    @test bytes == 0
end

@testset "TA-004 Coulomb relaxation rate independent of macro-particle weights" begin
    # Discriminating rate oracle: the SAME physical anisotropic Maxwellian loaded twice —
    # uniform weights vs velocity-independent alternating weights {0.1, 1.9} — must relax
    # its weighted anisotropy at the same physical rate. Pre-fix (weight-weighted-COM
    # kinematics, no variance correction) the endpoints differed by ≈ 0.18 (log-decay
    # ratio ≈ 1.7-1.8); post-fix, measured across 4 seeds: |A60u - A60m| = 0.014-0.034
    # (finite-N estimator noise, dt-independent), log-decay ratio = 1.04-1.11.
    T = Float64
    N = 20_000
    waniso(ps) = (Tx = comp_temp(ps, 1);
    Tp = (comp_temp(ps, 2) + comp_temp(ps, 3)) / 2;
    (Tx - Tp) / (Tx + Tp))
    for seed in (555, 999)
        psu = ParticleSet{1,T}(N)
        load_maxwellian!(psu, MersenneTwister(31), (0.0, 0.0, 0.0), (2.0, 0.5, 0.5))
        fill!(psu.weight, 1.0)
        psm = ParticleSet{1,T}(N)
        load_maxwellian!(psm, MersenneTwister(31), (0.0, 0.0, 0.0), (2.0, 0.5, 0.5))
        for p = 1:N
            psm.weight[p] = isodd(p) ? 0.1 : 1.9  # velocity-independent mixed weights
        end
        A0u, A0m = waniso(psu), waniso(psm)
        ru = MersenneTwister(seed)
        rm = MersenneTwister(seed)
        for _ = 1:60
            collide_coulomb!(psu, 10.0, 0.05; rng = ru)
            collide_coulomb!(psm, 10.0, 0.05; rng = rm)
        end
        Au, Am = waniso(psu), waniso(psm)
        @test A0u > 0.5 && A0m > 0.5
        @test Au < 0.45 && Am < 0.45              # both actually relaxed (from ≈ 0.88)
        @test abs(Au - Am) < 0.06                 # rates agree (pre-fix diff ≈ 0.18)
        r = log(A0u / Au) / log(A0m / Am)
        @test 0.7 < r < 1.3                       # decay-rate ratio (pre-fix ≈ 1.75)
    end
end

@testset "TA-005 Coulomb isotropization monotone in collisionality" begin
    # Large-angle-fallback oracle: residual anisotropy after 3 identical steps must be
    # non-increasing in gcoeff. Pre-fix (Gaussian tan(Θ/2) with ⟨δ²⟩ ≫ 1, no fallback)
    # it was NON-monotonic and stalled: A3 ≈ 0.33, 1.10, 2.62, 2.97, 3.02 from A0 = 2.98
    # over gcoeff = 1e-2..1e8. Post-fix measured A3 ≈ 0.28-0.30 then 0.17-0.19 flat
    # (isotropic-scatter saturation), seed spread ≈ ±0.02. The slow population
    # (vth = 0.02/0.01, u_floor = 1e-3 default) makes ⟨δ²⟩ > 1 the dominant regime.
    T = Float64
    N = 20_000
    ar(ps) = comp_temp(ps, 1) / ((comp_temp(ps, 2) + comp_temp(ps, 3)) / 2) - 1
    ps0 = ParticleSet{1,T}(N)
    load_maxwellian!(ps0, MersenneTwister(7), (0.0, 0.0, 0.0), (0.02, 0.01, 0.01))
    fill!(ps0.weight, 1.0)
    A0 = ar(ps0)
    A3 = Float64[]
    for gc in (1e-2, 1.0, 1e2, 1e4, 1e8)
        ps = ParticleSet{1,T}(N)
        load_maxwellian!(ps, MersenneTwister(7), (0.0, 0.0, 0.0), (0.02, 0.01, 0.01))
        fill!(ps.weight, 1.0)
        crng = MersenneTwister(11)
        for _ = 1:3
            collide_coulomb!(ps, gc, 0.01; rng = crng)
        end
        push!(A3, ar(ps))
    end
    @test A0 > 2.5
    @test all(A3[k+1] <= A3[k] + 0.02 for k = 1:4) # monotone within MC slack
    @test A3[end] < 0.3                            # saturated fast isotropization
    @test A3[end] <= A3[1]                         # high gcoeff relaxes most (pre-fix: least)
end

@testset "TA-006 odd-N Takizuka-Abe triplet" begin
    T = Float64
    # (a) strong collisions: EVERY particle's velocity changes every call (pre-fix odd N
    # left exactly one particle per call bit-identical). Measured: 0 identical in 200
    # calls at N = 3 and N = 5.
    for N in (3, 5)
        rng = MersenneTwister(42)
        ps = ParticleSet{1,T}(N)
        for p = 1:N
            ps.v[1][p] = randn(rng)
            ps.v[2][p] = randn(rng)
            ps.v[3][p] = randn(rng)
        end
        fill!(ps.weight, 1.0)
        nident = 0
        for _ = 1:100
            snap = (copy(ps.v[1]), copy(ps.v[2]), copy(ps.v[3]))
            collide_coulomb!(ps, 1e4, 1.0; rng = rng)
            for p = 1:N
                if ps.v[1][p] == snap[1][p] && ps.v[2][p] == snap[2][p] && ps.v[3][p] == snap[3][p]
                    nident += 1
                end
            end
        end
        @test nident == 0
    end
    # (b) the halved triplet variances sum to the nominal per-particle small-angle rate:
    # with v1 = 0, v2 = x̂, v3 = ŷ (g12 = g31 = 1, g23 = √2) every permutation pairs all
    # three, so E|Δv_p|² = (gc·dt/2)(1/g_pq + 1/g_pr) + O(⟨δ²⟩²). Particle 1 gives
    # gc·dt — exactly the even-N pair rate at g = 1. Measured/predicted = 0.996-1.01
    # (MC SE ≈ 0.7-1% at M = 20_000): rtol 0.05 ≈ 5σ; triplet/pair measured 0.986.
    gcdt = 2e-4
    M = 20_000
    rng3 = MersenneTwister(2718)
    acc = zeros(3)
    ps3 = ParticleSet{1,T}(3)
    fill!(ps3.weight, 1.0)
    for _ = 1:M
        ps3.v[1] .= T[0.0, 1.0, 0.0]
        ps3.v[2] .= T[0.0, 0.0, 1.0]
        ps3.v[3] .= 0.0
        collide_coulomb!(ps3, gcdt, 1.0; rng = rng3)
        acc[1] += ps3.v[1][1]^2 + ps3.v[2][1]^2 + ps3.v[3][1]^2
        acc[2] += (ps3.v[1][2] - 1.0)^2 + ps3.v[2][2]^2 + ps3.v[3][2]^2
        acc[3] += ps3.v[1][3]^2 + (ps3.v[2][3] - 1.0)^2 + ps3.v[3][3]^2
    end
    acc ./= M
    @test isapprox(acc[1], gcdt; rtol = 0.05)
    @test isapprox(acc[2], gcdt * (1 + 1 / sqrt(2)) / 2; rtol = 0.05)
    @test isapprox(acc[3], gcdt * (1 + 1 / sqrt(2)) / 2; rtol = 0.05)
    rng2 = MersenneTwister(3141)
    acc2 = 0.0
    ps2 = ParticleSet{1,T}(2)
    fill!(ps2.weight, 1.0)
    for _ = 1:M
        ps2.v[1] .= T[0.0, 1.0]
        ps2.v[2] .= 0.0
        ps2.v[3] .= 0.0
        collide_coulomb!(ps2, gcdt, 1.0; rng = rng2)
        acc2 += ps2.v[1][1]^2 + ps2.v[2][1]^2 + ps2.v[3][1]^2
    end
    acc2 /= M
    @test isapprox(acc2, gcdt; rtol = 0.05)        # even-N pair baseline
    @test 0.93 < acc[1] / acc2 < 1.07              # odd-N rate matches even-N
end

# ---- Monte-Carlo neutral collisions (collide_neutral_mcc!) --------------------
# Oracle: the charged population relaxes toward the neutral reservoir — temperature
# → T_n, drift → u_n (full thermalization at equal mass).

@testset "MCC-001 neutral collisions thermalize toward the bath" begin
    T = Float64
    N = 20_000
    rng = MersenneTwister(3)
    ps = ParticleSet{1,T}(N)
    load_maxwellian!(ps, rng, (1.0, 0.0, 0.0), (sqrt(2.0), sqrt(2.0), sqrt(2.0)))  # hot T_p≈2, drift
    fill!(ps.weight, 1.0)
    Tof(ps) = (comp_temp(ps, 1) + comp_temp(ps, 2) + comp_temp(ps, 3)) / 3
    driftx(ps) = sum(ps.weight .* ps.v[1]) / sum(ps.weight)

    @test Tof(ps) > 1.5 && driftx(ps) > 0.8
    crng = MersenneTwister(9)
    for _ = 1:400
        collide_neutral_mcc!(ps, 0.1; nσ = 1.0, T_n = 0.2, m_n = 1.0, rng = crng)
    end
    # equal-mass elastic MCC → full thermalization: T → T_n = 0.2, drift → u_n = 0
    @test isapprox(Tof(ps), 0.2; atol = 0.03)
    @test abs(driftx(ps)) < 0.05
end

@testset "MCC-002 neutral collisions: edge cases, validation & determinism" begin
    T = Float64
    rng = MersenneTwister(1)
    ps = ParticleSet{1,T}(1000)
    load_maxwellian!(ps, rng, (0.3, 0.0, 0.0), (1.0, 1.0, 1.0))
    fill!(ps.weight, 1.0)
    snap = (copy(ps.v[1]), copy(ps.v[2]), copy(ps.v[3]))
    collide_neutral_mcc!(ps, 0.1; nσ = 0.0, T_n = 0.3)     # nσ = 0 → untouched
    @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    collide_neutral_mcc!(ps, 0.0; nσ = 1.0, T_n = 0.3)     # dt = 0 → untouched
    @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    @test_throws ArgumentError collide_neutral_mcc!(ps, 0.1; nσ = -1.0, T_n = 0.3)
    @test_throws ArgumentError collide_neutral_mcc!(ps, -0.1; nσ = 1.0, T_n = 0.3)
    @test_throws ArgumentError collide_neutral_mcc!(ps, 0.1; nσ = 1.0, T_n = -0.3)
    @test_throws ArgumentError collide_neutral_mcc!(ps, 0.1; nσ = 1.0, T_n = 0.3, m_n = 0.0)
    for bad in (Inf, NaN)
        @test_throws ArgumentError collide_neutral_mcc!(ps, 0.1; nσ = bad, T_n = 0.3)
        @test_throws ArgumentError collide_neutral_mcc!(ps, bad; nσ = 1.0, T_n = 0.3)
        @test_throws ArgumentError collide_neutral_mcc!(
            ps,
            0.1;
            nσ = 1.0,
            T_n = 0.3,
            u_n = (bad, 0.0, 0.0),
        )
        @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    end
    original_mass = ps.m
    for bad_mass in (-1.0, 0.0, Inf, NaN)
        ps.m = bad_mass
        @test_throws ArgumentError collide_neutral_mcc!(ps, 0.1; nσ = 1.0, T_n = 0.3)
        @test ps.v[1] == snap[1] && ps.v[2] == snap[2] && ps.v[3] == snap[3]
    end
    ps.m = original_mass
    ps.v[2][1] = Inf
    badsnap = map(copy, ps.v)
    @test_throws ArgumentError collide_neutral_mcc!(ps, 0.1; nσ = 1.0, T_n = 0.3)
    @test all(isequal(ps.v[c], badsnap[c]) for c = 1:3)
    ps.v[2][1] = snap[2][1]
    # deterministic for a fixed rng
    pa = ParticleSet{1,T}(2000)
    load_maxwellian!(pa, MersenneTwister(5), (0.0, 0.0, 0.0), (1.2, 1.2, 1.2))
    fill!(pa.weight, 1.0)
    pb = ParticleSet{1,T}(2000)
    load_maxwellian!(pb, MersenneTwister(5), (0.0, 0.0, 0.0), (1.2, 1.2, 1.2))
    fill!(pb.weight, 1.0)
    for _ = 1:4
        collide_neutral_mcc!(pa, 0.1; nσ = 1.0, T_n = 0.3, rng = MersenneTwister(42))
    end
    for _ = 1:4
        collide_neutral_mcc!(pb, 0.1; nσ = 1.0, T_n = 0.3, rng = MersenneTwister(42))
    end
    @test pa.v[1] == pb.v[1] && pa.v[2] == pb.v[2] && pa.v[3] == pb.v[3]
end

@testset "neutral MCC centre-of-mass arithmetic is stable for extreme masses" begin
    for (mp, mn) in ((1.0e308, 1.0e308), (1.0e308, 1.0), (1.0, 1.0e308))
        ps = ParticleSet{1,Float64}(1; m = mp)
        ps.v[1][1] = 2.0

        collide_neutral_mcc!(ps, 1.0; nσ = 1.0e6, T_n = 0.0, m_n = mn, rng = ZeroBGKRNG())

        ratio = mp >= mn ? mn / mp : mp / mn
        μp = mp >= mn ? 1 / (1 + ratio) : ratio / (1 + ratio)
        μn = mp >= mn ? ratio / (1 + ratio) : 1 / (1 + ratio)
        @test ps.v[1][1] ≈ 2 * μp
        @test ps.v[2][1] == 0.0
        @test ps.v[3][1] ≈ -2 * μn
        @test all(isfinite, Iterators.flatten(ps.v))
    end

    # The light-particle contribution is representable even though 1 - μn rounds
    # to zero. Evaluate the expected COM term directly as (mp/mn)*v ≈ 1.
    ps = ParticleSet{1,Float64}(1; m = 1.0)
    ps.v[1][1] = 1.0e308
    collide_neutral_mcc!(ps, 1.0; nσ = 1.0e6, T_n = 0.0, m_n = 1.0e308, rng = ZeroBGKRNG())
    @test ps.v[1][1] ≈ 1.0
    @test ps.v[3][1] ≈ -1.0e308
    @test all(isfinite, Iterators.flatten(ps.v))
end

@testset "neutral MCC errors are transactional" begin
    ps = ParticleSet{1,Float64}(2)
    ps.v[1] .= (0.0, -1.0e308)
    snap = map(copy, ps.v)
    work = map(similar, ps.v)

    # Particle 1 has a valid proposal; particle 2's finite relative velocity
    # overflows. Neither proposal is committed.
    @test_throws ArgumentError collide_neutral_mcc!(
        ps,
        1.0;
        nσ = 1.0e6,
        T_n = 0.0,
        m_n = 1.0,
        u_n = (1.0e308, 0.0, 0.0),
        rng = ZeroBGKRNG(),
        work,
    )
    @test all(ps.v[c] == snap[c] for c = 1:3)

    # A non-finite neutral sample on particle 2 likewise cannot leave particle
    # 1's otherwise-valid update partially applied.
    ps.v[1] .= (1.0, 2.0)
    snap = map(copy, ps.v)
    @test_throws ArgumentError collide_neutral_mcc!(
        ps,
        1.0;
        nσ = 1.0e6,
        T_n = 1.0,
        m_n = 1.0,
        rng = InvalidNeutralRNG(0),
        work,
    )
    @test all(ps.v[c] == snap[c] for c = 1:3)

    @test_throws ArgumentError collide_neutral_mcc!(ps, 1.0; nσ = 1.0, T_n = 0.0, work = ps.v)
    @test all(ps.v[c] == snap[c] for c = 1:3)

    alloc_ps = ParticleSet{1,Float64}(32)
    alloc_ps.v[1] .= 1.0
    alloc_work = map(similar, alloc_ps.v)
    alloc_rng = MersenneTwister(9)
    collide_neutral_mcc!(alloc_ps, 0.1; nσ = 1.0, T_n = 0.2, rng = alloc_rng, work = alloc_work)
    bytes = @allocated collide_neutral_mcc!(
        alloc_ps,
        0.1;
        nσ = 1.0,
        T_n = 0.2,
        rng = alloc_rng,
        work = alloc_work,
    )
    @test bytes == 0
end

@testset "MCC optical depth survives recoverable intermediate overflow" begin
    # The first two factors overflow, but the complete product is about one.
    # A draw of 0.8 must therefore exceed P=1-exp(-1)≈0.632 rather than see
    # the spuriously saturated P=1 produced by left-to-right multiplication.
    dt = 1.0e-320
    rate = 1.0e200
    speed = 1.0e120
    optical_depth = BigFloat(rate) * BigFloat(speed) * BigFloat(dt)
    @test Float64(-expm1(-optical_depth)) < 0.8

    # A nonzero subnormal intermediate is also lossy: multiplying it by a
    # large final factor can otherwise magnify its rounding error by 33%.
    tiny_rate = nextfloat(0.0)
    rescued_probability = HybridPlasmaPIC._collision_probability(tiny_rate, 1.5, 1.0e308)
    rescued_oracle = Float64(setprecision(256) do
        depth = BigFloat(tiny_rate) * BigFloat(1.5) * BigFloat(1.0e308)
        -expm1(-depth)
    end)
    @test rescued_probability == rescued_oracle

    neutral = ParticleSet{1,Float64}(1; m = 1.0)
    neutral.v[1][1] = speed
    neutral0 = map(copy, neutral.v)
    collide_neutral_mcc!(neutral, dt; nσ = rate, T_n = 0.0, m_n = 1.0, rng = Fixed08RNG())
    @test all(neutral.v[c] == neutral0[c] for c = 1:3)

    electrons = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
    electrons.x[1][1] = 0.25
    electrons.v[1][1] = speed
    ions = ParticleSet{1,Float64}(0; q = 1.0, m = 100.0)
    @test ionize_mcc!(electrons, ions, dt; nσ_iz = rate, E_iz = 0.0, rng = Fixed08RNG()) == 0
    @test nparticles(electrons) == 1
    @test nparticles(ions) == 0
end

# ---- electron-impact ionization (ionize_mcc!) ---------------------------------
# Oracles: pair creation (Ne,Ni each +nb → net-neutral), and — with cold neutrals —
# an exact weighted electron-population energy loss of E_iz*Σborn w.

@testset "IZ-001 ionization: pair creation & exact energy cost" begin
    T = Float64
    Ne0 = 10_000
    el = ParticleSet{2,T}(Ne0; q = -1.0, m = 1.0)
    ions = ParticleSet{2,T}(0; q = 1.0, m = 100.0)
    rng = MersenneTwister(2)
    for p = 1:Ne0
        el.x[1][p] = rand(rng)
        el.x[2][p] = rand(rng)
        el.v[1][p] = 2.0                            # KE = 2.0 each (> E_iz)
    end
    fill!(el.weight, 1.0)
    E_iz = 0.5
    E0 = kinetic_energy(el)
    nb = ionize_mcc!(
        el,
        ions,
        0.1;
        nσ_iz = 3.0,
        E_iz = E_iz,
        T_n = 0.0,
        m_n = 100.0,
        rng = MersenneTwister(7),
    )
    @test nb > 0
    @test nparticles(el) == Ne0 + nb               # a secondary electron per ionization
    @test nparticles(ions) == nb                   # an ion per ionization (net-neutral)
    # cold neutrals ⇒ secondaries born at rest ⇒ electrons lose EXACTLY nb·E_iz
    @test isapprox(E0 - kinetic_energy(el), nb * E_iz; rtol = 1e-12)
    # newborns get unique ids (no collision with the incident 1..Ne0 ids)
    @test length(unique(el.id)) == nparticles(el)
    @test length(unique(ions.id)) == nparticles(ions)
end

@testset "ionization energy cost includes macro-particle weights" begin
    electrons = ParticleSet{1,Float64}(3; q = -1.0, m = 1.0)
    electrons.x[1] .= (0.1, 0.2, 0.3)
    electrons.v[1] .= 2.0
    electrons.weight .= (0.5, 2.0, 3.0)
    ions = ParticleSet{1,Float64}(0; q = 1.0, m = 100.0)
    Eiz = 0.5
    E0 = kinetic_energy(electrons)

    nb = ionize_mcc!(electrons, ions, 1.0; nσ_iz = 1.0e6, E_iz = Eiz, T_n = 0.0, rng = ZeroBGKRNG())

    @test nb == 3
    @test E0 - kinetic_energy(electrons) ≈ Eiz * sum((0.5, 2.0, 3.0))
    @test electrons.weight[4:6] == [0.5, 2.0, 3.0]
    @test ions.weight == [0.5, 2.0, 3.0]
end

@testset "ionization cooling remains finite when kinetic energy overflows" begin
    electrons = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
    electrons.x[1][1] = 0.25
    electrons.v[1][1] = 1.0e200
    ions = ParticleSet{1,Float64}(0; q = 1.0, m = 100.0)

    nb = ionize_mcc!(electrons, ions, 1.0; nσ_iz = 1.0e6, E_iz = 0.5, rng = ZeroBGKRNG())

    @test nb == 1
    @test electrons.v[1][1] == 1.0e200
    @test all(isfinite, Iterators.flatten(electrons.v))
    @test all(isfinite, Iterators.flatten(ions.v))

    tiny_electrons = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
    tiny_electrons.x[1][1] = 0.5
    tiny_electrons.v[1][1] = 1.0e-200
    tiny_ions = ParticleSet{1,Float64}(0; q = 1.0, m = 100.0)
    tiny_nb =
        ionize_mcc!(tiny_electrons, tiny_ions, 1.0; nσ_iz = 1.0e300, E_iz = 0.0, rng = ZeroBGKRNG())
    @test tiny_nb == 1
    @test tiny_electrons.v[1][1] == 1.0e-200
    @test nparticles(tiny_electrons) == 2
    @test nparticles(tiny_ions) == 1
end

@testset "IZ-002 ionization: threshold, edge cases, validation & determinism" begin
    T = Float64
    # below threshold (KE = 0.125 < E_iz = 0.5) ⇒ no ionization, no growth
    el = ParticleSet{2,T}(5000; q = -1.0, m = 1.0)
    ions = ParticleSet{2,T}(0; q = 1.0, m = 100.0)
    rng = MersenneTwister(1)
    for p = 1:5000
        el.x[1][p] = rand(rng)
        el.x[2][p] = rand(rng)
        el.v[1][p] = 0.5
    end
    fill!(el.weight, 1.0)
    @test ionize_mcc!(el, ions, 0.1; nσ_iz = 10.0, E_iz = 0.5, rng = MersenneTwister(1)) == 0
    @test nparticles(el) == 5000 && nparticles(ions) == 0
    # no-op: nσ_iz = 0, dt = 0
    el2 = ParticleSet{2,T}(1000; q = -1.0, m = 1.0)
    i2 = ParticleSet{2,T}(0; q = 1.0, m = 100.0)
    for p = 1:1000
        el2.v[1][p] = 3.0
    end
    fill!(el2.weight, 1.0)
    @test ionize_mcc!(el2, i2, 0.1; nσ_iz = 0.0, E_iz = 0.5) == 0
    @test ionize_mcc!(el2, i2, 0.0; nσ_iz = 5.0, E_iz = 0.5) == 0
    @test nparticles(el2) == 1000 && nparticles(i2) == 0
    # input validation
    @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = -1.0, E_iz = 0.5)
    @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = 1.0, E_iz = -0.5)
    @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = 1.0, E_iz = 0.5, T_n = -1.0)
    @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = 1.0, E_iz = 0.5, m_n = 0.0)
    state = (map(copy, el2.v), nparticles(el2), nparticles(i2))
    for bad in (Inf, NaN)
        @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = bad, E_iz = 0.5)
        @test_throws ArgumentError ionize_mcc!(el2, i2, bad; nσ_iz = 1.0, E_iz = 0.5)
        @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = 1.0, E_iz = bad)
        @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = 1.0, E_iz = 0.5, T_n = bad)
        @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = 1.0, E_iz = 0.5, m_n = bad)
        @test_throws ArgumentError ionize_mcc!(
            el2,
            i2,
            0.1;
            nσ_iz = 1.0,
            E_iz = 0.5,
            u_n = (bad, 0.0, 0.0),
        )
        @test all(isequal(el2.v[c], state[1][c]) for c = 1:3)
        @test nparticles(el2) == state[2] && nparticles(i2) == state[3]
    end
    for (species, bad_mass) in Iterators.product((el2, i2), (-1.0, 0.0, Inf, NaN))
        original_mass = species.m
        species.m = bad_mass
        @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = 1.0, E_iz = 0.5)
        @test all(isequal(el2.v[c], state[1][c]) for c = 1:3)
        @test nparticles(el2) == state[2] && nparticles(i2) == state[3]
        species.m = original_mass
    end
    el2.v[2][1] = Inf
    badstate = map(copy, el2.v)
    @test_throws ArgumentError ionize_mcc!(el2, i2, 0.1; nσ_iz = 1.0, E_iz = 0.5)
    @test all(isequal(el2.v[c], badstate[c]) for c = 1:3)
    @test nparticles(el2) == state[2] && nparticles(i2) == state[3]
    el2.v[2][1] = state[1][2][1]
    # deterministic for a fixed rng (count + all created velocities)
    ea = ParticleSet{2,T}(3000; q = -1.0, m = 1.0)
    ia = ParticleSet{2,T}(0; q = 1.0, m = 50.0)
    eb = ParticleSet{2,T}(3000; q = -1.0, m = 1.0)
    ib = ParticleSet{2,T}(0; q = 1.0, m = 50.0)
    for p = 1:3000, s in (ea, eb)
        s.x[1][p] = 0.3
        s.x[2][p] = 0.4
        s.v[1][p] = 1.8
    end
    fill!(ea.weight, 1.0)
    fill!(eb.weight, 1.0)
    na = ionize_mcc!(ea, ia, 0.1; nσ_iz = 2.0, E_iz = 0.4, T_n = 0.1, rng = MersenneTwister(9))
    nbb = ionize_mcc!(eb, ib, 0.1; nσ_iz = 2.0, E_iz = 0.4, T_n = 0.1, rng = MersenneTwister(9))
    @test na == nbb && ea.v[1] == eb.v[1] && ia.v[1] == ib.v[1]
end

@testset "ionization validates neutral pair creation before mutation" begin
    electrons = ParticleSet{1,Float64}(2; q = -1.0, m = 1.0)
    electrons.x[1] .= (0.25, 0.75)
    electrons.v[1] .= 2.0
    ions = ParticleSet{1,Float64}(0; q = 1.0, m = 100.0)

    function unchanged(electrons, ions, x0, v0, w0)
        return nparticles(electrons) == 2 &&
               nparticles(ions) == 0 &&
               all(isequal(electrons.x[d], x0[d]) for d = 1:1) &&
               all(isequal(electrons.v[c], v0[c]) for c = 1:3) &&
               isequal(electrons.weight, w0)
    end

    for (qe, qi) in ((1.0, 1.0), (-1.0, -1.0), (-1.0, 2.0), (NaN, 1.0), (-1.0, Inf))
        electrons.q = qe
        ions.q = qi
        x0 = map(copy, electrons.x)
        v0 = map(copy, electrons.v)
        w0 = copy(electrons.weight)
        @test_throws ArgumentError ionize_mcc!(
            electrons,
            ions,
            1.0;
            nσ_iz = 1.0e6,
            E_iz = 0.5,
            rng = ZeroBGKRNG(),
        )
        @test unchanged(electrons, ions, x0, v0, w0)
    end
    electrons.q = -1.0
    ions.q = 1.0

    for (field, bad) in
        ((:position, NaN), (:position, Inf), (:weight, -1.0), (:weight, NaN), (:weight, Inf))
        field === :position ? (electrons.x[1][2] = bad) : (electrons.weight[2] = bad)
        x0 = map(copy, electrons.x)
        v0 = map(copy, electrons.v)
        w0 = copy(electrons.weight)
        @test_throws ArgumentError ionize_mcc!(
            electrons,
            ions,
            1.0;
            nσ_iz = 1.0e6,
            E_iz = 0.5,
            rng = ZeroBGKRNG(),
        )
        @test unchanged(electrons, ions, x0, v0, w0)
        electrons.x[1][2] = 0.75
        electrons.weight[2] = 1.0
    end

    shared = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
    shared.x[1][1] = 0.25
    shared.v[1][1] = 2.0
    aliased_ions =
        ParticleSet{1,Float64}(shared.x, shared.v, shared.weight, shared.id, shared.tag, 1.0, 100.0)
    shared_state = (
        map(copy, shared.x),
        map(copy, shared.v),
        copy(shared.weight),
        copy(shared.id),
        copy(shared.tag),
    )
    @test_throws ArgumentError ionize_mcc!(
        shared,
        aliased_ions,
        1.0;
        nσ_iz = 1.0e6,
        E_iz = 0.0,
        rng = Fixed08RNG(),
    )
    @test all(shared.x[d] == shared_state[1][d] for d = 1:1)
    @test all(shared.v[c] == shared_state[2][c] for c = 1:3)
    @test shared.weight == shared_state[3]
    @test shared.id == shared_state[4]
    @test shared.tag == shared_state[5]
end

@testset "IZ-003 threaded id counter ⇒ globally-unique ids (self-heal + no reuse under removal)" begin
    T = Float64
    el = ParticleSet{2,T}(200; q = -1.0, m = 1.0)          # pre-existing ids 1..200
    ions = ParticleSet{2,T}(0; q = 1.0, m = 100.0)
    for p = 1:200
        el.x[1][p] = 0.25
        el.x[2][p] = 0.75
        el.v[1][p] = 2.0
    end
    fill!(el.weight, 1.0)
    ce = Ref(UInt64(1))   # deliberately below the live max: must self-heal above it
    ci = Ref(UInt64(1))
    n1 = ionize_mcc!(
        el,
        ions,
        0.1;
        nσ_iz = 5.0,
        E_iz = 0.5,
        e_nextid = ce,
        i_nextid = ci,
        rng = MersenneTwister(1),
    )
    @test n1 > 0
    @test length(unique(el.id)) == nparticles(el)          # newborns don't collide with 1..200
    @test ce[] > UInt64(200)                                # counter self-healed above the live max
    call1_ids = el.id[end-n1+1:end]
    # counter only increases ⇒ even if the current max-id particle is later removed, the next
    # batch's ids strictly exceed every previously-issued id, so a removed id is never reissued
    n2 = ionize_mcc!(
        el,
        ions,
        0.1;
        nσ_iz = 5.0,
        E_iz = 0.5,
        e_nextid = ce,
        i_nextid = ci,
        rng = MersenneTwister(2),
    )
    call2_ids = el.id[end-n2+1:end]
    @test all(id -> id > maximum(call1_ids), call2_ids)    # monotonic across calls
    @test length(unique(el.id)) == nparticles(el)          # still globally unique

    # a 0-valued counter must NOT underflow (e_nextid[]-1 would wrap to typemax) — it is
    # treated as "start above the live set"
    el0 = ParticleSet{2,T}(10; q = -1.0, m = 1.0)
    ions0 = ParticleSet{2,T}(0; q = 1.0, m = 100.0)
    for p = 1:10
        el0.x[1][p] = 0.25
        el0.x[2][p] = 0.75
        el0.v[1][p] = 2.0
    end
    fill!(el0.weight, 1.0)
    z = Ref(UInt64(0))
    ionize_mcc!(
        el0,
        ions0,
        0.1;
        nσ_iz = 5.0,
        E_iz = 0.5,
        e_nextid = z,
        i_nextid = Ref(UInt64(0)),
        rng = MersenneTwister(3),
    )
    @test length(unique(el0.id)) == nparticles(el0)        # no wrap/collision with live 1..10
    @test all(>(UInt64(10)), el0.id[11:end])               # newborns above the live max
    @test z[] > UInt64(10)                                  # counter self-healed, no wrap
end

@testset "IZ-004 ionization id exhaustion is exception-safe" begin
    function exhausted_species(; counter)
        el = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
        el.x[1][1] = 0.25
        el.v[1][1] = 2.0
        el.id[1] = typemax(UInt64)
        ions = ParticleSet{1,Float64}(0; q = 1.0, m = 100.0)
        ev0 = map(copy, el.v)
        eid0 = copy(el.id)
        counter0 = counter === nothing ? nothing : counter[]

        @test_throws ArgumentError ionize_mcc!(
            el,
            ions,
            1.0;
            nσ_iz = 1.0e6,
            E_iz = 0.5,
            e_nextid = counter,
            rng = MersenneTwister(1),
        )

        @test nparticles(el) == 1
        @test nparticles(ions) == 0
        @test all(el.v[c] == ev0[c] for c = 1:3)
        @test el.id == eid0
        if counter !== nothing
            @test counter[] == counter0
        end
    end

    exhausted_species(; counter = nothing)
    exhausted_species(; counter = Ref(typemax(UInt64)))

    el = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
    el.x[1][1] = 0.25
    el.v[1][1] = 2.0
    ions = ParticleSet{1,Float64}(1; q = 1.0, m = 100.0)
    ions.id[1] = typemax(UInt64)
    ev0 = map(copy, el.v)
    @test_throws ArgumentError ionize_mcc!(
        el,
        ions,
        1.0;
        nσ_iz = 1.0e6,
        E_iz = 0.5,
        rng = MersenneTwister(1),
    )
    @test all(el.v[c] == ev0[c] for c = 1:3)
    @test nparticles(el) == 1
    @test nparticles(ions) == 1
end

@testset "ionization rejects shared empty storage and preserves independent empty species" begin
    for T in (Float32, Float64), D = 1:3
        electrons = ParticleSet{D,T}(0; q = -one(T))
        ions = ParticleSet{D,T}(0; m = T(100))
        for name in (:x, :v, :weight, :id, :tag)
            shared = ParticleSet{D,T}(
                name === :x ? electrons.x : ions.x,
                name === :v ? electrons.v : ions.v,
                name === :weight ? electrons.weight : ions.weight,
                name === :id ? electrons.id : ions.id,
                name === :tag ? electrons.tag : ions.tag,
                one(T),
                T(100),
            )
            rng = MersenneTwister(17)
            untouched_rng = copy(rng)
            e_nextid, i_nextid = Ref(UInt64(3)), Ref(UInt64(5))
            @test_throws ArgumentError ionize_mcc!(
                electrons,
                shared,
                T(0.1);
                nσ_iz = one(T),
                E_iz = T(0.5),
                rng,
                e_nextid,
                i_nextid,
            )
            @test nparticles(electrons) == nparticles(shared) == 0
            @test (e_nextid[], i_nextid[]) == (UInt64(3), UInt64(5))
            @test rand(rng) == rand(untouched_rng)
        end
        rng = MersenneTwister(17)
        untouched_rng = copy(rng)
        @test ionize_mcc!(electrons, ions, T(0.1); nσ_iz = one(T), E_iz = T(0.5), rng) == 0
        @test nparticles(electrons) == nparticles(ions) == 0
        @test rand(rng) == rand(untouched_rng)
    end
end

@testset "Particle storage alias checks include empty wrappers and retain disjoint views" begin
    for T in (Float32, Float64)
        storage = zeros(T, 6)
        independent = zeros(T, 6)
        empty = T[]
        other_empty = T[]
        indices = Int[]
        for (a, b, aliases) in (
            (empty, empty, true),
            (empty, other_empty, false),
            (view(empty, :), empty, true),
            (view(empty, :), view(other_empty, :), false),
            (view(storage, 1:0), storage, true),
            (view(storage, 1:0), view(independent, 1:0), false),
            (view(storage, 1:3), view(storage, 4:6), false),
            (view(storage, 1:3), view(storage, 3:6), true),
            (view(storage, indices), indices, true),
            (view(storage, indices), view(independent, indices), true),
            (view(storage, indices), view(independent, Int[]), false),
        )
            @test HybridPlasmaPIC._particle_arrays_mightalias(a, b) === aliases
            @test HybridPlasmaPIC._particle_arrays_mightalias(b, a) === aliases
        end
        electrons = ParticleSet{1,T}(0; q = -one(T))
        ions = ParticleSet{1,T}(0; m = T(100))
        buffer = T === Float32 ? ions.tag : ions.id
        electrons = ParticleSet{1,T}(
            electrons.x,
            electrons.v,
            reinterpret(T, buffer),
            electrons.id,
            electrons.tag,
            electrons.q,
            electrons.m,
        )
        rng = MersenneTwister(17)
        untouched_rng = copy(rng)
        @test_throws ArgumentError ionize_mcc!(
            electrons,
            ions,
            T(0.1);
            nσ_iz = one(T),
            E_iz = T(0.5),
            rng,
        )
        @test nparticles(electrons) == nparticles(ions) == 0
        @test rand(rng) == rand(untouched_rng)
    end
end

function _coulomb_resource_fixture(::Type{T}, N) where {T}
    ps = ParticleSet{3,T}(N; q = one(T), m = one(T))
    rng = Xoshiro(7)
    for p = 1:N, c = 1:3
        ps.v[c][p] = T(randn(rng))
    end
    fill!(ps.weight, one(T))
    return ps
end

function _coulomb_scratch_bytes(::Type{T}, N) where {T}
    ps = _coulomb_resource_fixture(T, N)
    work = ntuple(_ -> similar(ps.v[1]), 3)
    index_work = zeros(Int, N)
    collide_coulomb!(ps, T(0.8), T(0.05); rng = Xoshiro(11), work = work, index_work = index_work)
    warm = Xoshiro(12)
    return @allocated collide_coulomb!(
        ps,
        T(0.8),
        T(0.05);
        rng = warm,
        work = work,
        index_work = index_work,
    )
end

function _coulomb_default_bytes(::Type{T}, N) where {T}
    ps = _coulomb_resource_fixture(T, N)
    collide_coulomb!(ps, T(0.8), T(0.05); rng = Xoshiro(11))
    warm = Xoshiro(12)
    return @allocated collide_coulomb!(ps, T(0.8), T(0.05); rng = warm)
end

function _coulomb_scratch_matches_default(::Type{T}, N) where {T}
    reusable, allocating = _coulomb_resource_fixture(T, N), _coulomb_resource_fixture(T, N)
    work = ntuple(_ -> similar(reusable.v[1]), 3)
    index_work = zeros(Int, N)
    collide_coulomb!(
        reusable,
        T(0.8),
        T(0.05);
        rng = Xoshiro(99),
        work = work,
        index_work = index_work,
    )
    collide_coulomb!(allocating, T(0.8), T(0.05); rng = Xoshiro(99))
    return all(c -> reusable.v[c] == allocating.v[c], 1:3)
end

@testset "Warmed Coulomb scratch reuse is occupancy-independent" begin
    for T in (Float32, Float64)
        @test _coulomb_scratch_bytes(T, 101) == 0
        @test _coulomb_scratch_bytes(T, 10001) == 0
        @test _coulomb_scratch_matches_default(T, 1001)
        # Frozen pre-optimization target: default scratch stays below 64 bytes
        # per particle at 10,001 particles (measured 23 B Float32 / 33 B Float64).
        default_bytes = _coulomb_default_bytes(T, 10001)
        @test 0 < default_bytes <= 64 * 10001
    end
end

function _bgk_scratch_bytes(::Type{T}, N) where {T}
    ps = _coulomb_resource_fixture(T, N)
    work = ntuple(_ -> similar(ps.v[1]), 3)
    selection = falses(N)
    collide_bgk!(ps, T(0.5), T(0.1); rng = Xoshiro(11), work = work, selection_work = selection)
    warm = Xoshiro(12)
    return @allocated collide_bgk!(
        ps,
        T(0.5),
        T(0.1);
        rng = warm,
        work = work,
        selection_work = selection,
    )
end

function _bgk_default_bytes(::Type{T}, N) where {T}
    ps = _coulomb_resource_fixture(T, N)
    collide_bgk!(ps, T(0.5), T(0.1); rng = Xoshiro(11))
    warm = Xoshiro(12)
    return @allocated collide_bgk!(ps, T(0.5), T(0.1); rng = warm)
end

function _bgk_scratch_matches_default(::Type{T}, N) where {T}
    reusable, allocating = _coulomb_resource_fixture(T, N), _coulomb_resource_fixture(T, N)
    work = ntuple(_ -> similar(reusable.v[1]), 3)
    selection = falses(N)
    collide_bgk!(
        reusable,
        T(0.5),
        T(0.1);
        rng = Xoshiro(99),
        work = work,
        selection_work = selection,
    )
    collide_bgk!(allocating, T(0.5), T(0.1); rng = Xoshiro(99))
    return all(c -> reusable.v[c] == allocating.v[c], 1:3)
end

function _mcc_scratch_bytes(::Type{T}, N) where {T}
    ps = _coulomb_resource_fixture(T, N)
    work = ntuple(_ -> similar(ps.v[1]), 3)
    collide_neutral_mcc!(
        ps,
        T(0.01);
        nσ = T(1),
        T_n = T(0.2),
        m_n = T(1),
        rng = Xoshiro(11),
        work = work,
    )
    warm = Xoshiro(12)
    return @allocated collide_neutral_mcc!(
        ps,
        T(0.01);
        nσ = T(1),
        T_n = T(0.2),
        m_n = T(1),
        rng = warm,
        work = work,
    )
end

function _mcc_default_bytes(::Type{T}, N) where {T}
    ps = _coulomb_resource_fixture(T, N)
    collide_neutral_mcc!(ps, T(0.01); nσ = T(1), T_n = T(0.2), m_n = T(1), rng = Xoshiro(11))
    warm = Xoshiro(12)
    return @allocated collide_neutral_mcc!(
        ps,
        T(0.01);
        nσ = T(1),
        T_n = T(0.2),
        m_n = T(1),
        rng = warm,
    )
end

function _mcc_scratch_matches_default(::Type{T}, N) where {T}
    reusable, allocating = _coulomb_resource_fixture(T, N), _coulomb_resource_fixture(T, N)
    work = ntuple(_ -> similar(reusable.v[1]), 3)
    collide_neutral_mcc!(
        reusable,
        T(0.01);
        nσ = T(1),
        T_n = T(0.2),
        m_n = T(1),
        rng = Xoshiro(99),
        work = work,
    )
    collide_neutral_mcc!(
        allocating,
        T(0.01);
        nσ = T(1),
        T_n = T(0.2),
        m_n = T(1),
        rng = Xoshiro(99),
    )
    return all(c -> reusable.v[c] == allocating.v[c], 1:3)
end

@testset "Warmed BGK and MCC scratch reuse is occupancy-independent" begin
    for T in (Float32, Float64)
        @test _bgk_scratch_bytes(T, 101) == 0
        @test _bgk_scratch_bytes(T, 10001) == 0
        @test _bgk_scratch_matches_default(T, 1001)
        # Frozen pre-optimization cap: default BGK scratch stays below 64
        # bytes/particle at 10,001 (measured 15 B Float32 / 25 B Float64).
        @test 0 < _bgk_default_bytes(T, 10001) <= 64 * 10001
        @test _mcc_scratch_bytes(T, 101) == 0
        @test _mcc_scratch_bytes(T, 10001) == 0
        @test _mcc_scratch_matches_default(T, 1001)
        # Frozen pre-optimization cap: default MCC scratch stays below 64
        # bytes/particle at 10,001 (measured 15 B Float32 / 25 B Float64).
        @test 0 < _mcc_default_bytes(T, 10001) <= 64 * 10001
    end
end

function _ionization_resource_fixture(::Type{T}, N = 1001) where {T}
    electrons = ParticleSet{3,T}(N; q = -one(T), m = one(T))
    ions = ParticleSet{3,T}(0; q = one(T), m = T(100))
    for p = 1:N
        electrons.v[1][p] = T(2)
        electrons.x[1][p] = T(p) / T(N)
        electrons.x[2][p] = zero(T)
        electrons.x[3][p] = zero(T)
    end
    fill!(electrons.weight, one(T))
    return electrons, ions
end

function _ionization_zero_rate_bytes(::Type{T}) where {T}
    electrons, ions = _ionization_resource_fixture(T)
    ionize_mcc!(
        electrons,
        ions,
        T(0.1);
        nσ_iz = zero(T),
        E_iz = T(0.5),
        rng = Xoshiro(5),
    )
    electrons, ions = _ionization_resource_fixture(T)
    rng = Xoshiro(5)
    return @allocated ionize_mcc!(
        electrons,
        ions,
        T(0.1);
        nσ_iz = zero(T),
        E_iz = T(0.5),
        rng = rng,
    )
end

function _ionization_growth_bytes(::Type{T}) where {T}
    electrons, ions = _ionization_resource_fixture(T)
    ionize_mcc!(
        electrons,
        ions,
        T(0.1);
        nσ_iz = T(3),
        E_iz = T(0.5),
        T_n = zero(T),
        m_n = T(100),
        rng = Xoshiro(7),
    )
    electrons, ions = _ionization_resource_fixture(T)
    rng = Xoshiro(7)
    bytes = @allocated born = ionize_mcc!(
        electrons,
        ions,
        T(0.1);
        nσ_iz = T(3),
        E_iz = T(0.5),
        T_n = zero(T),
        m_n = T(100),
        rng = rng,
    )
    return bytes, born
end

@testset "Ionization growth cost and zero-rate closure" begin
    for T in (Float32, Float64)
        # Zero rate returns before allocating the born index list (64 B of
        # keyword/RNG bookkeeping after warm-up).
        @test _ionization_zero_rate_bytes(T) <= 256
        # Frozen pre-optimization cap: complete growth stays below 1024 bytes
        # per born pair at 1,001 incident electrons (measured 329 B Float32,
        # 546 B Float64).
        bytes, born = _ionization_growth_bytes(T)
        @test born > 0
        @test bytes <= 1024 * born
    end
end
