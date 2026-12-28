using HybridPlasmaPIC, Test, Random, FFTW, LinearAlgebra
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    HybridPlasmaPIC,
)
@assert VERSION >= v"1.13" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert !haskey(ENV, "PMI_RANK")
include(joinpath(pwd(), "test/support/TestSupport.jl"))
using .TestSupport
const Q = Rational{BigInt}
function beam(T, n, v; options...)
    g = FourierGrid((2,), (one(T),))
    p = [ParticleSet{1,T}(n; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    p[2].id .+= n
    for pop in p
        pop.x[1] .= T(1 / 4)
        pop.weight .= T(1 / n)
    end
    p[1].v[3] .= T(v)
    st = init!(IonizingElectrostaticPIC(g, p; options...), p)
    (st, p)
end
function finite(T, n)
    beam(
        T,
        n,
        3;
        neutral_inventory = 2,
        cross_section = 0.25,
        E_iz = 1,
        rng = Xoshiro(911),
        neutral_velocity = (0, 0, 1),
        impact_recoil = (neutral_mass = 5, electron_fraction = 0.5),
    )
end
function warm(T, n)
    beam(
        T,
        n,
        1;
        neutral_inventory = 4,
        cross_section = 0.125,
        E_iz = 1 / 8,
        rng = Xoshiro(911),
        neutral_thermal_energy = 15 / 2,
    )
end
function subnormal(T)
    tiny = nextfloat(zero(T))
    units, mass = T === Float32 ? (2, 0.67932713f0) : (5, 0.1930459943118172)
    gas = (
        nσ = inv(floatmin(T)),
        mass = mass,
        velocity = (T(units) * tiny, zero(T), zero(T)),
        rng = Xoshiro(5),
    )
    beam(
        T,
        1,
        0;
        neutral_inventory = 1,
        cross_section = inv(floatmin(T)),
        E_iz = 0,
        rng = Xoshiro(888),
        elastic_neutral = gas,
    )
end
readv(p, j) = map(v -> Float64(v[j]), p.v)
function test_finite(T, n = 1024)
    st, ps = finite(T, n)
    e, i = ps
    rng = Xoshiro(911)
    probability = 1 - exp(-1)
    rows = [j for j = 1:n if rand(rng, T) < probability]
    b = length(rows)
    zrate = (b - probability * n) / sqrt(n * probability * (1 - probability))
    timing = @timed step!(st, ps, one(T))
    @test abs(zrate) < 4.5
    @test st.last.events == b
    @test st.last.binding == st.last.neutral == Q(b // n)
    @test all(iszero, st.inner.E)
    err = 0.0
    avg = zeros(6)
    corr = zeros(3, 3)
    for (k, j) in enumerate(rows)
        a, bv, r = readv(e, j), readv(e, n + k), readv(i, n + k)
        v1 = a .- bv
        v2 = (a .+ bv) ./ 2 .- r
        e1 = sum(abs2, v1) / 4
        e2 = sum(abs2, v2) * 2 / 3
        po = a .+ bv .+ 4 .* r
        ko = (sum(abs2, a) + sum(abs2, bv) + 4sum(abs2, r)) / 2
        dir1 = collect(v1) ./ sqrt(4 / 3)
        dir2 = collect(v2) ./ sqrt(1 / 2)
        d1 = normalize(Float64[randn(rng, T) for _ = 1:3])
        d2 = normalize(Float64[randn(rng, T) for _ = 1:3])
        err = max(
            err,
            abs(e1 - 1 / 3),
            abs(e2 - 1 / 3),
            abs(ko - 6),
            norm(collect(po) - [0, 0, 8]),
            norm(dir1 - d1),
            norm(dir2 - d2),
        )
        avg .+= vcat(dir1, dir2)
        corr .+= dir1 * dir2'
    end
    zm = maximum(abs, avg) / sqrt(b / 3)
    zc = maximum(abs, corr) / sqrt(b / 9)
    @test zm < 4.5 && zc < 4.5
    @test err < 64eps(T)
    @test st.rng == rng
    @test st.nextid == 2(n + b) + 1
    @test sum(e.weight) == sum(i.weight) == 1 + b / n
    println((; phase = :finite, T, n, b, zrate, zm, zc, err, bytes = timing.bytes))
end
function test_warm(T, n = 1024)
    st, ps = warm(T, n)
    e, i = ps
    rng = Xoshiro(911)
    samples = Tuple{Int,NTuple{3,T}}[]
    for p = 1:n
        u = ntuple(_ -> randn(rng, T) / 2, 3)
        rel = sum(abs2, Float64.(u) .- (0.0, 0.0, 1.0))
        rel > 1 / 4 || continue
        rand(rng, T) < 1 - exp(-sqrt(rel) / 4) || continue
        push!(samples, (p, u))
    end
    b = length(samples)
    timing = @timed step!(st, ps, T(1 / 2))
    @test st.last.events == b
    @test st.last.binding == Q(b // (8n))
    @test st.rng == rng
    p = zeros(Q, 3)
    energy = Q(0)
    for (k, (j, u)) in enumerate(samples)
        @assert readv(e, n + k) == readv(i, n + k) == u
        p .+= Q(5 // n) .* Q.(collect(u))
        energy += Q(5 // (2n)) * sum(abs2, Q.(u))
    end
    bath = electrostatic_diagnostics(st, ps).neutral_bath
    @test bath.remaining.mass == 20 - Q(5b // n)
    @test bath.remaining.energy == Q(15 // 2) - energy
    @test collect(bath.remaining.momentum) == -p
    println((; phase = :warm, T, n, b, bytes = timing.bytes))
end
@testset "independent rates, moments, restart" begin
    for T in (Float32, Float64)
        test_finite(T)
        test_warm(T)
        check_restart(() -> subnormal(T), (st, p) -> step!(st, p, T(64) / eps(T)))
        check_restart(() -> finite(T, 8), (st, p) -> step!(st, p, one(T)))
        check_restart(() -> warm(T, 8), (st, p) -> step!(st, p, T(1 / 2)))
    end
end
