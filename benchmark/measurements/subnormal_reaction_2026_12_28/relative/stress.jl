using HybridPlasmaPIC, Random, Test, LinearAlgebra, FFTW
LinearAlgebra.BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const Q = Rational{BigInt}
function sweep(T)
    q = nextfloat(zero(T))
    p = ParticleSet{1,T}(1; q = -1, m = 1)
    work = ntuple(c -> zeros(T, 1), 3)
    no = Xoshiro(1, 0, 1, 0)
    ntuple(c -> randn(no, T), 3)
    @assert iszero(rand(no, T))
    yes = copy(no)
    rand(yes, T)
    rand(yes, T)
    n = miss = falsehit = hits = 0
    for k in (0, 1, 4, 10, 20),
        h in T[1, 0.8, 1.6, 0.75, 1.25],
        di = -1:1,
        d in (-1, -0.5, -0.25, -0.125, 0, 0.125, 0.25, 0.5, 1)

        rate = ldexp(q, k)
        y = nextfloat(ldexp(T(1 / 2) / h, -k), di)
        u = T(d) * eps(y)
        exact = 2abs(Q(y) - Q(u)) * Q(h) * Q(rate) > Q(q)
        rng = Xoshiro(1, 0, 1, 0)
        foreach((x, v) -> fill!(x, v), p.v, (zero(T), y, zero(T)))
        collide_neutral_mcc!(
            p,
            h;
            nσ = rate,
            T_n = 0,
            m_n = 1,
            u_n = (zero(T), u, zero(T)),
            rng,
            work,
        )
        @assert rng == yes || rng == no
        got = rng == yes
        n += 1
        hits += exact
        miss += exact && !got
        falsehit += !exact && got
    end
    println("type=$T decisions=$n expected_hits=$hits lost=$miss extra=$falsehit")
    return miss + falsehit
end
function stats(T)
    N = 65536
    p = ParticleSet{1,T}(N; q = -1, m = 1)
    p.v[3] .= 1
    rng = Xoshiro(43254506)
    collide_neutral_mcc!(p, T(0.5); nσ = 1, T_n = 0, m_n = 1, rng)
    P = -expm1(-0.5)
    v = map(x -> Float64.(x), p.v)
    hit = findall(!=(1.0), v[3])
    M = length(hit)
    dir = map((x, y) -> 2 .* x[hit] .- y, v, (0.0, 0.0, 1.0))
    K = sum(x -> sum(abs2, x), v) / N
    zP = (M / N - P) * sqrt(N / (P * (1 - P)))
    zK = (K - (1 - P / 2)) * sqrt(N / (P / 3 - P^2 / 4))
    zfirst = map(u -> sum(u) * sqrt(3 / M), dir)
    zsecond = map(u -> (sum(abs2, u) - M / 3) * sqrt(45 / (4M)), dir)
    zr = maximum(abs, v[1] .^ 2 .+ v[2] .^ 2 .+ (v[3] .- 0.5) .^ 2 .- 0.25) / eps(T)
    worst = maximum(abs, (zP, zK, zfirst..., zsecond...))
    println(
        "type=$T n=$N collision_count=$M energy_mean=$K freq_z=$zP energy_z=$zK worst_z=$worst sphere_eps=$zr",
    )
    @assert worst < 4.5 && zr < 64
end
for T in (Float32, Float64)
    total = sweep(T)
    stats(T)
    @assert iszero(total)
end
