using HybridPlasmaPIC, LinearAlgebra, Random, FFTW, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
LinearAlgebra.BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
function reference(T, seed)
    rng = Xoshiro(seed)
    ntuple(i -> randn(rng, T), 3)
    draw = rand(rng, T)
    turn1, turn2 = rand(rng, T), rand(rng, T)
    cosine = 2big(turn1) - 1
    s, c = sincospi(2big(turn2))
    r = sqrt(1 - cosine^2)
    dir = (r * c, r * s, cosine)
    incoming = ntuple(i -> zero(T), 3)
    partner = T.(-1 .* dir)
    speed = sqrt(sum(abs2, big.(partner)))
    expected = T.((big.(partner) .+ speed .* dir) ./ 2)
    return (; incoming, partner, expected, rng, draw, turn1, turn2)
end
function check(T, seed)
    ref = reference(T, seed)
    ps = ParticleSet{1,T}(1; q = -1, m = 1)
    rng = Xoshiro(seed)
    collide_neutral_mcc!(ps, one(T); nσ = T(64), T_n = 0, m_n = 1, u_n = ref.partner, rng)
    @assert rng == ref.rng
    got = map(first, ps.v)
    err = Float64(maximum(abs, got .- ref.expected) / maximum(abs, ref.expected))
    return (; seed, got, err, ref...)
end
function report(T)
    data = [check(T, s) for s = 1:512]
    for k = 1:2
        @show T data[k]
    end
    n = count(r -> r.err > 64eps(T), data)
    erased = filter(r -> all(iszero, r.got) && !all(iszero, r.expected), data)
    @show T n maximum(r -> r.err, data) length(erased)
    isempty(erased) || @show first(erased)
end
foreach(report, (Float32, Float64))
