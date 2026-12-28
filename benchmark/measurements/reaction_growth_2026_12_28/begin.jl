using HybridPlasmaPIC, FFTW, Random, LinearAlgebra, Test, Serialization
@assert VERSION == v"1.13.5"
@assert startswith(abspath(pathof(HybridPlasmaPIC)), joinpath(pwd(), "src"))
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const TMP = mktempdir()
function envcheck()
    @show Sys.maxrss()
    flush(stdout)
end
function pair(
    g::FourierGrid{D,T},
    n;
    me = 1,
    mi = 4,
    q = 1,
    rng = Xoshiro(1),
    weight = 1,
    spread = 0,
    speed = 1,
    charge = true,
) where {D,T}
    e, i = [ParticleSet{D,T}(n; q = sign * q, m) for (sign, m) in ((-1, me), (1, mi))]
    for d = 1:D
        e.x[d] .= rand(rng, T, n) .* g.L[d]
        i.x[d] .= charge ? rand(rng, T, n) .* g.L[d] : e.x[d]
    end
    e.weight .= i.weight .= weight
    for d = 1:3
        e.v[d] .= (d == 1 ? speed : 0) .+ spread .* randn(rng, T, n)
        i.v[d] .= spread .* randn(rng, T, n)
    end
    e.id .= 1:n
    i.id .= (1:n) .+ n
    return [e, i]
end
