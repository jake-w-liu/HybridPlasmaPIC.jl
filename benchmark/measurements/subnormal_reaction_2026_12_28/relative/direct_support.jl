using HybridPlasmaPIC, LinearAlgebra, Random, FFTW, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
LinearAlgebra.BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
function fresh(T, vel, gas; cross = 0, stock = 0, binding = 0)
    g = FourierGrid((2,), (one(T),))
    ps = map([(-1, 1), (1, 4)]) do (q, m)
        a = ParticleSet{1,T}(length(vel); q, m)
        a.id .= (q < 0 ? 0 : length(vel)) .+ (1:length(vel))
        a.weight .= 1
        a.x[1] .= (1:length(vel)) ./ T(4)
        q < 0 && foreach(c -> a.v[c] .= getindex.(vel, c), 1:3)
        a
    end
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = stock,
        cross_section = cross,
        E_iz = binding,
        rng = Xoshiro(888),
        elastic_neutral = gas,
    )
    return init!(st, ps), ps
end
