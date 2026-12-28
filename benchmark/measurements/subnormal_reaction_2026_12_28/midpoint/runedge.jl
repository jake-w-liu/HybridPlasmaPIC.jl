using LinearAlgebra, FFTW, Random, Test
using HybridPlasmaPIC
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
@assert VERSION >= v"1.13" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert startswith(abspath(pathof(H)), abspath(pwd()))
function runedge(T, units, mass, axis, seed = 5; es = false)
    d = nextfloat(zero(T))
    h = T(64) / eps(T)
    u = ntuple(c -> c == axis ? T(units) * d : zero(T), 3)
    mn = T(mass)
    rate = inv(floatmin(T))
    rng = Xoshiro(seed)
    ntuple(_ -> randn(rng, T), 3)
    collision = rand(rng, T)
    μ = 2big(rand(rng, T)) - 1
    turn = rand(rng, T)
    sine, cosine = sincospi(2big(turn))
    direction = (sqrt(1 - μ^2) * cosine, sqrt(1 - μ^2) * sine, μ)
    desired = ntuple(
        c -> big(mn) * ((c == axis ? units : 0) + abs(units) * direction[c]) / (1 + big(mn)),
        3,
    )
    expected = map(v -> T(v * big(d)), desired)
    plain = ParticleSet{1,T}(1; q = -1, m = 1)
    used = Xoshiro(seed)
    collide_neutral_mcc!(plain, h; nσ = rate, T_n = 0, m_n = mn, u_n = u, rng = used)
    @assert used == rng
    actual = map(only, plain.v)
    println((;
        T,
        units,
        mn,
        axis,
        seed,
        collision,
        mu = Float64(μ),
        turn,
        desired = Float64.(desired),
        expected,
        actual,
    ))
    if es
        g = FourierGrid((2,), (one(T),))
        ps = [ParticleSet{1,T}(1; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
        ps[2].id[1] = 2
        gas = (nσ = rate, mass = mn, velocity = u, rng = Xoshiro(seed))
        st = init!(
            IonizingElectrostaticPIC(
                g,
                ps;
                neutral_inventory = 1,
                cross_section = rate,
                E_iz = 0,
                rng = Xoshiro(888),
                elastic_neutral = gas,
            ),
            ps,
        )
        step!(st, ps, h)
        @show st.last.events st.nextid st.rng == Xoshiro(888)
        H._validate_checkpoint_state(H._checkpoint_state(st, ps), st)
        @assert st.elastic.rng == rng
        @test st.last.events == Int(any(!iszero, expected))
    end
    @test expected == actual
end
@testset "shadowed Bernoulli decisions" begin
    for (T, units, mn) in ((Float32, 2, 0.679327130317688), (Float64, 5, 0.1930459943118172))
        runedge(T, units, mn, 1; es = true)
    end
end
