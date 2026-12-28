using HybridPlasmaPIC, Random, Serialization, LinearAlgebra
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
println("Julia ", VERSION, " threads ", Threads.nthreads(), " BLAS ", BLAS.get_num_threads())
function plasma(T, m, v = 0)
    ps = [ParticleSet{1,T}(1; q, m = q == -1 ? m : T(4)) for q in (-1, 1)]
    for p in eachindex(ps)
        ps[p].weight[1] = 1
        ps[p].id[1] = p
        ps[p].x[1][1] = 0.125
    end
    ps[1].v[2][1] = v
    ps
end
function direct(T, hi, lo)
    m, neutral = ldexp(one(T), hi), ldexp(one(T), lo)
    gas = (; nσ = one(T), m_n = neutral, u_n = (m, zero(T), zero(T)), T_n = zero(T))
    ps = first(plasma(T, m))
    rng = Xoshiro(5)
    collide_neutral_mcc!(ps, 1; gas..., rng)
    ref = Xoshiro(5)
    foreach(_ -> randn(ref, T), 1:3)
    rand(ref, T)
    cosine = 2big(rand(ref, T)) - 1
    angle = 2big(pi) * rand(ref, T)
    R = big(m) * neutral / (big(m) + neutral)
    exact = R * [1 + sqrt(1 - cosine^2) * cos(angle), sqrt(1 - cosine^2) * sin(angle), cosine]
    v = [v[1] for v in ps.v]
    println(
        "elastic ",
        T,
        " μn=",
        neutral / m,
        " measured=",
        v,
        " exact=",
        T.(exact),
        " Δ=",
        Float64(norm(v - exact) / norm(exact)),
        " equal RNG ",
        ref == rng,
    )
    p = plasma(T, m)
    model = IonizingElectrostaticPIC(
        FourierGrid((4,), (one(T),)),
        p;
        neutral_inventory = 1,
        cross_section = 0,
        E_iz = 0,
        rng = Xoshiro(1),
        elastic_neutral = (mass = neutral, nσ = 1, velocity = gas.u_n, rng = Xoshiro(5)),
    )
    init!(model, p)
    step!(model, p, T(0.125))
    v = [v[1] for v in p[1].v]
    println("integrated ", T, " measured=", v, " Δ=", Float64(norm(v - exact) / norm(exact)))
end
function small(T)
    tiny = BigFloat(nextfloat(zero(T))) / 4
    for key in (:nσ_iz, :E_iz, :T_n, :u_n), value in (tiny, -tiny)
        p = plasma(T, 1, T(1))
        kwargs = NamedTuple{(key,)}((key == :u_n ? (value, zero(value), zero(value)) : value,))
        try
            born = ionize_mcc!(p..., 1; nσ_iz = 1e3, E_iz = 0, T_n = 0, kwargs..., rng = Xoshiro(9))
            println("narrow ", T, " ", key, " ", sign(value), " accepted births ", born)
        catch e
            println("narrow ", T, " ", key, " ", sign(value), " ", e)
        end
    end
    v = T(sqrt(tiny))
    p = plasma(T, 1, v)
    try
        born = ionize_mcc!(p..., 1; nσ_iz = T(1024) / v, E_iz = tiny, rng = Xoshiro(9))
        println(
            "threshold ",
            T,
            " KE/E_iz=",
            Float64(big(v)^2 / (2tiny)),
            " accepted births ",
            born,
        )
    catch e
        println("threshold ", T, " ", e)
    end
end
for (T, hi, lo) in ((Float32, 100, -60), (Float64, 900, -190))
    direct(T, hi, lo)
    small(T)
end
