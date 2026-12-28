using HybridPlasmaPIC, Test, Random, LinearAlgebra, FFTW, Serialization
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert startswith(pathof(H), pwd())
const Q = Rational{BigInt}
function single(T, v, h; area = nextfloat(zero(T)), stock = one(T), prefix = "")
    g = FourierGrid((2,), (one(T),))
    ps = [ParticleSet{1,T}(1; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    ps[2].id[1] = 2
    ps[1].v[1][1], ps[1].v[2][1], ps[1].v[3][1] = v
    ps[1].weight[1] = ps[2].weight[1] = T(1 / 2)
    rng = Xoshiro(0, 1, 0, 0)
    @assert iszero(rand(copy(rng), T))
    st = init!(
        IonizingElectrostaticPIC(
            g,
            ps;
            neutral_inventory = stock,
            cross_section = area,
            E_iz = 0,
            rng,
        ),
        ps,
    )
    step!(st, ps, h)
    rec = H._checkpoint_state(st, ps)
    H._validate_checkpoint_state(rec, st)
    if !isempty(prefix)
        save_checkpoint(prefix, st, ps)
        archive_run(prefix * ".archive", st, ps; rng_seed = 0)
        step!(st, ps, T(1 / 16))
        save_checkpoint(prefix * ".next", st, ps)
    end
    rec.last.events
end
function independent(T, v, h; rate = nextfloat(zero(T)), prefix = "")
    q = nextfloat(zero(T))
    unit2 = Q(rate)^2 * sum(x -> Q(x)^2, v) * Q(h)^2 / Q(q)^2
    hit = unit2 > 1 // 4
    observed = H._collision_probability(rate, hypot(v...), h, v)
    rng = Xoshiro(0, 1, 0, 0)
    e = ParticleSet{1,T}(1; q = -1, m = 1)
    e.v[1][1], e.v[2][1], e.v[3][1] = v
    i = ParticleSet{1,T}(0; q = 1, m = 4)
    direct = ionize_mcc!(e, i, h; nσ_iz = rate, E_iz = 0, rng)
    coupled = single(T, v, h; area = rate, prefix)
    println((;
        T,
        v,
        h,
        rate,
        above = unit2 - 1 // 4,
        expected = Int(hit),
        observed,
        direct,
        coupled,
    ))
    @assert direct == coupled == Int(observed > 0)
    "strict" in ARGS && @test direct == Int(hit)
end
function search(T)
    z = zero(T)
    q = nextfloat(z)
    for x = 1:40, y = 1:40, z = 0:1
        v = (T(z), T(x), T(y))
        s = hypot(v...)
        for a in (1, 3, 5, 7, 9, 11, 13, 15)
            h = T(0.5) / (a * s)
            for t in (h, prevfloat(h), nextfloat(h))
                old = H._collision_probability(a * q, s, t)
                old > 0 || continue
                if Q(a)^2 * sum(abs2, v) * Q(t)^2 <= 1 // 4
                    return v, t, a * q
                end
            end
        end
    end
    nothing
end
for T in (Float32, Float64)
    z = zero(T)
    q = nextfloat(z)
    independent(T, (z, T(5 / 8), z), T(4 / 5))
    independent(T, (z, T(1 / 2), eps(T)), one(T))
    independent(T, (z, T(1 / 2), z), one(T))
    found = search(T)
    if !isnothing(found)
        v, t, a = found
        independent(T, v, t; rate = a, prefix = "old" in ARGS ? joinpath(@__DIR__, "old-$T") : "")
    else
        println((; T, found))
    end
end
