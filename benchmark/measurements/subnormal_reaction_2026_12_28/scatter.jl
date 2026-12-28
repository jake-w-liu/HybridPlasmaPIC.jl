include("setup.jl")
function scatter_case(T, seed, variant)
    z = zero(T)
    tiny = nextfloat(z)
    u = variant === :normal_speed ? floatmin(T) : T(0.5625)
    mn = variant === :normal_speed ? eps(T) * T(9 / 16) : tiny
    m = one(T)
    # rate and duration ensure certainty for the elastic collision
    rate = inv(u)
    dt = inv(eps(T))
    rng = Xoshiro(seed)
    ntuple(_ -> randn(rng, T), 3)
    draw = rand(rng, T)
    chi = 2big(rand(rng, T)) - 1
    phi = 2big(pi) * big(rand(rng, T))
    direction = (sqrt(1 - chi^2) * cos(phi), sqrt(1 - chi^2) * sin(phi), chi)
    actual = ParticleSet{1,T}(1; q = -1, m = m)
    u_n = (u, z, z)
    collide_neutral_mcc!(actual, dt; nσ = rate, T_n = 0, m_n = mn, u_n = u_n, rng = Xoshiro(seed))
    scale = (big(mn) * big(u)) / (big(m) + big(mn))
    exact = ntuple(c -> scale * ((c == 1) + direction[c]), 3)
    expected = map(T, exact)
    observed = map(first, actual.v)
    return (;
        T,
        seed,
        variant,
        u,
        mn,
        rate,
        dt,
        expected,
        observed,
        direction = Float64.(direction),
        units = Float64.(exact ./ big(tiny)),
    )
end
@testset "Resolved scattering direction at subnormal radius" begin
    for T in (Float32, Float64), variant in (:normal_speed, :subnormal_mass)
        count = 0
        spurious = 0
        for seed = 1:512
            r = scatter_case(T, seed, variant)
            count += r.expected != r.observed
            if all(iszero, r.expected) && any(!iszero, r.observed)
                spurious += 1
                if spurious == 1
                    println(r)
                    g = FourierGrid((2,), (one(T),))
                    es = [ParticleSet{1,T}(1; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
                    es[2].id[1] = 2
                    gas = (
                        nσ = r.rate,
                        mass = r.mn,
                        velocity = (r.u, zero(T), zero(T)),
                        rng = Xoshiro(seed),
                    )
                    st = init!(
                        IonizingElectrostaticPIC(
                            g,
                            es;
                            neutral_inventory = 1,
                            cross_section = inv(floatmin(T)),
                            E_iz = 0,
                            rng = Xoshiro(888),
                            elastic_neutral = gas,
                        ),
                        es,
                    )
                    step!(st, es, r.dt)
                    println((;
                        T,
                        variant,
                        seed,
                        radiated_births = st.last.events,
                        expected = 0,
                        ion_draw = rand(Xoshiro(888), T),
                    ))
                end
            end
        end
        println((; T, variant, count, spurious))
        @test iszero(count)
        @test iszero(spurious)
    end
end
