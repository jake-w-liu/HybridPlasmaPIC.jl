include("verify.jl")
using Random
function tiny(T)
    tiny = nextfloat(zero(T))
    r = T(2)^exponent_inv(T)
    dt = T(2)^(precision(T) - 2)
    exact = -expm1(-sqrt(big(2)) * big(r) * tiny * dt)
    rounded = -expm1(-big(r) * tiny * dt)
    seed = findfirst(j -> rounded < rand(Xoshiro(j), T) < exact, 1:500)
    @show (;
        T,
        seed,
        r,
        dt,
        tiny,
        exact = T(exact),
        rounded = T(rounded),
        draw = rand(Xoshiro(seed), T),
    )
    for model in (:cold, :one_stream, :maxwell)
        g = FourierGrid((3,), (T(1),))
        e, i = ps = [ParticleSet{1,T}(1; q, m = 1) for q in (-1, 1)]
        i.id[1] = 2
        e.x[1][1] = i.x[1][1] = T(0.5)
        e.v[1][1] = e.v[2][1] = tiny
        opts =
            model == :one_stream ? (neutral_streams = ((fraction = 1, velocity = (0, 0, 0)),),) :
            model == :maxwell ? (neutral_thermal_energy = 0,) : (;)
        st = init!(
            IonizingElectrostaticPIC(
                g,
                ps;
                neutral_inventory = 1,
                cross_section = r,
                E_iz = 0,
                rng = Xoshiro(seed),
                opts...,
            ),
            ps,
        )
        step!(st, ps, dt)
        @show (; T, model, events = st.last.events, expected = 1)
        get(ENV, "HPIC_TINY", "baseline") == "baseline" || @assert st.last.events == 1
    end
end
exponent_inv(T) = -exponent(floatmin(T))
for T in (Float32, Float64)
    tiny(T)
end
