include("tiny.jl")
checks = get(ENV, "HPIC_TINY", "baseline") != "baseline"
function firstdraw(seed, T)
    rng = Xoshiro(seed)
    ntuple(_ -> randn(rng, T), Val(3))
    rand(rng, T), rng
end
function elastic(T)
    tiny = nextfloat(zero(T))
    r = T(2)^exponent_inv(T)
    dt = T(2)^(precision(T) - 2)
    exact = -expm1(-sqrt(big(2)) * big(r) * tiny * dt)
    rounded = -expm1(-big(r) * tiny * dt)
    for confirmed in (:optical, :scatter)
        seed = findfirst(1:500) do j
            draw, x = firstdraw(j, T)
            if confirmed == :optical
                rounded < draw < exact
            else
                draw < rounded
            end
        end
        draw, x = firstdraw(seed, T)
        c = 2rand(x, T) - 1
        s = sqrt(1 - c^2)
        phi = 2T(pi) * rand(x, T)
        ref = map(
            v -> T(big(tiny) / 2 * v),
            (1 + sqrt(big(2)) * s * cos(phi), 1 + sqrt(big(2)) * s * sin(phi), sqrt(big(2)) * c),
        )
        e = ParticleSet{1,T}(1; q = -1, m = 1)
        e.v[1][1] = e.v[2][1] = tiny
        rng = Xoshiro(seed)
        collide_neutral_mcc!(e, dt; nσ = r, T_n = 0, rng)
        actual = map(first, e.v)
        @show (;
            T,
            confirmed,
            seed,
            draw,
            exact = T(exact),
            rounded = T(rounded),
            rng_after = rng == x,
            actual,
            ref,
        )
        checks && @assert rng == x && actual == ref
    end
end
for T in (Float32, Float64)
    elastic(T)
end
function positive()
    T = Float32
    eiz = nextfloat(zero(T))
    v = ldexp(eiz, 12)
    r = T(2)^exponent_inv(T)
    dt = T(2)^(precision(T) - 14)
    exact = T(-expm1(-sqrt(big(2)) * big(r) * v * dt))
    rounded = T(-expm1(-big(r) * hypot(v, v, T(0)) * dt))
    seed =
        findfirst(j -> min(rounded, exact) < rand(Xoshiro(j), T) < max(rounded, exact), 1:2000000)
    draw = rand(Xoshiro(seed), T)
    grid = FourierGrid((3,), (T(1),))
    e, i = ps = [ParticleSet{1,T}(1; q, m = r) for q in (-1, 1)]
    i.id[1] = 2
    e.x[1][1] = i.x[1][1] = T(0.5)
    e.v[1][1] = e.v[2][1] = v
    st = init!(
        IonizingElectrostaticPIC(
            grid,
            ps;
            neutral_inventory = 1,
            cross_section = r,
            E_iz = eiz,
            rng = Xoshiro(seed),
        ),
        ps,
    )
    step!(st, ps, dt)
    expected = draw < exact
    @show (;
        T,
        seed,
        r,
        dt,
        v,
        eiz,
        energy = T(big(v)^2 * r),
        exact,
        rounded,
        draw,
        events = st.last.events,
        expected,
    )
    checks && @assert st.last.events == expected
end
positive()
