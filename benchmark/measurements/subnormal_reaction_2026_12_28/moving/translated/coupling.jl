include("check.jl")
const AFTER = get(ENV, "AFTER", "false") == "true"
const historydir = mkpath(joinpath(@__DIR__, "files"))
function materials(T)
    units, mass = T === Float32 ? (2, 0.67932713f0) : (5, 0.1930459943118172)
    q = nextfloat(zero(T))
    rate = inv(floatmin(T))
    drift = nextfloat(floatmin(T), 2)
    velocity = (units * q, zero(T), drift)
    gas = (; nσ = rate, mass, velocity, rng = Xoshiro(5))
    r = copy(gas.rng)
    ntuple(_ -> randn(r, T), 3)
    rand(r, T)
    c = 2Q(rand(r, T)) - 1
    t = BigFloat(rand(r, T))
    ratio = units * Q(mass) / (1 + Q(mass))
    z = ratio * c
    x, y = reverse(sincospi(2t)) .* sqrt(1 - BigFloat(c)^2)
    @assert 1 // 2 < z < 3 // 2 && abs(ratio * (1 + x)) < 1 // 2 && abs(ratio * y) < 1 // 2
    return (; gas, drift, rate, r, q)
end
function scenario(T, targetshift, multi)
    (; gas, drift, rate, r, q) = materials(T)
    g = FourierGrid((2,), (one(T),))
    ps = map(enumerate((-one(T), one(T)))) do (j, q)
        p = ParticleSet{1,T}(1; q, m = (j == 1 ? 1 : 4))
        p.v[3][1] = drift
        p.x[1][1] = T(1 / 4)
        p.id[1] = j
        p
    end
    target = (zero(T), zero(T), drift + targetshift * q)
    law =
        multi ? (; neutral_streams = ((fraction = 1, velocity = target),)) :
        (; neutral_velocity = target)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 1,
        cross_section = rate,
        E_iz = 0,
        law...,
        elastic_neutral = gas,
        rng = Xoshiro(888),
    )
    return init!(st, ps), ps
end
function restore(T, targetshift, multi, prefix)
    raw, archive, serial = map(
        label -> joinpath(
            historydir,
            "$(prefix)-$(T)-target$(targetshift)-streams$(multi)-$(label).bin",
        ),
        ("raw", "archive", "next"),
    )
    prior, ref = deserialize(raw), deserialize(serial)
    for (loader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
        run = scenario(T, targetshift, multi)
        loader(run..., path)
        @test isequal(H._checkpoint_state(run...), prior)
        step!(run..., zero(T))
        @test isequal(H._checkpoint_state(run...), prior)
        step!(run..., T(128))
        @test isequal(H._checkpoint_state(run...), ref)
    end
end
function coupled(T, targetshift, multi)
    (; gas, drift, rate, r, q) = materials(T)
    run = scenario(T, targetshift, multi)
    st, ps = run
    step!(run..., T(64) / eps(T))
    @test st.elastic.rng == r
    expected = (targetshift == 0)
    actual = st.last.events
    measured = -st.elastic.last.bath_momentum[3] / Q(q)
    ion = rand(copy(st.rng), UInt64)
    println((; T, targetshift, multi, actual, expected, measured, nextid = st.nextid, ion))
    @test (actual == 1) == (AFTER ? expected : !expected)
    @test st.nextid == 3 + 2actual
    @test measured == Int(AFTER)
    @test (st.rng == Xoshiro(888)) == (actual == 0)
    @test st.elastic.last.bath_energy == (Q(drift)^2 - (Q(drift) + measured * Q(q))^2) / 2
    H._validate_checkpoint_state(H._checkpoint_state(run...), st)
    prefix = AFTER ? "new" : "original"
    raw, archive, serial = map(
        label -> joinpath(
            historydir,
            "$(prefix)-$(T)-target$(targetshift)-streams$(multi)-$(label).bin",
        ),
        ("raw", "archive", "next"),
    )
    save_checkpoint(raw, run...)
    archive_run(archive, run...; rng_seed = 888)
    step!(run..., T(128))
    serialize(serial, H._checkpoint_state(run...))
    restore(T, targetshift, multi, prefix)
    AFTER && restore(T, targetshift, multi, "original")
end
@testset "Moving drift at midpoint" begin
    for T in (Float32, Float64), targetshift in (0, 1), multi in (false, true)
        coupled(T, targetshift, multi)
    end
end
@show Sys.maxrss()
