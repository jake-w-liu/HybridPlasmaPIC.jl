include("check.jl")
function represented(T, mass)
    # Rebuild the opening gas and the two streams from their seeds independently.
    rec = deserialize(joinpath(@__DIR__, "physical", "$(T)-mass$(mass).raw"))
    dt = T(1 / 8)
    target = T.((0.625, -0.25, 0.25))
    count = 2048
    initial = ParticleSet{1,T}(count; q = -1, m = 1)
    foreach((v, x) -> fill!(v, T(x)), initial.v, (2.75, 0.375, -0.125))
    r = Xoshiro(22376)
    collide_neutral_mcc!(
        initial,
        dt;
        nσ = T(1.75),
        m_n = T(mass),
        u_n = T.((0.125, -0.5, 0.125)),
        T_n = zero(T),
        rng = r,
    )
    @test rec.elastic_rng == r
    fresh = rec.ionization
    post = fresh.inner.species[1]
    io = Xoshiro(45268)
    b = 0
    maxerr = 0.0
    loss = Q(0)
    recoil = (Q(0), Q(0), Q(0))
    z = Q.(target)
    for j = 1:count
        v = map(a -> a[j], initial.v)
        d = Q.(v) .- z
        k = sum(abs2, d) / 2
        hit = k > 3 && rand(io, T) < -expm1(-T(sqrt(BigFloat(2k)) * dt))
        x = map(a -> a[j], post.v)
        if hit
            b += 1
            want = T.(BigFloat.(z) .+ BigFloat.(d) .* sqrt(BigFloat((k - 3) / k)))
            @assert x == want (T, mass, j, x, want)
            final = Q.(x) .- z
            loss += (k - sum(abs2, final) / 2) / count
            recoil = recoil .+ (d .- final) ./ count
        else
            @assert x == v
        end
    end
    for _ = 1:6b
        randn(io, T)
    end
    @test b == fresh.last.events
    @test io == fresh.rng
    @test loss == fresh.last.kinetic_loss
    @test recoil == fresh.last.recoil
    println((; T, mass, count, cooled = b))
end
function reject(T, multi)
    function run()
        g = FourierGrid((2,), (one(T),))
        units, mass = T === Float32 ? (2, 0.67932713f0) : (5, 0.1930459943118172)
        q = nextfloat(zero(T))
        u = nextfloat(floatmin(T), 2)
        rate = inv(floatmin(T))
        gas = (; nσ = rate, mass, velocity = (units * q, zero(T), u), rng = Xoshiro(5))
        ps = [ParticleSet{1,T}(1; q = charge, m) for (charge, m) in ((-1, 1), (1, 4))]
        for (k, p) in enumerate(ps)
            p.id[1] = k
            p.x[1][1] = T(1 / 4)
            p.v[3][1] = u
        end
        velocity = (zero(T), zero(T), u)
        other = (zero(T), zero(T), nextfloat(u))
        streams = ((fraction = 1, velocity = velocity), (fraction = 1, velocity = other))
        law = multi ? (; neutral_streams = streams) : (; neutral_velocity = velocity)
        st = IonizingElectrostaticPIC(
            g,
            ps;
            neutral_inventory = (multi ? one(T) : T(0.5)),
            cross_section = rate,
            E_iz = 0,
            law...,
            elastic_neutral = gas,
            rng = Xoshiro(888),
        )
        init!(st, ps), ps
    end
    subject = run()
    before = deepcopy(H._checkpoint_state(subject...))
    cause = multi ? "target stream inventory" : "remaining neutral inventory"
    @test_throws cause step!(subject..., T(64) / eps(T))
    @test isequal(before, H._checkpoint_state(subject...))
    @test !first(subject).busy[]
    control = run()
    step!(control..., one(T))
    step!(subject..., one(T))
    @test isequal(H._checkpoint_state(subject...), H._checkpoint_state(control...))
end
@testset "Independent cold spectrum and rejection" begin
    for T in (Float32, Float64)
        for m in (1836, 72945)
            represented(T, m)
        end
        for multi in (false, true)
            reject(T, multi)
        end
    end
end
function largestress(T)
    n = 8192
    d = floatmin(T)
    m = T(0.3)
    v = ntuple(_ -> T(1.25) * d, 3)
    u = Base.setindex(v, v[1] - d / 8, 1)
    p = ParticleSet{1,T}(n; q = -1, m = 1)
    foreach((w, x) -> fill!(w, x), p.v, v)
    r = Xoshiro(79535)
    actual = copy(r)
    collide_neutral_mcc!(p, T(1024); nσ = inv(d), T_n = zero(T), m_n = m, u_n = u, rng = actual)
    center = (big.(v) .+ big(m) .* big.(u)) ./ (1 + big(m))
    radius = big(d) * big(m) / (8 * (1 + big(m)))
    for j = 1:n
        ntuple(_ -> randn(r, T), 3)
        @assert rand(r, T) < 1
        z = 2big(rand(r, T)) - 1
        y, x = sincos(2big(pi) * big(rand(r, T)))
        s = sqrt(1 - z^2)
        expected = T.(center .+ radius .* (s * x, s * y, z))
        got = map(a -> a[j], p.v)
        @assert expected == got (T, j, got, expected)
    end
    @test actual == r
    println((; T, n, stat = :matched))
end
@testset "Reference of stress input to full batch timing" begin
    largestress(Float32)
    largestress(Float64)
end
