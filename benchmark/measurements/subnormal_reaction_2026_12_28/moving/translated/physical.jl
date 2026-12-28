isdefined(Main, :H) || include("check.jl")
const physicaldir = mkpath(joinpath(@__DIR__, "physical"))
function physical(T, mass; n = 2^11)
    v = T.((2.75, 0.375, -0.125))
    u = T.((0.125, -0.5, 0.125))
    target = T.((0.625, -0.25, 0.25))
    c = T(1.75)
    dt = T(0.125)
    binding = T(3.0)
    stock = T(4)
    area = T(0.25)
    rng0, gas0 = Xoshiro(45268), Xoshiro(22376)
    h = T(mass)
    function fresh()
        mesh = FourierGrid((8,), (one(T),))
        ps = map([(-1, 1), (1, mass)]) do (charge, m)
            p = ParticleSet{1,T}(n; q = charge, m)
            p.weight .= 1 / n
            p.x[1] .= T(1 / 8)
            foreach((a, x) -> fill!(a, x), p.v, v)
            p
        end
        ps[2].id .+= n
        elastic_neutral = (; nσ = c, mass = h, velocity = u, rng = copy(gas0))
        st = IonizingElectrostaticPIC(
            mesh,
            ps;
            neutral_inventory = stock,
            cross_section = area,
            E_iz = binding,
            neutral_velocity = target,
            rng = copy(rng0),
            elastic_neutral,
        )
        return init!(st, ps), ps
    end
    st, ps = fresh()
    ga, io = copy(gas0), copy(rng0)
    speed = sqrt(sum(abs2, big.(v) .- big.(u)))
    prob = -expm1(-speed * c * dt)
    center = (big.(v) .+ big(h) .* big.(u)) ./ (1 + big(h))
    radius = speed * big(h) / (1 + big(h))
    raw = Vector{NTuple{3,BigFloat}}(undef, n)
    cooled = similar(raw)
    collided, hit = falses(n), falses(n)
    for j = 1:n
        ntuple(_ -> randn(ga, T), 3)
        collided[j] = rand(ga, T) < prob
        if collided[j]
            z = 2big(rand(ga, T)) - 1
            y, x = sincos(2big(pi) * rand(ga, T))
            s = sqrt(1 - z^2)
            raw[j] = center .+ radius .* (s * x, s * y, z)
        else
            raw[j] = big.(v)
        end
        delta = raw[j] .- big.(target)
        energy = sum(abs2, delta) / 2
        hit[j] = energy > binding && rand(io, T) < -expm1(-big(area) * stock * dt * sqrt(2energy))
        cooled[j] = hit[j] ? (big.(target) .+ sqrt((energy - binding) / energy) .* delta) : raw[j]
    end
    # Directly verify the complete signed receipts from represented velocities.
    direct = deepcopy(ps[1])
    collide_neutral_mcc!(direct, dt; nσ = c, m_n = h, T_n = 0, u_n = u, rng = copy(gas0))
    reference = map(i -> Q.(direct.v[i]), (1, 2, 3))
    recoil = map((a, x) -> Q(x) - sum(a) / n, reference, v)
    delta = sum(abs2, Q.(v)) / 2 - sum(a -> sum(abs2, a), reference) / (2n)
    after = @timed step!(st, ps, dt)
    # The cold, single-target API advances both newborn Gaussian triples.
    for _ = 1:(6count(hit))
        randn(io, T)
    end
    @test st.elastic.rng == ga
    @test st.rng == io
    @test st.last.events == count(hit)
    @test st.nextid == 2(n + count(hit)) + 1
    @test st.last.binding == count(hit) * Q(binding) / n
    @test st.elastic.last.bath_energy == delta
    @test st.elastic.last.bath_momentum == recoil
    @test all(iszero, st.inner.E)
    @test length(unique(vcat(ps[1].id, ps[2].id))) == 2(n + count(hit))
    @test all(c -> all(==(target[c]), view(ps[1].v[c], n+1:length(ps[1].weight))), 1:3)
    function worst(expected, p)
        largest = 0.0
        for j = 1:n, k = 1:3
            err = abs(BigFloat(p.v[k][j]) - expected[j][k]) / eps(T)
            largest = max(largest, Float64(err))
        end
        largest
    end
    elastic_err = worst(raw, direct)
    cooled_err = worst(cooled, ps[1])
    @test elastic_err < 64
    @test cooled_err < 128
    directout = deepcopy(H._checkpoint_state(st, ps))
    pfx = joinpath(physicaldir, "$(T)-mass$(mass)")
    save_checkpoint(pfx * ".raw", st, ps)
    archive_run(pfx * ".archive", st, ps; rng_seed = 45268)
    step!(st, ps, dt)
    continued = H._checkpoint_state(st, ps)
    for (loader, ext) in ((load_checkpoint!, ".raw"), (load_archive!, ".archive"))
        run = fresh()
        loader(run..., pfx * ext)
        @test isequal(H._checkpoint_state(run...), directout)
        step!(run..., zero(T))
        @test isequal(H._checkpoint_state(run...), directout)
        step!(run..., dt)
        @test isequal(H._checkpoint_state(run...), continued)
    end
    println((; T, mass, n, elastic = count(collided), ion = count(hit), elastic_err, cooled_err))
end
@testset "Two moving gases at finite mass ratios" begin
    for T in (Float32, Float64), m in (1836, 72945)
        physical(T, m)
    end
end
@show Sys.maxrss()
