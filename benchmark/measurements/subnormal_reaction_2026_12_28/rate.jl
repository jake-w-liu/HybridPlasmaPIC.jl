include("setup.jl")
function rolls(T, k, elastic)
    r = Xoshiro(k)
    if elastic
        ntuple(c -> randn(r, T), 3)
    end
    rand(r, T)
end
function probe(T, W, channel)
    σ = nextfloat(zero(T))
    speed = inv(2eps(T))
    h = inv(floatmin(T))
    pbig = T(-expm1(-big(W) * big(σ) * speed * h))
    pgrid = -expm1(-(W * σ) * speed * h)
    seed = findfirst(
        k -> min(pgrid, pbig) < rolls(T, k, channel === :elastic) < max(pgrid, pbig),
        1:1000,
    )
    @assert seed !== nothing
    draw = rolls(T, seed, channel === :elastic)
    e, i = species = [ParticleSet{1,T}(1; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    i.id[1] = 2
    e.weight[1] = i.weight[1] = T(1 / 8)
    e.x[1][1] = i.x[1][1] = T(0.25)
    e.v[2][1] = speed
    grid = FourierGrid((2,), (one(T),))
    vel = (zero(T), zero(T), zero(T))
    gas = (neutral_inventory = W, cross_section = σ, E_iz = 1, rng = Xoshiro(seed))
    options = if channel === :elastic
        (;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 1,
            rng = Xoshiro(945),
            elastic_neutral = (
                inventory = W,
                cross_section = σ,
                mass = 4,
                velocity = vel,
                thermal_energy = 0,
                rng = Xoshiro(seed),
            ),
        )
    elseif channel === :maxwell
        (; gas..., neutral_thermal_energy = 0)
    elseif channel === :impact
        (; gas..., impact_recoil = (neutral_mass = 5, electron_fraction = 0.5))
    elseif channel === :table
        (; gas..., cross_section = (energy = (0, 1), cross_section = (σ, σ), above_table = :hold))
    elseif channel === :moving
        (; gas..., neutral_velocity = (0, -1, 0))
    else
        gas
    end
    st = init!(IonizingElectrostaticPIC(grid, species; options...), species)
    step!(st, species, h)
    actual = channel === :elastic ? e.v[2][1] != speed : st.last.events > 0
    expected = draw < pbig
    println((; T, W, channel, σ, speed, h, seed, draw, pbig, pgrid, actual, expected))
    flush(stdout)
    return actual == expected
end
@testset "density times area" begin
    for T in (Float32, Float64),
        channel in (:stationary, :moving, :table, :maxwell, :impact, :elastic),
        W in T.((1.375, 1.625))

        @test probe(T, W, channel)
    end
end
