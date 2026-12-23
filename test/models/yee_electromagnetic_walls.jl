# Clouds that return from the walls of a closed line.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/yee_electromagnetic.jl")

const DT = 1 / 8
const INSIDE = (1, (1 / 4, 0, 1 / 2))
slow() = [
    particles(Float64, (1 / 2, (-6, 1 / 2, 1 / 4)), (1 / 4, (-4, 0, 1)), INSIDE; q = -1 / 4),
    particles(Float64, (7 / 4, (4, -1 / 4, 1 / 2)); q = 1 / 2, m = 3),
]
# The first particle meets three walls in a step and the second meets two.
quick() = [
    particles(Float64, (1 / 2, (-48, 3 / 4, -5 / 8)); q = -1 / 4),
    particles(Float64, (3 / 2, (24, -1 / 2, 1 / 4)); q = 1 / 2, m = 3),
]
const FAST = 5 / 4
near_light() = [
    particles(Float64, (1 / 8, (-FAST, 1 / 2, -1 / 4)), INSIDE; q = -1 / 4),
    particles(Float64, (15 / 8, (FAST, -1 / 4, 1 / 2)); q = 1 / 2, m = 3),
]

# What a wall leaves of the velocity, for each wall.
reflect(normal, tangent = (1, 1)) =
    (p, side, v, k) -> [-Q(normal[side]) * v[1]; Q.(Float64.(Q(tangent[side]) .* v[2:3]))]
# The normal part of the momentum shrinks.
function shrink(normal)
    return function (p, side, v, k)
        c = Q(3) / 2
        u = v ./ root(1 - sum(abs2, v) / c^2)
        u[1] *= -Q(normal[side])
        return u ./ root(1 + sum(abs2, u) / c^2)
    end
end
# The velocities that a model of the same kind has drawn.
function drawn(fresh)
    st, species = fresh()
    step!(st, species, DT)
    found = Dict()
    for c in diagnose(st, species).specular_wall.contacts
        place = get(c, :contact, c)
        after = haskey(c, :ideal_outgoing) ? c.ideal_outgoing : c.outgoing
        found[place.population, place.slot, get(c, :ordinal, 1)] = collect(after)
    end
    return (p, side, v, k) -> found[p.population, p.slot, k]
end

restitution(coefficient; more...) = (; law = :restitution, coefficient, more...)
mixed(laws...; options...) = (; particle_boundary = :mixed, wall_laws = laws, options...)
drawing(laws...; options...) = mixed(laws...; wall_seed = 5, max_wall_contacts = 9, options...)
const HOT = (law = :thermal, temperature = (8, 1 / 4, 1 / 2))
const MOVING = (; HOT..., drift = (1 / 2, -1 / 4))
const SHEATH = (law = :sheath, temperature = (8, 1 / 4, 1 / 2), wall_potential = -40)
const RELATIVISTIC = (law = :thermal, temperature = 1 / 2)
const WARM = mixed(RELATIVISTIC, :specular; wall_seed = 5)
const MIRROR = (particle_boundary = :specular,)
const PASSIVE = (; MIRROR..., normal_restitution = (3 / 4, 1 / 2))
const THRICE = (; max_wall_contacts = 3)
const LAYERED = (; conductive_layer = LAYER)
const LIGHTLIKE = (; relativistic = true)
const ROUGH = mixed(restitution(3 / 4; tangential = 1 / 3), restitution(1 / 2))

# Particles, options, number of contacts and law. Drawn velocities have no law here.
const WALLS = (
    mirror = (slow, MIRROR, 3, reflect((1, 1))),
    passive = (slow, PASSIVE, 3, reflect((3 / 4, 1 / 2))),
    mirror_often = (quick, (; MIRROR..., THRICE..., LAYERED...), 5, reflect((1, 1))),
    passive_often = (quick, (; PASSIVE..., THRICE...), 3, reflect((3 / 4, 1 / 2))),
    rough = (quick, (; ROUGH..., THRICE..., LAYERED...), 3, reflect((3 / 4, 1 / 2), (1 / 3, 1))),
    hot = (slow, drawing(HOT, :specular), 3, nothing),
    moving = (slow, drawing(MOVING, HOT), 3, nothing),
    sheath = (slow, drawing(SHEATH, SHEATH), 3, nothing),
    fast_mirror = (near_light, (; MIRROR..., LIGHTLIKE...), 2, reflect((1, 1))),
    fast_passive = (
        near_light,
        (; PASSIVE..., LIGHTLIKE..., LAYERED...),
        2,
        shrink((3 / 4, 1 / 2)),
    ),
    fast_hot = (near_light, (; WARM..., LIGHTLIKE...), 2, nothing),
)

# What the wall and the sheath before it exchange, from the contacts of one step.
function check_sheath(st, species)
    wall, s = diagnose(st, species).specular_wall, setup(st)
    for (side, name) in enumerate((:left, :right))
        here = filter(c -> c.contact.side === name, wall.contacts)
        turned, passed = 0, []
        for c in here
            ps = species[c.contact.population]
            barrier, m, w = Q(ps.q) * -40, Q(ps.m), Q(ps.weight[c.contact.slot])
            if m * c.incoming[1]^2 / 2 <= barrier
                turned += 1
                @test c.ideal_outgoing == (-c.incoming[1], c.incoming[2:3]...)
            else
                left(v) = w * (m * sum(abs2, v) / 2 - barrier)
                push!(passed, (w, Q(ps.q) * w, left(c.incoming), left(c.ideal_outgoing)))
            end
        end
        sheath = wall.sheath[side]
        @test (sheath.turned, sheath.transmitted) == (turned, length(passed))
        number, charge, incoming, emitted = [total(row -> row[k], passed) for k = 1:4]
        @test sheath.number_each_way == number
        @test sheath.charge_each_way == charge
        @test sheath.incoming_kinetic == incoming
        @test sheath.emitted_kinetic == emitted
        @test sheath.sheath_work_in == 40charge
        @test sheath.sheath_work_out == -40charge
    end
end

@testset "Contacts with a wall, $name" for name in keys(WALLS)
    some, options, number, law = WALLS[name]
    fresh() = start(some(); options...)
    st, species = fresh()
    turn = law === nothing ? drawn(fresh) : law
    r, d = check_step(st, species, DT; turn)
    @test length(r.contacts) == number
    wall = d.specular_wall
    if name === :moving
        push = [dot(wall.wall_vector_impulse[1][2:3], Q.(MOVING.drift)), 0]
        @test collect(wall.wall_work) == push
        @test collect(wall.wall_frame_heat) == collect(wall.wall_energy_transfer) .- push
    else
        @test wall.wall_work == (0, 0)
    end
    name === :sheath && check_sheath(st, species)
    name === :fast_hot && @test [c.law for c in wall.contacts] == [:thermal, :specular]
    # The fields of the first step now act on the particles, too.
    law === nothing && continue
    _, d = check_step(st, species, DT; turn)
    # Both particles meet the left wall again. Three quarters of their velocities, which now have
    # many digits, are not numbers of the grid precision.
    name === :passive_often && @test !iszero(d.specular_wall.velocity_rounding_work[1])
end

"The largest distance between the values and a uniform distribution, in units of its scatter."
function misfit(values)
    x, n = sort(values), length(values)
    return maximum(k -> max(k / n - x[k], x[k] - (k - 1) / n), 1:n) * sqrt(n)
end

# Many particles without weight meet the left wall in one step. A right distribution exceeds the
# distance 2 with probability 7e-4.
const MANY = 1500
function rain(speed; along = (1 / 8, 1 / 4), q = 0, m = 2, weight = 0, number = MANY, options...)
    drops = particles(Float64, fill((1 / 8, (-speed, along...)), number)...; q, m, weight)
    st, species = start([drops]; waves = 0, options...)
    step!(st, species, DT)
    return diagnose(st, species).specular_wall.contacts
end

@testset "A $name wall draws from its distribution" for name in (:moving, :sheath)
    contacts = rain(4; q = name === :sheath ? -1 / 4 : 0, WALLS[name][2]...)
    after = [Float64.(c.ideal_outgoing) for c in contacts]
    @test length(after) == MANY
    # A particle gains the energy 10 in the sheath.
    gain = name === :sheath ? 10 : 0
    @test misfit([exp(-(v[1]^2 - gain) / 8) for v in after]) < 2
    drift = name === :sheath ? (0, 0) : MOVING.drift
    for d = 1:2
        variance, shifted = HOT.temperature[d+1] / 2, [v[d+1] - drift[d] for v in after]
        @test abs(sum(shifted)) < 5sqrt(MANY * variance)
        @test sum(abs2, shifted) ≈ MANY * variance rtol = 5sqrt(2 / MANY)
    end
end

@testset "A particle that only just crosses the sheath turns before the wall" begin
    # Its energy 5 * 2^2 / 2 is the height -40 * -1/4 of the barrier.
    contact = only(rain(2; q = -1 / 4, m = 5, number = 1, WALLS.sheath[2]...))
    @test contact.ideal_outgoing == (2, 1 / 8, 1 / 4)
end

# The heat is the thermal energy in units of the rest energy of a particle.
@testset "A wall of heat $heat draws velocities near the speed of light" for heat in (1 / 9, 1)
    hot = (; RELATIVISTIC..., temperature = heat * 2 * 1.5^2)
    warm = mixed(hot, :specular; wall_seed = 5)
    after = [Float64.(c.outgoing) for c in rain(FAST; warm..., LIGHTLIKE...)]
    @test length(after) == MANY
    # The part of the momentum flux above the energy y of a particle, in units of its mass.
    function above(v)
        z = (1 / sqrt(1 - sum(abs2, v) / 1.5^2) - 1) / heat
        return exp(-z) * (1 + z + heat / (1 + heat) * z^2 / 2)
    end
    @test misfit(above.(after)) < 2
    @test misfit([v[1]^2 / sum(abs2, v) for v in after]) < 2
    @test misfit([mod2pi(atan(v[3], v[2])) / 2pi for v in after]) < 2
end

@testset "Each contact and step draws anew" begin
    st, species = start(slow(); drawing(HOT, HOT)...)
    speeds = Q[]
    for _ = 1:8
        step!(st, species, DT)
        wall = diagnose(st, species).specular_wall
        append!(speeds, [abs(c.ideal_outgoing[1]) for c in wall.contacts])
    end
    @test length(speeds) > 4
    @test allunique(speeds)
end

@testset "A wall can keep almost all of the speed, or give almost the speed of light" begin
    almost = (; PASSIVE..., normal_restitution = (prevfloat(1.0), 1), LIGHTLIKE...)
    # With the nearest numbers as its components this velocity would gain speed.
    c = only(rain(1.4; along = (0.24, 0.12), weight = 1, number = 1, almost...))
    @test 0 < sum(abs2, c.outgoing) <= sum(abs2, c.incoming)
    all_of_it = (; MIRROR..., normal_restitution = (1, 1 / 2))
    @test only(rain(4; weight = 1, number = 1, all_of_it...)).wall_heat == 0
    hot = mixed((; RELATIVISTIC..., temperature = 2.0^100), :specular; wall_seed = 1)
    for c in rain(1.2; weight = 1, number = 50, hot..., LIGHTLIKE...)
        @test 1.4999 < sqrt(sum(abs2, c.outgoing)) < 1.5
    end
end

@testset "Contacts at the end of a step or beyond the limit" begin
    drop(x, v; options...) =
        start([particles(Float64, (x, (v, 0, 0)); q = 0)]; waves = 0, MIRROR..., options...)
    for (message, run) in (
        "strict interior contact time" => drop(1 / 2, -4),
        "reaches a second wall" => drop(1 / 2, -24),
        "exceeds max_wall_contacts" => drop(1 / 2, -48; max_wall_contacts = 2),
        "rounds onto a plate" => drop(1 / 64, -1 / 4; normal_restitution = (nextfloat(0.0), 1)),
    )
        check_rejected(() -> step!(run..., DT), message, run...)
    end
end

const FIRST = (:specular_history, :contacts, 1)
@testset "A run with walls continues from a file, $name" for name in keys(WALLS)
    some, options, _, _ = WALLS[name]
    law = if name in (:passive, :passive_often, :fast_passive)
        "restitution coefficients differ" => put(prevfloat, :normal_restitution, 1)
    elseif name === :rough
        "plate laws" => put(prevfloat, :mixed_wall, :laws, 1, :tangential)
    elseif haskey(options, :wall_seed)
        "seed" => put(raise, :mixed_wall, :seed)
    else
        "schema" => put(raise, :schema_version)
    end
    receipt = if name in (:mirror, :mirror_often, :passive, :passive_often)
        place = name === :mirror ? FIRST : (FIRST..., :contact)
        "contacts differ" => put(raise, place..., :elapsed)
    elseif name === :fast_mirror
        "wall momentum differs" => put(raise, :specular_history, :wall_momentum, 1)
    elseif haskey(options, :relativistic)
        "contact transfer differs" => put(raise, :specular_history, :balance, :wall_heat, 1)
    else
        "contacts differ" => put(raise, FIRST..., :wall_heat)
    end
    refused = Pair[law, receipt]
    if name === :rough
        # All sums agree, but not with the fields before the step.
        shift(place...) = put(raise, :layer_history, place...)
        losses = shift(:last_face_loss, 1) ∘ shift(:total_face_loss, 1)
        append!(
            refused,
            [
                "contact limit differs" => put(raise, :max_wall_contacts),
                "requires its opening state" => put(nothing, :specular_history),
                "clock differs" => put(raise, :specular_history, :time),
                "layer receipts differ" => losses ∘ shift(:last_defect) ∘ shift(:total_defect),
            ],
        )
    end
    check_restart(() -> start(some(); options...), (st, ps) -> step!(st, ps, DT); refused)
end

@testset "Laws that change nothing are left out" begin
    laws(options) = start(slow(); options...)[1]._specular.mixed.laws
    @test laws(mixed(restitution(1), restitution(1; tangential = 1))) == (:specular, :specular)
    resting, smooth = (; MOVING..., drift = (0, 0)), restitution(1 / 2; tangential = 1)
    @test laws(drawing(resting, smooth)) == (HOT, restitution(1 / 2))
end

@testset "Invalid walls" begin
    build(; options...) = () -> start(slow(); options...)
    left(law) = build(; drawing(law, :specular)...)
    rough(tangential) = build(; mixed(restitution(1; tangential), :specular)...)
    small = Q(2)^-1100
    check_inputs(
        "supply restitution coefficients in" => build(; ROUGH..., normal_restitution = (1, 1)),
        "require max_wall_contacts=1" => build(; WARM..., LIGHTLIKE..., max_wall_contacts = 2),
        "requires max_wall_contacts=1" => build(; MIRROR..., LIGHTLIKE..., max_wall_contacts = 2),
        "require particle_boundary=:mixed" => build(; MIRROR..., wall_seed = 1),
        "require particle_boundary=:specular" => build(; max_wall_contacts = 2),
        "left and right laws" => build(; mixed(:specular)...),
        "requires integer wall_seed" => build(; mixed(HOT, HOT)...),
        "requires a diffuse plate" => build(; ROUGH..., wall_seed = 1),
        "one stationary law per face" => left(1),
        "invalid stationary law" => left((; law = :other)),
        "real number in [0, 1]" => rough(2),
        "distinct from one" => rough(1 - Q(2)^-80),
        "must remain nonzero" => rough(small),
        "unexpected thermal plate" => left((; HOT..., tangential = 1)),
        "plate temperature must be finite" => left((; HOT..., temperature = (0, 1, 1))),
        "finite wall_potential" => left((; SHEATH..., wall_potential = NaN)),
        "sheath potential must survive" => left((; SHEATH..., wall_potential = small)),
        "finite y and z velocities" => left((; HOT..., drift = (1,))),
        "drift must survive" => left((; HOT..., drift = (small, 0 * small))),
        "one law per plate" => build(; mixed(HOT)..., LIGHTLIKE...),
        "scalar thermal energy" => build(; mixed(HOT, HOT; wall_seed = 1)..., LIGHTLIKE...),
        "at least one thermal plate" => build(; mixed(:specular, :specular)..., LIGHTLIKE...),
        "relativistic thermal plate requires integer" =>
            build(; mixed(RELATIVISTIC, :specular)..., LIGHTLIKE...),
    )
end
