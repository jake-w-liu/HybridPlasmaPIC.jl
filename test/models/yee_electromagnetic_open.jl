# Clouds that end at the walls of a line and clouds that start there.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/yee_electromagnetic.jl")

const DT = 1 / 8
const LAYERED = (; conductive_layer = LAYER)
const LIGHTLIKE = (; relativistic = true)
const ENDING = (; particle_boundary = :terminal_capture)
const DRIFTING = (; particle_boundary = :drift_capture)
const OPEN = (; particle_boundary = :open, max_drift_captures = 5)

# The plate on the left leaves no force on the first particle, which reaches a wall at the end of
# the step. The second one is on the other side of it.
function arriving(x, v)
    first = particles(Float64, (x, (v, 1 / 2, -1 / 4)); q = x < 1 ? -1 / 4 : 1 / 4)
    others = particles(Float64, (2 - x, (0, 1 / 4, 1 / 8)); q = x < 1 ? 1 / 2 : -1 / 4, m = 3)
    shape = YeeTriangularCloud(1 / 16)
    return [first, others], (; ENDING..., shape, waves = 0, left_plate_charge = 1 / 16)
end
# One particle reaches a wall within the step.
leaving(speed = 6) = [
    particles(Float64, (1 / 8, (-speed, 1 / 2, 1 / 4)), (1, (1 / 4, 0, 1 / 2)); q = -1 / 4),
    particles(Float64, (5 / 4, (1 / 4, -1 / 4, 1 / 2)); q = 1 / 2, m = 3),
]
# Neutral particles reach both walls at the same time, and one the wall at the end of the step.
crowd() = [
    particles(Float64, (1 / 2, (-9, 1 / 2, 1 / 4)), (3 / 2, (11, 0, 1 / 2)); q = -1 / 4),
    particles(Float64, (1 / 2, (-8, 0, 1)), (1, (1, 1, 0)), (3 / 2, (8, 1, 0)); q = 0, m = 3),
    particles(Float64, (3 / 2, (4, 1 / 4, 0)); q = 0, m = 3),
]
some() = [
    particles(Float64, (1 / 2, (-8, 1 / 2, 1 / 4)), (3 / 2, (12, 0, 1 / 2)); q = -1 / 4),
    particles(Float64, (3 / 4, (-1 / 2, 1 / 8, 1)), (5 / 4, (1 / 4, 0, 1 / 2)); q = 1 / 4, m = 4),
]
born(population, side, velocity...) =
    (; population, side, weight = 1 / 2, velocity, tag = 10population)
# The first two births cross and arrive at the same time, and the last one arrives at the end of
# the step. The others stay near their wall.
const BIRTHS = (
    born(1, :left, 32.0, 1.0, 0.5),
    born(2, :right, -32.0, -0.5, 1.0),
    born(2, :left, 1.0, 0.5, 0.0),
    born(1, :right, -1.0, 0.0, 0.5),
    born(1, :left, 16.0, 0.0, 0.25),
)

"One source for each wall and kind of particle. `flux` is a number or a profile."
source(population, side, flux; more...) = (; population, side, flux, weight = 1 / 32, more...)
const PULSE = (times = (0, 1 / 4, 1 / 2), values = (0, 1, 1 / 2))
# This flux begins and ends within a step, and the sum of its births is a whole number.
const BURST = (times = (1 / 16, 3 / 32, 3 / 16), values = (2, 4, 0))
const COLD = (temperature = (1 / 2, 1 / 4, 1 / 8), drift = (1 / 8, -1 / 4))
const THERMAL = (
    source(1, :left, 1 / 3; COLD..., tag = 7),
    source(2, :right, PULSE; temperature = COLD.temperature),
    source(2, :left, BURST; COLD...),
)
const SCHEDULED = (
    source(1, :left, 1 / 3; velocity = (32, 1 / 2, 1 / 4), tag = 7),
    source(2, :right, PULSE; velocity = (-1, 1 / 4, 0)),
    source(2, :left, BURST; velocity = (3 / 4, 0, 1 / 2)),
)
drawn(sources; more...) = (; OPEN..., thermal_inflow = (; seed = 3, sources, more...))
timed(sources; more...) =
    (; OPEN..., capture_newborns = true, scheduled_inflow = (; sources, more...))

"The weight that a source has given until `t`."
supplied(flux::Real, t) = Q(flux) * t
function supplied(flux, t)
    times, values = Q.(flux.times), Q.(flux.values)
    return sum(2:length(times)) do i
        since = clamp(t - times[i-1], 0, times[i] - times[i-1])
        rise = (values[i] - values[i-1]) / (times[i] - times[i-1])
        since * (values[i-1] + rise * since / 2)
    end
end

@testset "A particle ends at a wall, $name" for (name, species, options, number) in (
    ("last", arriving(1 / 2, -4)..., 1),
    ("last, layer", arriving(3 / 2, 4)[1], (; arriving(3 / 2, 4)[2]..., LAYERED...), 1),
    ("last, fast", arriving(15 / 8, 1)[1], (; arriving(15 / 8, 1)[2]..., LIGHTLIKE...), 1),
    ("within", leaving(), DRIFTING, 1),
    ("within, layer", leaving(), (; DRIFTING..., LAYERED...), 1),
    ("within, fast, layer", leaving(5 / 4), (; DRIFTING..., LIGHTLIKE..., LAYERED...), 1),
    ("many", crowd(), (; DRIFTING..., max_drift_captures = 5), 5),
)
    st, _ = start(species; options...)
    r, _ = check_step(st, species, DT)
    @test length(r.arrived) == number
    r, _ = check_step(st, species, DT)
    @test isempty(r.arrived)
end

@testset "Neutral arrivals leave the waves alone, $options" for options in (DRIFTING, OPEN)
    # Neutral particles arrive in every step, at a new time in each of them.
    row(k) = (3 / 16 * k, (-8 / 5, 1 / 2, 1 / 4))
    st, species = start([particles(Float64, row.(1:8)...; q = 0)]; options...)
    empty, none = start([particles(Float64, (1, (0, 0, 0)); q = 0)]; options...)
    energy = yee_modified_energy(st, DT)
    for k = 1:7
        step!(st, species, DT)
        step!(empty, none, DT)
        @test nparticles(species[1]) == 8 - k
        @test (st.fields.E, st.fields.B) == (empty.fields.E, empty.fields.B)
    end
    @test yee_modified_energy(st, DT) ≈ energy rtol = 64eps()
end

@testset "Particles start at the walls and cross, $options" for options in ((;), LAYERED)
    st, species = start(some(); OPEN..., capture_newborns = true, options...)
    r, d = check_step(st, species, DT; births = births(st, species, BIRTHS), inflow = BIRTHS)
    @test (length(r.hits), length(unique(r.hits)), last(r.hits)) == (5, 4, DT)
    @test [ps.id for ps in species] == [[8], [3, 4, 7]]
    @test species[2].tag == [0, 0, 20]
    @test d.left_plate_charge + d.right_plate_charge == -total(p -> p.q * p.w, rows(species))
    r, _ = check_step(st, species, DT)
    @test isempty(r.arrived)
end

@testset "An open wall gives energy to a slow particle that the plate holds back" begin
    slow = particles(Float64, (1 / 64, (-1 / 4, 0, 0)), (1, (0, 1 / 4, 1 / 8)); q = 1 / 4)
    st, species = start([slow]; OPEN..., waves = 0, left_plate_charge = 8)
    r, d = check_step(st, species, DT)
    @test length(r.arrived) == 1
    @test d.drift_capture.last.wall_energy[1] < 0
    # The records of both steps are checked again by the next one.
    r, d = check_step(st, species, DT)
    @test isempty(r.arrived)
    @test d.open_boundary.cumulative_reservoir_energy[1] < 0
end

const SOURCES = (("warm", drawn(THERMAL), THERMAL), ("equal", timed(SCHEDULED), SCHEDULED))
@testset "Sources of $name particles" for (name, options, sources) in SOURCES
    st, species = start(some(); options...)
    twin, others = start(some(); options...)
    given = zeros(Int, 3)
    for k = 1:5
        step!(twin, others, DT)
        o = diagnose(twin, others).open_boundary
        new = o.last === nothing ? [] : o.last.births
        check_step(st, species, DT; births = births(st, species, new))
        weights = [supplied(s.flux, k * Q(DT)) for s in sources]
        counts, before = floor.(Int, 32 .* weights), given
        given = counts
        listed = name == "warm" ? o.thermal_sources : o.scheduled_sources
        @test [s.cumulative_birth_count for s in listed] == counts
        @test [s.last_birth_count for s in listed] == counts .- before
        @test [s.pending_weight for s in listed] == weights .- counts .// 32
        @test [(s.population, s.side) for s in listed] == [(s.population, s.side) for s in sources]
        order = [s for (s, number) in zip(sources, counts .- before) for _ = 1:number]
        @test [b.tag for b in new] == [get(s, :tag, 0) for s in order]
        name == "equal" && @test [b.velocity for b in new] == [s.velocity for s in order]
    end
    @test given == [6, 10, 9]
end

"The largest distance between the values and a uniform distribution, in units of its scatter."
function misfit(values)
    x, n = sort(values), length(values)
    return maximum(k -> max(k / n - x[k], x[k] - (k - 1) / n), 1:n) * sqrt(n)
end

@testset "Births follow the temperature and drift of their time" begin
    # The first step opens before the first time, the second between two and the third at the end.
    heating = (times = (1 / 16, 3 / 16), values = ((1, 1 / 2, 1 / 4), (3, 1 / 4, 1)))
    turning = (times = (0, 1 / 4), values = ((0, 1), (1, 0)))
    many, light = 1500, 2.0^-20
    gas = (; population = 1, side = :right, flux = 8 * many * light, weight = light)
    sources = ((; gas..., temperature = heating, drift = turning),)
    options = (; OPEN..., thermal_inflow = (; seed = 3, sources), waves = 0)
    st, species = start([particles(Float64; q = 0, m = 2)]; options...)
    heats = ((1, 1 / 2, 1 / 4), (2, 3 / 8, 5 / 8), (3, 1 / 4, 1))
    drifts = ((0, 1), (1 / 2, 1 / 2), (1, 0))
    for (heat, drift) in zip(heats, drifts)
        step!(st, species, DT)
        after = [b.velocity for b in diagnose(st, species).open_boundary.last.births]
        @test length(after) == many
        @test all(v -> v[1] < 0, after)
        # A right distribution exceeds the distance 2 with probability 7e-4.
        @test misfit([exp(-v[1]^2 / heat[1]) for v in after]) < 2
        for d = 1:2
            variance, shifted = heat[d+1] / 2, [v[d+1] - drift[d] for v in after]
            @test abs(sum(shifted)) < 5sqrt(many * variance)
            @test sum(abs2, shifted) ≈ many * variance rtol = 5sqrt(2 / many)
        end
    end
end

@testset "Arrivals that a model does not allow" begin
    calm(kind, rows...; options...) =
        start([particles(Float64, rows...; q = 0)]; waves = 0, kind..., options...)
    # The plate holds back a slow particle, which could not reach the wall by itself.
    slow() = [particles(Float64, (1 / 64, (-1 / 4, 0, 0)); q = 1 / 4)]
    left, right, later = (1 / 2, (-8, 0, 0)), (3 / 2, (8, 0, 0)), (3 / 2, (6, 0, 0))
    ends = (1 / 2, (-4, 0, 0)), (3 / 2, (4, 0, 0))
    near, far = (1 / 16, (-1, 0, 0)), (1 / 8, (-1, 0, 0))
    barred = (; DRIFTING..., waves = 0, left_plate_charge = 8)
    for (message, run) in (
        "requires exact terminal contact" => calm(ENDING, left),
        "contact must be unique" => calm(ENDING, ends...),
        "unique earliest hit" => calm(DRIFTING, left, right),
        "a second electromagnetic exit" => calm(DRIFTING, left, later),
        "exceeds max_drift_captures" => calm(OPEN, left, left, right; max_drift_captures = 2),
        "negative represented wall energy" => start(slow(); barred...),
        "single exit" => calm(DRIFTING, near, far; LIGHTLIKE...),
        "exact endpoint contact" => calm(ENDING, near; LIGHTLIKE...),
        "extract physical wall energy" => start(slow(); barred..., LIGHTLIKE...),
    )
        check_rejected(() -> step!(run..., DT), message, run...)
    end
end

@testset "Births that a model does not allow" begin
    st, species = start(some(); OPEN...)
    row = born(1, :left, 1.0, 0.0, 0.0)
    refuse(message, inflow) =
        check_rejected(() -> step!(st, species, DT; inflow), message, st, species)
    single(; change...) = ((; row..., change...),)
    refuse("ordered tuple or vector", 1)
    refuse("inflow rows require", ((; population = 1),))
    refuse("existing species slot", single(population = 3))
    refuse("side must be :left or :right", single(side = :top))
    refuse("weight must be finite and positive", single(weight = 0))
    refuse("three finite Cartesian components", single(velocity = (1, NaN, 0)))
    refuse("representably inward", single(velocity = (-1, 0, 0)))
    refuse("tag must fit", single(tag = -1))
    refuse("newborn must finish", single(velocity = (32, 0, 0)))
    # A refused step uses no identity.
    step!(st, species, DT; inflow = [row])
    @test species[1].id == [5]
    species[1].id[1] = typemax(UInt64)
    init!(st, species)
    refuse("overflow", (row,))

    busy(options) = start(some(); options...)
    changed(; change...) = ((; THERMAL[1]..., change...),)
    cooling = (times = (0, 1), values = ((1000, 1, 1), (1, 1, 1)))
    for (message, options) in (
        "per-step birth limit" => drawn(changed(flux = 9); max_births = 35),
        "newborn must finish" => drawn(changed(temperature = (1000, 1, 1))),
        "newborn must finish" => drawn(changed(temperature = cooling)),
        "newborn must finish" => (; timed(SCHEDULED)..., capture_newborns = false),
    )
        run = busy(options)
        check_rejected(() -> step!(run..., DT), message, run...)
    end
    st, species = busy(timed(SCHEDULED))
    refuse("cannot override a configured source", (row,))
    species[1].id[1] = typemax(UInt64)
    init!(st, species)
    refuse("exhausted particle IDs", nothing)
end

# Damaged records of the captures and births of the first step.
captured(change, name) = put(change, :capture_history, name, 1)
flown(change, place...) = put(change, :drift_contact, place...)
issued(change, place...) = put(change, :inflow_history, place...)
const RECORDS = Dict(
    "last" => [
        "terminal event source" => put(-, :capture_history, :last_event, :velocity, 1),
        "first terminal capture differs" => captured(raise, :total_kinetic),
    ],
    "within" => ["drift capture time" => flown(raise, :elapsed)],
    "many" => [
        "typed flight receipt" => flown(empty, :clusters),
        "grouped arrival differs" => flown(-, :clusters, 1, :arrivals, 1, :velocity, 1),
        "work after an exact endpoint contact" => flown(raise, :final_live_work),
        "first electromagnetic capture group differs" => captured(raise, :total_kinetic),
        "cumulative wall work or impulse" => captured(x -> -1 - x, :total_kinetic),
    ],
    "births" => [
        "invalid particle or ID phase" => issued(-, :last, :particles, 1, :velocity, 1),
        "invalid particle or ID phase" => issued(zero, :last, :particles, 1, :velocity, 1),
        "first electromagnetic inflow differs" => issued(raise, :total, :kinetic, 1),
        # The sum over all particles and the signs still agree.
        "exceeds species receipts" =>
            issued(x -> x - 1 // 64, :population_charges, 1) ∘
            issued(x -> x + 1 // 64, :population_charges, 2),
    ],
)

@testset "A run with open walls continues from a file, $name" for (name, species, options) in (
    ("last", arriving(1 / 2, -4)...),
    ("last, fast", arriving(15 / 8, 1)[1], (; arriving(15 / 8, 1)[2]..., LIGHTLIKE...)),
    ("within", leaving(), DRIFTING),
    ("within, fast, layer", leaving(5 / 4), (; DRIFTING..., LIGHTLIKE..., LAYERED...)),
    ("many", crowd(), (; DRIFTING..., max_drift_captures = 5)),
    ("births", some(), (; OPEN..., capture_newborns = true, LAYERED...)),
    ("warm", some(), drawn(THERMAL)),
    ("equal", some(), timed(SCHEDULED)),
)
    inflow = name == "births" ? BIRTHS : nothing
    refused = Pair["schema"=>put(raise, :schema_version)]
    append!(refused, get(RECORDS, name, Pair[]))
    fresh() = start(deepcopy(species); options...)
    check_restart(fresh, (st, ps) -> step!(st, ps, DT; inflow); refused)
    # A new start forgets the captures of the last step.
    st, ps = fresh()
    step!(st, ps, DT; inflow)
    state = H._checkpoint_state(init!(st, ps), ps)
    @test get(state, :drift_contact, nothing) === nothing
    @test get(state, :relativistic_capture_opening, nothing) === nothing
end

@testset "Invalid sources" begin
    build(options) = () -> start(some(); options...)
    warm(; change...) = build(drawn(((; THERMAL[1]..., change...),)))
    equal(; change...) = build(timed(((; SCHEDULED[1]..., change...),)))
    closed(options) = build((; options..., particle_boundary = :reject, max_drift_captures = 1))
    profile(times, values) = (; times, values)
    fast_pair = (; DRIFTING..., LIGHTLIKE..., max_drift_captures = 2)
    pair = ((1, 1, 1), (1, 1, 1))
    both = (; thermal_inflow = (; seed = 1, sources = THERMAL), timed(SCHEDULED)...)
    check_inputs(
        "requires max_drift_captures=1" => build(fast_pair),
        "a capture limit above one" => build((; max_drift_captures = 2)),
        "capture_newborns requires" => build((; capture_newborns = true)),
        "select one of" => build(both),
        "thermal_inflow requires particle_boundary" => closed(drawn(THERMAL)),
        "requires seed and sources" => build((; OPEN..., thermal_inflow = (; seed = 1))),
        "seed must be an integer" => build(drawn(THERMAL; seed = 0.5)),
        "max_births must be" => build(drawn(THERMAL; max_births = 0)),
        "thermal inflow requires an ordered nonempty" => build(drawn(())),
        "flux, weight and temperature" => build(drawn(SCHEDULED)),
        "must be a positive Int index" => warm(population = 0),
        "missing population" => warm(population = 3),
        "side must be :left or :right" => warm(side = 1),
        "flux must be finite and positive" => warm(flux = 0),
        "marker weight must be finite" => warm(weight = Inf),
        "tag must fit" => warm(tag = 2^32),
        "flux profile requires times" => warm(flux = (; times = (0, 1))),
        "times must be an ordered list" => warm(flux = profile(1, 1)),
        "must be finite and nonnegative" => warm(flux = profile((0, 1), (-1, 1))),
        "at least two matching" => warm(flux = profile((0, 1), (1, 1, 1))),
        "profile times must strictly increase" => warm(flux = profile((1, 1), (1, 1))),
        "three finite positive thermal energies" => warm(temperature = (0, 1, 1)),
        "drift requires finite" => warm(drift = (NaN, 0)),
        "temperature profile requires times" => warm(temperature = (; times = (0, 1))),
        "requires matching knots" => warm(temperature = profile((0, 1), pair[1:1])),
        "profile times must strictly increase" => warm(temperature = profile((1, 1), pair)),
        "knots require 2 real components" => warm(drift = profile((0, 1), pair)),
        "scheduled_inflow requires particle_boundary" =>
            closed((; timed(SCHEDULED)..., capture_newborns = false)),
        "scheduled_inflow requires sources" => build((; OPEN..., scheduled_inflow = (;))),
        "scheduled inflow requires an ordered nonempty" => build(timed(())),
        "flux, weight and velocity" => build(timed(THERMAL)),
        "representably inward" => equal(velocity = (0, 0, 0)),
    )
end
