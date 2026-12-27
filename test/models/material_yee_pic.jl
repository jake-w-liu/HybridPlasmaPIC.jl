# Particles in a conducting box whose walls return or keep them.
using HybridPlasmaPIC, Test, Main.TestSupport, Serialization
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/material_yee.jl")

const DT = 1 / 8
const FLAT = ((4, 3), (3 / 4, 1))
const DEEP = ((4, 3, 2), (3 / 4, 1, 5 / 4))
box((n, dx); T = Float64) = grid(T, n, dx, map(_ -> :pec, n))
restitution(coefficient; more...) = (; law = :restitution, coefficient, more...)

sheath(wall_potential) = (; law = :sheath_capture, wall_potential)

# Three particles meet one or more walls and one stays inside. Of two without a charge, one meets
# a wall at the end of the step and the other an edge of the box.
function crowd(T, D)
    rows = [
        ((3 / 8, 1 / 4, 1 / 4), (-4, -9 / 2, 1 / 2)),
        ((11 / 4, 5 / 2, 9 / 4), (3, 8, 5)),
        ((5 / 4, 3 / 2, 1), (3 / 4, -1 / 2, 1)),
        ((23 / 8, 2, 1 / 2), (5, 1, -2)),
    ]
    neutral = [((1 / 2, 2, 1 / 2), (-4, 0, 0)), ((1 / 4, 1 / 8, 5 / 4), (-4, -2, 1))]
    return [particles(T, D, rows; q = -1 / 4), particles(T, D, neutral; q = 0, m = 3)]
end
"The same below the speed of light, which is 3/2."
function rapid()
    rows = [
        ((1 / 16, 1), (-5 / 4, 1 / 4, 1 / 2)),
        ((47 / 16, 47 / 16), (1, 3 / 4, 0)),
        ((5 / 4, 3 / 2), (3 / 4, -1 / 2, 1)),
    ]
    edge = [((1 / 16, 1 / 32), (-1, -1 / 2, 1 / 2))]
    return [particles(Float64, 2, rows; q = -1 / 4), particles(Float64, 2, edge; q = 0, m = 3)]
end

function born(step, id, side, position, velocity; population = 1)
    label = (; id = UInt64(id), tag = UInt32(7))
    return (; step, population, axis = 1, side, position, velocity, weight = 1 / 4, label...)
end
const BIRTHS = (
    born(1, 11, -1, (0.0, 1.5), (8.0, 1.0, 0.5)),
    born(2, 12, 1, (3.0, 0.75), (-1.0, 0.5, 0.0)),
    born(2, 3, -1, (0.0, 2.25), (0.5, 0.0, 1.0); population = 2),
)

"A model with the field of its charge and, unless `waves` is zero, other fields."
function start(shape, species; T = Float64, waves = 1 / 4, options...)
    g = box(shape; T)
    build(; more...) = MaterialYeePIC(g, species; dt = DT, c = 3 / 2, options..., more...)
    (; fields) = material_yee_snapshot(build())
    # The curl of any fields has no sources.
    twisted = fill_fields!(YeeFields(g), waves, waves, g)
    foreach((a, b) -> a .+= T.(b), fields.E, curl(twisted.B, g, false))
    foreach((a, b) -> a .+= T.(b), fields.B, curl(twisted.E, g, true))
    return build(; fields)
end

"The velocity after a contact with walls that draw no numbers."
function bounce(laws; relativistic = false)
    return function (p, sides, v, k)
        met = [side == 0 ? nothing : laws[d][side < 0 ? 1 : 2] for (d, side) in enumerate(sides)]
        ends = map(enumerate(met)) do (d, law)
            stays =
                law === :capture || (
                    law isa NamedTuple &&
                    law.law === :sheath_capture &&
                    p.m * v[d]^2 > 2 * p.q * Q(law.wall_potential)
                )
            stays ? sides[d] : 0
        end
        any(!iszero, ends) && return Tuple(ends)
        gamma(sign, w) = relativistic ? root(1 + sign * sum(abs2, w) / Q(3 / 2)^2) : Q(1)
        u = v ./ gamma(-1, v)
        for (d, law) in enumerate(met)
            law === nothing && continue
            slows = law isa NamedTuple && law.law === :restitution
            u[d] *= slows ? -Q(law.coefficient) : -1
            slows && haskey(law, :tangential) && (u[(1:3).!=d] *= Q(law.tangential))
        end
        return u ./ gamma(1, u)
    end
end

const LAWS = (
    flat = ((:capture, restitution(1 / 2; tangential = 3 / 4)), (sheath(-60), sheath(-40))),
    deep = ((:specular, :capture), (:capture, :specular), (:specular, :specular)),
    rapid = ((restitution(1 / 2), :specular), (:specular, restitution(3 / 4))),
)
const FIXED = [(i - 2j) / 16 for i = 0:4, j = 0:3]

@testset "Two steps in a flat box" begin
    options = (; wall_laws = LAWS.flat, births = BIRTHS, fixed_charge = FIXED)
    model = start(FLAT, crowd(Float64, 2); options...)
    @test maxwell_cfl(model) ≈ 1 / (3 / 2 * hypot(4 / 3, 1)) rtol = 2eps()
    r, d = check_step(model, bounce(LAWS.flat); births = BIRTHS[1:1])
    @test (d.issued, d.pending) == (1, 2)
    kinds = [(e.population, Int(e.id), e.kind) for e in r.events]
    stops = [(1, 1, :return), (1, 1, :capture), (1, 2, :capture), (1, 4, :return)]
    @test kinds == [(1, 11, :birth); stops; (2, 1, :capture); (2, 2, :capture)]
    r, d = check_step(model, bounce(LAWS.flat); births = BIRTHS[2:3])
    @test (d.issued, d.pending) == (3, 0)
end

@testset "Two steps in a deep box, $T" for T in (Float32, Float64)
    model = start(DEEP, crowd(T, 3); T, wall_laws = LAWS.deep)
    r, _ = check_step(model, bounce(LAWS.deep))
    # The last particle meets an edge, where only one wall keeps it.
    @test last(r.events).sides == [0, -1, 0]
    check_step(model, bounce(LAWS.deep))
end

@testset "Two steps near the speed of light" begin
    model = start(FLAT, rapid(); wall_laws = LAWS.rapid, relativistic = true)
    r, _ = check_step(model, bounce(LAWS.rapid; relativistic = true))
    @test last(r.events).sides == [-1, -1]
    check_step(model, bounce(LAWS.rapid; relativistic = true))
end

@testset "A grazing relativistic return cannot heat the particle" begin
    # With this tangential speed, partial or full normal damping crosses
    # a rounding boundary of the Float64 Lorentz factor.
    vn, vt = 0x1p-29, nextfloat(0.75, 10)
    rows = [((3vn / 16, 1.0), (-vn, vt, 0.0))]
    ps = particles(Float64, 2, rows; q = 0, weight = 1)
    births = (born(1, 11, -1, (0.0, 1.5), (0.25, 0.0, 0.0)),)
    function fresh(coefficient)
        wall_laws = ((restitution(coefficient), :specular), (:specular, :specular))
        return MaterialYeePIC(box(FLAT), ps; dt = DT, wall_laws, births, relativistic = true)
    end
    gamma(v) = inv(sqrt(big(1.0) - sum(abs2, BigFloat.(v))))
    for coefficient in (0.0, 0.5, 1.0)
        model = step!(fresh(coefficient))
        before = material_yee_diagnostics(model)
        after = material_yee_diagnostics(step!(model))
        event = only(after.events)
        @test event.incoming == (-vn, vt, 0)
        @test event.outgoing == (coefficient * vn, vt, 0)
        reference = gamma(event.incoming) - gamma(event.outgoing)
        @test (event.energy > 0) == (coefficient < 1)
        @test abs(BigFloat(event.energy) - reference) <= big(2.0)^-126
        @test event.energy == after.material[1][1].energy - before.material[1][1].energy
        @test event.energy == before.kinetic_energy - after.kinetic_energy
        @test iszero(after.work.particle_defect)
    end

    # An emission precedes the saved interval. Its debit changes as well
    # as the newest event, whose original energy even had the wrong sign.
    model = step!(step!(fresh(0.5)))
    for policy in (:pec_whitney_boris_contacts_v2, :pec_whitney_boris_contacts_v3)
        seed = H._my_payload(fresh(0.5))
        configuration = merge(seed.configuration, (; policy))
        opening, _ = H._my_advance(configuration, seed.frame, 1)
        frame, receipt = H._my_advance(configuration, opening, 1)
        @test only(receipt.events).energy < 0
        @test opening.totals[1][1].energy != model.receipt.opening.totals[1][1].energy
        old = merge(seed, (; configuration, frame, receipt))
        restored = H._my_restore!(fresh(0.5), old)
        @test saved_state(restored) == saved_state(model)
        bad = put(raise, :receipt, :events, 1, :energy)(old)
        message = "contacts, current, collisions or energy differ"
        check_rejected(() -> H._my_restore!(restored, bad), message, restored)
        # No event record remains for a loss that predates the saved call.
        next, later = H._my_advance(configuration, frame, 1)
        older = merge(old, (; frame = next, receipt = later))
        message = "passive walls cannot supply particle energy"
        check_rejected(() -> H._my_restore!(restored, older), message, restored)
    end
end

heat(temperature...) = (; law = :thermal, temperature)
const HOT = ((heat(1 / 4, 2, 1 / 2), :specular), (heat(2, 2, 1), :capture))
const EVEN = ((heat(1 / 4, 1 / 4, 1 / 4), :specular), (heat(1, 1, 1), :specular))
const DRAWING = ((false, crowd(Float64, 2), HOT), (true, rapid(), EVEN))
@testset "Two steps with walls that draw" for (relativistic, species, wall_laws) in DRAWING
    model = start(FLAT, species; wall_laws, wall_seed = 5, relativistic)
    _, d = check_step(model)
    # Both walls of the edge draw.
    @test last(d.events).sides == (-1, -1)
    @test all(>(0), last(d.events).outgoing[1:2])
    check_step(model)
end

"The largest distance between the values and a uniform distribution, in units of its scatter."
function misfit(values)
    x, n = sort(values), length(values)
    return maximum(k -> max(k / n - x[k], x[k] - (k - 1) / n), 1:n) * sqrt(n)
end

@testset "Walls draw from their distributions" begin
    # Particles without weight meet the lower wall of the second axis. A right distribution
    # exceeds the distance 2 with probability 7e-4.
    count, m = 1500, 2
    rows = fill(((3 / 2, 1 / 16), (0, -1, 1 / 4)), count)
    drops = particles(Float64, 2, rows; q = 0, m, weight = 0)
    function after(law; options...)
        wall_laws = ((:specular, :specular), (law, :specular))
        model = start(FLAT, [drops]; waves = 0, wall_laws, wall_seed = 3, options...)
        return [Float64.(e.outgoing) for e in material_yee_diagnostics(step!(model)).events]
    end
    found = after(heat(1 / 4, 2, 1 / 2))
    @test length(found) == count
    @test misfit([exp(-m * v[2]^2 / 2 / 2) for v in found]) < 2
    for (d, temperature) in ((1, 1 / 4), (3, 1 / 2))
        variance = temperature / m
        @test abs(sum(v -> v[d], found)) < 5sqrt(count * variance)
        @test sum(v -> v[d]^2, found) ≈ count * variance rtol = 5sqrt(2 / count)
    end

    found, c = after(heat(1, 1, 1); relativistic = true), 3 / 2
    warmth = 1 / (m * c^2)
    # The part of the momentum flux above the energy of a particle.
    function above(v)
        z = (1 / sqrt(1 - sum(abs2, v) / c^2) - 1) / warmth
        return exp(-z) * (1 + z + warmth / (1 + warmth) * z^2 / 2)
    end
    @test length(found) == count
    @test misfit(above.(found)) < 2
    @test misfit([v[2]^2 / sum(abs2, v) for v in found]) < 2
    @test misfit([mod2pi(atan(v[3], v[1])) / 2pi for v in found]) < 2
end

@testset "The first field has the least energy along each line" begin
    (; fields) = material_yee_snapshot(MaterialYeePIC(box(FLAT), crowd(Float64, 2); dt = DT))
    @test maximum(abs, sum(fields.E[1]; dims = 1)) < 4eps()
    @test maximum(abs, fields.E[1]) > 0.01
    @test all(iszero, (fields.E[2]..., fields.E[3]..., fields.B[1]..., fields.B[2]...))
end

const SCATTERING = (coulomb_log = 10.0, u_floor = 1e-3, seed = 3)

@testset "A terminal contact keeps its exact point through restart" begin
    # The fixed charge cancels the opening deposit exactly, so the first kick
    # leaves the given velocity alone. The tangential drift is 1/8 of an ulp.
    g = YeeGrid((4, 3), (2.0, 3.0))
    ps = particles(Float64, 2, [((1 / 8, 1), (-1, eps(), 0))]; q = 1)
    species = [ps, ParticleSet{2,Float64}(0; q = 0)]
    births = (born(2, 7, -1, (0.0, 1.0), (16.0, eps(), 0.0); population = 2),)
    fixed_charge = zeros(5, 4)
    fixed_charge[1:2, 2] .= (-3 / 8, -1 / 8)
    for (wall, collisions) in ((:specular, nothing), (:capture, SCATTERING))
        wall_laws = ((wall, :capture), (:specular, :specular))
        fresh() = MaterialYeePIC(g, species; dt = DT, fixed_charge, wall_laws, births, collisions)
        model = step!(fresh())
        event = only(material_yee_diagnostics(model).events)
        @test event.elapsed == Q(DT)
        @test event.point == (Q(0), Q(1) + Q(eps()) * Q(DT))
        snap = material_yee_snapshot(model)
        @test sum(snap.current[1]) == -1 // 16
        @test all(iszero, snap.current[2])
        if wall === :capture
            @test event.kind === :capture
            @test isempty(snap.species[1].id)
            @test snap.surface[1, 2] == 1 // 2
        else
            @test event.kind === :return
            @test map(only, snap.species[1].x) == (0.0, 1.0)
        end

        # A neutral birth reaches the opposite plate at the end of step two.
        model = step!(fresh(); substeps = 2)
        in_directory() do directory
            path, archive = joinpath.(directory, ("state", "archive"))
            save_checkpoint(path, model)
            saved = deserialize(path)
            events = saved.receipt.events
            kinds = [(e.step, e.kind) for e in events]
            @test kinds == [(1, event.kind), (2, :birth), (2, :capture)]
            @test last(events).point == (Q(2), event.point[2])
            for i in (1, 3)
                e = events[i]
                events[i] = merge(e, (; point = (e.point[1], Q(1))))
            end
            serialize(path, saved)
            bad = "contacts, current, collisions or energy differ"
            check_rejected(() -> load_checkpoint!(model, path), bad, model)

            # Older files stored exactly that rounded point. Both loaders
            # must validate the old record and recover the exact event.
            configuration = merge(saved.configuration, (; policy = :pec_whitney_boris_contacts_v2))
            old = merge(saved, (; configuration))
            serialize(path, old)
            save_run(archive, old, capture_metadata(; rng_seed = 1))
            a = load_checkpoint!(fresh(), path)
            b = load_archive!(fresh(), archive)
            @test allequal(saved_state, (a, b, model))
            foreach(step!, (a, b, model))
            @test allequal(saved_state, (a, b, model))
            events[3] = merge(events[3], (; point = (Q(2), Q(0))))
            serialize(path, old)
            check_rejected(() -> load_checkpoint!(model, path), bad, model)
        end
    end
end

@testset "Collisions act within cells" begin
    # The ring stays in the first cell.
    ring = [((1 / 8 + k / 32, 1 / 2), (cospi(k / 4) / 2, sinpi(k / 4) / 2, k / 10)) for k = 0:7]
    alone = ((2.5, 0.5), (1 / 2, 1 / 4, 0))
    species = particles(Float64, 2, [ring; alone]; q = 1)
    (free, _), (scattered, d) = map((nothing, SCATTERING)) do collisions
        model = step!(MaterialYeePIC(box(FLAT), species; dt = DT, collisions))
        only(material_yee_snapshot(model).species), material_yee_diagnostics(model)
    end
    @test free.x == scattered.x
    speed(ps, i) = [v[i] for v in ps.v]
    @test all(i -> speed(free, i) != speed(scattered, i), 1:8)
    @test speed(free, 9) == speed(scattered, 9)
    change(f) = (total(i -> f(Q.(speed(ps, i))), 1:9) for ps in (scattered, free))
    gained = [-(change(v -> v[c])...) / 2 for c = 1:3]
    energy = -(change(v -> sum(abs2, v))...) / 4
    @test collect(only(d.collisions).momentum) == gained
    @test only(d.collisions).energy == energy
    @test all(p -> abs(p) < 64eps(), [gained; energy])

    # The order of the particles makes no difference.
    turned = particles(Float64, 2, reverse([ring; alone]); q = 1)
    reverse!(turned.id)
    again = step!(MaterialYeePIC(box(FLAT), turned; dt = DT, collisions = SCATTERING))
    @test reverse.(only(material_yee_snapshot(again).species).v) == scattered.v

    # The other law turns the same particles by other angles.
    exact = map((:takizuka_abe, :exact_mean)) do angle_law
        collisions = (; SCATTERING..., angle_law)
        model = step!(MaterialYeePIC(box(FLAT), species; dt = DT, collisions))
        only(material_yee_snapshot(model).species)
    end
    @test exact[1].v == scattered.v
    @test all(i -> speed(exact[2], i) != speed(scattered, i), 1:8)
    @test speed(exact[2], 9) == speed(free, 9)
end

@testset "An empty stock grows independently and only collectors may retire IDs" begin
    g = box(FLAT)
    births = BIRTHS[1:1]
    empty = ParticleSet{2,Float64}(0; q = 0)
    fresh() = MaterialYeePIC(g, empty; dt = DT, births)
    model = step!(step!(fresh()))
    @test only(material_yee_snapshot(model).species).id == [11]
    in_directory() do directory
        raw = joinpath(directory, "stock")
        save_checkpoint(raw, fresh())
        saved = deserialize(raw)
        ps = only(saved.frame.species)
        ps.x = (ps.x[1], ps.x[1])
        serialize(raw, saved)
        check_rejected(() -> load_checkpoint!(model, raw), "must not alias", model)

        # Remove a neutral marker from both ends of the last step. Neither
        # the field, the charge nor the kinetic energy change can detect it.
        wall_laws = ((:capture, :capture), (:specular, :specular))
        limited = MaterialYeePIC(g, empty; dt = DT, births, wall_laws, max_contacts = 0)
        for current in (model, step!(step!(limited)))
            save_checkpoint(raw, current)
            saved = deserialize(raw)
            for frame in (saved.frame, saved.receipt.opening)
                frame.species[1] = deepcopy(empty)
            end
            serialize(raw, saved)
            check_rejected(() -> load_checkpoint!(current, raw), "lost a marker", current)
        end
        damaged = H._my_payload(limited)
        for path in ((:frame,), (:receipt, :opening))
            damaged = put(lower, path..., :totals, 1, 1, :momentum, 1)(damaged)
        end
        check_rejected(() -> H._my_restore!(limited, damaged), "without a normal contact", limited)
    end
    empty.x = (empty.x[1], empty.x[1])
    @test_throws "must not alias" fresh()
end

@testset "A checkpoint accounts for earlier surface transfers" begin
    # The first particle leaves at the upper x wall. The birth enters at
    # the lower one. Neither event belongs to the last saved interval.
    ps = particles(Float64, 2, [((3, 1.5), (1, 0, 0))]; q = 1)
    wall_laws = ((:specular, :capture), (:specular, :capture))
    model = MaterialYeePIC(box(FLAT), ps; dt = DT, wall_laws, births = BIRTHS[1:1])
    step!(step!(model))
    report = material_yee_diagnostics(model)
    @test isempty(report.events)
    @test map(face -> face.charge, report.material[1]) == (-1 // 4, 1 // 2)

    # Shift charge equally in the opening and closing frames. The total
    # and the change seen by replay are both unchanged.
    function nodes(state, i)
        for f in (state.frame, state.receipt.opening)
            f.surface[i, 2] += 1
            f.surface[i, 3] -= 1
        end
        return state
    end
    function faces(state, side, amount = 1)
        for path in ((:frame,), (:receipt, :opening))
            state = put(x -> x + amount, path..., :totals, 1, 2, :charge)(state)
            state = put(x -> x - amount, path..., :totals, 2, side, :charge)(state)
        end
        return state
    end
    # Move half the capture to a different collector without exceeding the
    # total retired charge. None of the deposit touches that collector.
    misplace(s, k) = faces(s, k, -1 // 4)
    excess = "collection exceeds the charge of retired markers"
    in_directory() do directory
        raw = joinpath(directory, "walls")
        for (change, index, message) in (
            (nodes, 1, "collected charge outside the collectors"),
            (nodes, 5, excess),
            (faces, 1, "collection on a returning face"),
            (faces, 2, excess),
            (misplace, 2, "collector charge differs from its nodal support"),
        )
            save_checkpoint(raw, model)
            serialize(raw, change(deserialize(raw), index))
            check_rejected(() -> load_checkpoint!(model, raw), message, model)
        end
    end

    # At a corner the positive capture splits in two. The negative one
    # hits only the x wall. Their nodal deposits cancel completely.
    ions = particles(Float64, 2, [((3, 3), (1, 1, 0))]; q = 1)
    electrons = particles(Float64, 2, [((3, 3), (1, 0, 0))]; q = -1)
    tied = MaterialYeePIC(box(FLAT), [ions, electrons]; dt = DT, wall_laws)
    step!(step!(tied))
    @test all(iszero, material_yee_snapshot(tied).surface)
    @test map(pair -> pair[2].charge, material_yee_diagnostics(tied).material) == (-1 // 4, 1 // 4)
    @test H._my_restore!(tied, H._my_payload(tied)) === tied
end

@testset "Earlier specular returns exchange normal momentum but no heat" begin
    ps = particles(Float64, 2, [((0, 1), (-1 / 2, 0, 0))]; q = 0)
    births = (born(1, 11, -1, (0.0, 1.5), (0.25, 0.0, 0.0)),)
    for relativistic in (false, true)
        model = MaterialYeePIC(box(FLAT), ps; dt = DT, births, relativistic)
        step!(step!(model))
        saved = H._my_payload(model)
        @test saved.frame.totals[1][1].energy < 0
        @test H._my_restore!(model, saved) === model
        for (change, field, message) in (
            (raise, (:energy,), "energy differs from elastic returns"),
            (-, (:momentum, 1), "normal wall impulse points inward"),
        )
            damaged = saved
            for path in ((:frame,), (:receipt, :opening))
                damaged = put(change, path..., :totals, 1, 1, field...)(damaged)
            end
            check_rejected(() -> H._my_restore!(model, damaged), message, model)
        end
    end
end

@testset "Exact records stay short" begin
    # Many particles cross a grid plane, reach a wall inside of the step, or both. The divisors of
    # their times differ and have about 50 bits each.
    rows = [((1 / 16, 15 / 16), (-1.2abs(cos(k)), 1.2sin(k), 0.3)) for k = 1:200]
    wall_laws = ((:capture, :specular), (:specular, :specular))
    species = particles(Float64, 2, rows; q = -1 / 256)
    model = MaterialYeePIC(box(FLAT), species; dt = DT, c = 3 / 2, wall_laws, relativistic = true)
    (; events, material) = material_yee_diagnostics(step!(model))
    @test length(events) > 100
    (; surface, current) = material_yee_snapshot(model)
    bits(x) = ndigits(denominator(x); base = 2)
    # A term of the current is a charge of 53 bits times two places of 128 bits.
    @test maximum(bits, surface) < 600
    @test maximum(a -> maximum(bits, a), current) < 600
    @test bits(material[1][1].energy) < 600
end

"A model with births, random walls and, unless they are `nothing`, collisions."
function busy(; collisions = SCATTERING, options...)
    walls = (; wall_laws = HOT, wall_seed = 5)
    return start(FLAT, crowd(Float64, 2); walls..., births = BIRTHS, collisions, options...)
end

@testset "Grouped steps equal single ones" begin
    single, grouped, events = busy(), busy(), []
    for _ = 1:4
        append!(events, material_yee_diagnostics(step!(single)).events)
    end
    step!(grouped; substeps = 4)
    keep(st) = Base.structdiff(material_yee_snapshot(st), (; current = 0))
    @test isempty(differences(contents(keep(single)), contents(keep(grouped))))
    a, b = material_yee_diagnostics(single), material_yee_diagnostics(grouped)
    @test isequal(b.events, events)
    @test isequal(a.material, b.material)
end

@testset "A run continues from a file" begin
    advance!(model) = step!(model; substeps = 2)
    check_restart(busy, advance!)
    frame(change, place...) = put(change, :frame, place...)
    function edit(change!)
        return frame(:species, 1) do ps
            ps = deepcopy(ps)
            change!(ps)
            ps
        end
    end
    inside(surface) = (surface = copy(surface); surface[2, 2] = 1; surface)
    incomplete(s) = Base.structdiff(s, (; configuration = nothing))
    refused = Pair[
        "missing required fields: configuration"=>incomplete,
        "phase or configuration differs"=>put(nothing, :configuration),
        "phase or configuration differs"=>put(:other, :phase),
        "clock differs"=>frame(raise, :time),
        "deposited nodal charge differs"=>frame(charge -> charge .+ 1, :charge),
        "supported on PEC nodes"=>frame(inside, :surface),
        "wall and surface charge differ"=>frame(raise, :totals, 1, 1, :charge),
        "schedule cursor"=>frame(raise, :issued),
        "species factors differ"=>edit(ps -> ps.m += 1),
        "tag or weight differs"=>edit(ps -> ps.tag[1] += 1),
        "unissued or reordered marker"=>edit(ps -> ps.id[1] = 77),
        "marker motion or inventory differs"=>edit(ps -> ps.v[1][1] += 1),
        "field or surface state differs"=>frame(B -> 2B, :fields, :B, 3),
        "opening interval differs"=>put(raise, :receipt, :steps),
        "energy differ from replay"=>put(raise, :receipt, :work, :current_work),
    ]
    check_restart(() -> busy(; collisions = nothing), advance!; refused)

    # Files without a step and after a single one.
    for saved in (busy(), step!(busy()))
        model = step!(busy(); substeps = 2)
        in_directory() do directory
            path = joinpath(directory, "state")
            save_checkpoint(path, saved)
            load_checkpoint!(model, path)
        end
        @test isempty(differences(saved_state(model), saved_state(saved)))
    end
end

@testset "Invalid models" begin
    species() = crowd(Float64, 2)
    build(; options...) = () -> MaterialYeePIC(box(FLAT), species(); dt = DT, options...)
    function edited(change!)
        changed = species()
        change!(changed[1])
        return () -> MaterialYeePIC(box(FLAT), changed; dt = DT)
    end
    birth(; changes...) = build(; births = ((; BIRTHS[1]..., changes...),))
    mirrors = (:specular, :specular)
    fast(law) = build(;
        wall_laws = ((law, :specular), mirrors),
        relativistic = true,
        c = 20,
        dt = 1 / 64,
        wall_seed = 1,
    )
    colliding(; changes...) = build(; collisions = (; SCATTERING..., changes...))
    periodic = grid(Float64, (4, 3), (3 / 4, 1), (:periodic, :pec))
    neutral = particles(Float64, 2, [((1, 1), (0, 0, 0))]; q = 0)
    swirl, broken = YeeFields(box(FLAT)), YeeFields(box(FLAT))
    swirl.B[1][2, 1] = 1
    broken.E[3][2, 2] = NaN
    check_inputs(
        "exactly tiled" => () -> MaterialYeePIC(periodic, species(); dt = DT),
        "path or contact budget" => build(max_segments = 0),
        "light speed must be finite and positive" => build(c = 0),
        "interval must be finite and positive" => build(dt = 0),
        "strictly sub-CFL" => build(dt = 1),
        "ordered host populations" => () -> MaterialYeePIC(box(FLAT), crowd(Float32, 2); dt = DT),
        "layout, factors, weight or IDs" => edited(ps -> ps.id[2] = 1),
        "position outside the box" => edited(ps -> ps.x[1][1] = 4),
        "outside the kinematic domain" => edited(ps -> ps.v[1][1] = Inf),
        "outside the kinematic domain" => build(relativistic = true),
        "births must be an ordered collection" => build(births = 1),
        "invalid material Yee birth row" => birth(weight = 0.0),
        "invalid material Yee birth row" => build(births = BIRTHS[[2, 1]]),
        "point inward on a single face" => birth(side = 1),
        "point inward on a single face" => birth(position = (0.0, 0.0)),
        "point inward on a single face" => birth(axis = 2, position = (0.0, 0.0)),
        "birth ID already issued" => birth(id = UInt64(1)),
        "birth ID already issued" => build(births = BIRTHS[[1, 1]]),
        "one lower/upper material pair" => build(wall_laws = (:specular, :specular)),
        "sheath collection needs" => fast(sheath(1)),
        "relativistic material walls require" => fast(HOT[1][1]),
        "fixed charge must be a finite" => build(fixed_charge = zeros(2, 2)),
        "fields differ from the grid type" => build(fields = 1),
        "bulk Gauss law differs" => build(fields = YeeFields(box(FLAT))),
        "magnetic divergence exceeds" =>
            () -> MaterialYeePIC(box(FLAT), neutral; dt = DT, fields = swirl),
        "Yee fields must be finite" => build(fields = broken),
        "requires nonrelativistic velocities" =>
            build(; relativistic = true, c = 20, dt = 1 / 64, collisions = SCATTERING),
        "collisions require coulomb_log" => build(collisions = (; seed = 1)),
        "velocity floor must be finite and positive" => colliding(u_floor = 0),
        "coulomb_log" => colliding(coulomb_log = -1),
        "angle_law must be" => colliding(angle_law = :nanbu),
        "collisions require coulomb_log" => colliding(law = 1),
    )
end

@testset "Steps that fail change nothing" begin
    model = busy()
    for (message, call) in (
        "positive number of representable steps" => () -> step!(model; substeps = 0),
        "configured fine interval" => () -> step!(model, DT / 2),
    )
        check_rejected(call, message, model)
    end
    single(x, v; options...) =
        start(FLAT, [particles(Float64, 2, [(x, v)]; q = 0)]; waves = 0, options...)
    # The first step has no contact, and the second has two.
    bounces(max_contacts) = single((1, 1), (10, 9, 0); max_contacts)
    # Each step crosses one plane.
    crosses(max_segments) = single((1, 1), (8, 0, 0); max_segments)
    for (message, box) in (
        "contact budget exhausted" => bounces(1),
        "crossing budget exhausted" => crosses(1),
        "rounds onto a plate" => single((1, prevfloat(3.0)), (0, 6 * 2.0^-51, 0)),
    )
        check_rejected(() -> step!(box; substeps = 2), message, box)
    end
    @testset for box in (bounces(2), crosses(2))
        @test material_yee_snapshot(step!(box; substeps = 2)).step == 2
    end

    model.busy[] = true
    @test_throws "already in progress" step!(model)
    @test model.busy[]
end
