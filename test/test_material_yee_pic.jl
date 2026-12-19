module TestMaterialYeePIC
using HybridPlasmaPIC, Test
include("adaptive_yee_oracle.jl")
using .AdaptiveYeeOracle: Q, near, same

# Unit cells make charge, flux and volume factors equal to one.
const DT = 1 / 2
const SPECULAR = (:specular, :specular)
box(D) = YeeGrid(ntuple(_ -> 4, D), ntuple(_ -> 4.0, D))

function particles(q, m, rows; weight = 1 / 2)
    D = length(rows[1][1])
    ps = ParticleSet{D,Float64}(length(rows); q, m)
    foreach(d -> copyto!(ps.x[d], [x[d] for (x, _) in rows]), 1:D)
    foreach(c -> copyto!(ps.v[c], [v[c] for (_, v) in rows]), 1:3)
    fill!(ps.weight, weight)
    ps.id .= eachindex(rows)
    return ps
end

state(model) = (material_yee_snapshot(model), material_yee_diagnostics(model))
total_charge(s) = sum(s.charge) + sum(s.surface)
# Sum of q*w*x[d]. Every population here has at most one marker.
dipole(species, d) =
    sum(ps -> isempty(ps.id) ? zero(Q) : Q(ps.q) * Q(ps.weight[1]) * Q(ps.x[d][1]), species)

@testset "An empty cavity follows the discrete dispersion relation" begin
    # With B = 0 at the start, leapfrog gives E(k) = cos(k*theta)*E(0), where
    # sin(theta/2)^2 = (c*dt)^2 * sum(sin(pi/2n)^2). A port of the kernel has an
    # error of 50 eps after 64 steps. The bound allows 4 eps per step.
    c, dt, steps = 2.0, 1 / 4, 64
    g = YeeGrid((4, 3), (4.0, 3.0))
    mode = [sinpi((i - 1) / 4) * sinpi((j - 1) / 3) for i = 1:5, j = 1:4]
    fields = YeeFields(g)
    fields.E[3] .= mode
    empty = ParticleSet{2,Float64}(0; q = -1.0, m = 1.0)
    model = MaterialYeePIC(g, empty; dt, c, fields)
    theta = 2 * asin(c * dt * hypot(sinpi(1 / 8), sinpi(1 / 6)))
    defect(k) = material_yee_snapshot(step!(model)).fields.E[3] - cos(k * theta) * mode
    @test maximum([maximum(abs, defect(k)) for k = 1:steps]) <= 4 * steps * eps()
end

@testset "Charged steps close charge, current and Gauss's law in $(D)D" for D in (2, 3)
    negative = particles(-1.0, 2.0, [((0.75, 1.5, 1.25)[1:D], (-1.5, 0.75, 0.5))])
    positive = particles(1.0, 4.0, [((3.25, 2.5, 2.75)[1:D], (1.0, 0.25, -0.5))]; weight = 3 / 4)
    for law in (:specular, :capture)
        wall_laws = ntuple(_ -> (law, law), D)
        model = MaterialYeePIC(box(D), [negative, positive]; dt = DT, wall_laws)
        for step = 1:4
            before = material_yee_snapshot(model)
            after, result = state(step!(model))
            E, nodes = after.fields.E, CartesianIndices(after.charge)
            @test total_charge(after) == 1 // 4
            for d = 1:D
                @test sum(I -> after.charge[I] * (I[d] - 1), nodes) == dipole(after.species, d)
                law === :capture && continue
                travel = dipole(after.species, d) - dipole(before.species, d)
                @test sum(after.current[d]) == travel
            end
            # The 2D opening field has no z force, so v_z is still +-1/2.
            if D == 2 && step == 1 && law === :specular
                @test sum(after.current[3]) == -5 // 16
            end
            # Each edge takes three roundings per step. The port stays below 2 eps.
            bound = 32 * eps() * max(1, maximum(a -> maximum(abs, a), E))
            for I in CartesianIndices(ntuple(_ -> 2:4, D))
                back(d) = CartesianIndex(ntuple(k -> I[k] - (k == d), D))
                flux = sum(d -> Q(E[d][I]) - Q(E[d][back(d)]), 1:D)
                @test abs(flux - after.charge[I]) <= bound
            end
            @test result.magnetic_error <= bound
            collected = sum(pair -> pair[1].charge + pair[2].charge, result.material)
            @test collected == sum(after.surface)
        end
        remaining = sum(ps -> length(ps.id), material_yee_snapshot(model).species)
        @test law === :specular ? remaining == 2 : remaining < 2
    end
end

@testset "Field and particle energy agree to second order" begin
    g, marker = box(2), particles(1.0, 1.0, [((1.375, 1.5), (0.25, 0.125, 0.5))])
    fields = material_yee_snapshot(MaterialYeePIC(g, marker; dt = DT)).fields
    fields.E[3] .= [sinpi((i - 1) / 4) * sinpi((j - 1) / 4) for i = 1:5, j = 1:5]
    drift = map((1, 2)) do substeps
        model = MaterialYeePIC(g, marker; dt = 1 / 4 / substeps, fields)
        energy() = (d = material_yee_diagnostics(model); d.field_energy + d.kinetic_energy)
        initial = energy()
        step!(model; substeps)
        Float64(energy() - initial)
    end
    # The marker stays in one cell. The port gives a ratio of 4.020.
    @test 3.9 < drift[1] / drift[2] < 4.1
end

@testset "Neutral contacts have closed-form transfers" begin
    # Contact at t = 1/8 and y = 9/8. Mass times weight is one.
    neutral = particles(0.0, 2.0, [((0.25, 1.0), (-2.0, 1.0, 0.5))])
    lossy = (law = :restitution, coefficient = 1 // 2)
    model = MaterialYeePIC(box(2), neutral; dt = DT, wall_laws = ((lossy, :specular), SPECULAR))
    snapshot, result = state(step!(model))
    ps, event = only(snapshot.species), only(result.events)
    @test only.(ps.x) == (0.375, 1.5) && only.(ps.v) == (1, 1, 0.5)
    @test event.kind === :return && event.point == (0, 9 // 8) && event.elapsed == 1 // 8
    @test result.material[1][1] == (charge = 0, momentum = (-3, 0, 0), energy = 3 // 2)

    # A corner hit is collected once and shared by the collecting faces.
    corner = particles(0.0, 2.0, [((0.25, 0.25), (-1.0, -1.0, 0.5))])
    for (law, sides, shares) in
        ((:capture, (-1, -1), (9 // 16, 9 // 16)), (:specular, (-1, 0), (9 // 8, 0)))
        wall_laws = ((:capture, :specular), (law, :specular))
        model = MaterialYeePIC(box(2), corner; dt = DT, wall_laws)
        snapshot, result = state(step!(model))
        event = only(result.events)
        @test isempty(only(snapshot.species).id) && event.kind === :capture && event.sides == sides
        @test map(pair -> pair[1].energy, result.material) == shares
    end

    # m*v^2/2 is 25/32 and 9/32 against a barrier q*V = 1/2. The weight keeps
    # the markers' own field near 2^-20, far below the gap in speed.
    rows = [((0.25, 1.5), (-1.25, 0.0, 0.0)), ((0.25, 2.5), (-0.75, 0.0, 0.0))]
    wall_laws = (((law = :sheath_capture, wall_potential = 1 / 2), :specular), SPECULAR)
    model = MaterialYeePIC(box(2), particles(1.0, 1.0, rows; weight = 2.0^-20); dt = DT, wall_laws)
    snapshot, result = state(step!(model))
    fast, slow = result.events
    @test (fast.id, fast.kind, slow.id, slow.kind) == (1, :capture, 2, :return)
    @test slow.outgoing[1] == -slow.incoming[1] && sum(snapshot.surface) == 2.0^-20
end

@testset "Relativistic walls use proper momentum" begin
    # Half of gamma*v = 3/4 is 3/8, so the return speed is 3/sqrt(73).
    marker = particles(0.0, 2.0, [((0.25, 2.0), (-0.6, 0.0, 0.0))])
    wall_laws = (((law = :restitution, coefficient = 1 // 2), :specular), SPECULAR)
    model = MaterialYeePIC(box(2), marker; dt = 5 / 8, wall_laws, relativistic = true)
    event = only(material_yee_diagnostics(step!(model)).events)
    @test event.outgoing[1] ≈ 3 / sqrt(73) rtol = 4 * eps()
    @test event.energy ≈ 5 / 4 - sqrt(73) / 8 rtol = 32 * eps()

    # The normal flux of a Maxwell-Juttner gas has density (g^2-1)*exp(-g/s)
    # in g = gamma, with s = T/(m*c^2). Moments of u = g-1 follow by parts,
    # and the squared normal direction cosine is uniform.
    n, s = 400, 1 / 4
    markers = particles(0.0, 1.0, fill(((2.0, 0.125), (0.0, -0.5, 0.0)), n))
    wall_laws = (SPECULAR, ((law = :thermal, temperature = (s, s, s)), :specular))
    options = (; dt = DT, wall_laws, wall_seed = 11, relativistic = true)
    events = material_yee_diagnostics(step!(MaterialYeePIC(box(2), markers; options...))).events
    out = [Float64.(e.outgoing) for e in events]
    @test length(out) == n && all(v -> v[2] > 0, out)
    mean, square = s * (3s + 2) / (s + 1), s^2 * (12s + 6) / (s + 1)
    @test near([1 / sqrt(1 - sum(abs2, v)) - 1 for v in out], mean, sqrt(square - mean^2))
    @test near([v[2]^2 / sum(abs2, v) for v in out], 1 / 2, 1 / sqrt(12))
end

# Four steps contain births, captures, random returns and collisions.
const SCATTERING = (coulomb_log = 10.0, u_floor = 1e-3, seed = 3)
function full_model(; dt = DT)
    electrons = [
        ((0.125, 1.5), (-1.0, 0.25, 0.0)),
        ((1.5, 0.125), (0.25, -1.0, 0.125)),
        ((1.75, 0.25), (0.25, 0.5, 0.125)),
    ]
    ions = [((3.875, 2.5), (1.0, 0.0, 0.0)), ((2.5, 2.5), (0.0, 0.25, 0.0))]
    thermal = (law = :thermal, temperature = (1 / 4, 1 / 4, 1 / 2))
    rough = (law = :restitution, coefficient = 1 / 2, tangential = 3 / 4)
    births = map(((2, -1, 0.0), (3, 1, 4.0))) do (step, side, x)
        position, velocity = (x, 1.5), (-side * 0.5, 0.25, 0.0)
        id, tag = UInt64(10 + step), UInt32(7)
        (; step, population = 1, axis = 1, side, position, velocity, weight = 0.5, id, tag)
    end
    species = [particles(-1.0, 1.0, electrons), particles(1.0, 4.0, ions)]
    wall_laws = ((thermal, :capture), (rough, :specular))
    options = (; wall_laws, wall_seed = 5, births, collisions = SCATTERING)
    return MaterialYeePIC(box(2), species; dt, options...)
end

@testset "Births, grouped steps and restart keep one history" begin
    single, grouped, kinds = full_model(), full_model(), Symbol[]
    for step = 1:4
        snapshot, result = state(step!(single))
        append!(kinds, (e.kind for e in result.events))
        @test total_charge(snapshot) == -1 // 2
        @test result.issued == clamp(step - 1, 0, 2) && result.pending == 2 - result.issued
        # The wall loses the new marker's charge and kinetic energy.
        births = [(e.charge, e.energy) for e in result.events if e.kind === :birth]
        @test births == fill((1 // 2, -5 // 64), Int(step in (2, 3)))
    end
    @test issubset((:birth, :capture, :return), kinds)
    step!(grouped; substeps = 4)
    physical((s, r)) = (s.time, s.step, s.fields, s.species, s.charge, s.surface, r.material)
    @test same(physical(state(grouped)), physical(state(single)))
    @test [e.kind for e in material_yee_diagnostics(grouped).events] == kinds
    mktempdir() do dir
        path, restarted = joinpath(dir, "material.chk"), full_model()
        save_checkpoint(path, grouped)
        @test_throws ArgumentError load_checkpoint!(full_model(; dt = DT / 2), path)
        load_checkpoint!(restarted, path)
        @test same(state(restarted), state(grouped))
        @test same(state(step!(restarted)), state(step!(grouped)))
    end
end

@testset "Collisions conserve momentum and energy" begin
    rows = [((1.25 + k / 16, 1.5), (0.5 * cospi(k / 4), 0.5 * sinpi(k / 4), 0.1k)) for k = 0:7]
    free, scattered = map((nothing, SCATTERING)) do collisions
        model = MaterialYeePIC(box(2), particles(1.0, 1.0, rows); dt = DT, collisions)
        only(material_yee_snapshot(step!(model)).species)
    end
    @test free.x == scattered.x && free.v != scattered.v
    # Eight markers of order-one speed take a few roundings per pair.
    @test all(c -> abs(sum(free.v[c]) - sum(scattered.v[c])) <= 64 * eps(), 1:3)
    @test sum(v -> sum(abs2, v), free.v) ≈ sum(v -> sum(abs2, v), scattered.v) rtol = 64 * eps()
end

@testset "A late contact failure rolls back the whole group" begin
    # The first step has no contact. The second meets the top and right walls.
    marker = particles(0.0, 1.0, [((1.0, 0.5), (4.0, 6.0, 0.0))])
    model = MaterialYeePIC(box(2), marker; dt = DT, max_contacts = 1)
    initial = state(model)
    @test_throws ArgumentError step!(model; substeps = 2)
    @test same(state(model), initial)
    @test material_yee_snapshot(step!(model)).step == 1
end
end
