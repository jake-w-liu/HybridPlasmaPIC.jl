module ToroidalAnnulusWallTests
using Test
using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

const ROUND = (;)
const SHIFTED = (elongation = 3 / 2, Z0 = 1 / 8, vertical_shift = 1 / 8, radial_shift = -1 / 16)
const TRIANGULAR = merge(SHIFTED, (; triangularity = 1 / 8))

annulus(::Type{T}, shape = ROUND) where {T} =
    ToroidalAnnulusGrid((3, 3, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, shape..., T)

# The wall r = const of the map R = C(r) + r cos(θ) + δ r sin(θ)^2,
# Z = Zc(r) + κ r sin(θ), with θ eliminated. It is negative inside the curve.
function level(mesh, point, face)
    x, y, z = BigFloat.(point)
    r = BigFloat(face == 1 ? mesh.r_inner : mesh.r_outer)
    lateral = (z - mesh.Z0 - mesh.vertical_shift * r) / mesh.elongation
    center = mesh.R0 + mesh.radial_shift * r + mesh.triangularity * lateral^2 / r
    return (sqrt(x^2 + y^2) - center)^2 + lateral^2 - r^2
end

# Unit normal that leaves the plasma, from central differences of the level.
function exit_normal(mesh, point, face)
    h = big"1e-30"
    p = BigFloat.(point)
    gradient = ntuple(3) do d
        step = ntuple(i -> i == d ? h : zero(h), 3)
        (level(mesh, p .+ step, face) - level(mesh, p .- step, face)) / (2 * h)
    end
    return (face == 1 ? -1 : 1) .* gradient ./ sqrt(sum(abs2, gradient))
end

exit_side(face) = face == 1 ? -1 : 1
along(p, v, t) = BigFloat.(p) .+ t .* BigFloat.(v)
dot3(a, b) = sum(a .* b)

function crossing(mesh, p, v, face, bracket)
    lo, hi = BigFloat.(bracket)
    while hi - lo > big"1e-60"
        mid = (lo + hi) / 2
        exit_side(face) * level(mesh, along(p, v, mid), face) < 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# Aim from the middle of the annulus at a point of each wall.
function aimed_flight(mesh::ToroidalAnnulusGrid{T}, face) where {T}
    start = to_cartesian(mesh, (mesh.L[1] / 2, T(1 / 8), T(1 / 5)))
    target = to_cartesian(mesh, (face == 1 ? zero(T) : mesh.L[1], T(1 / 6), T(9 / 40)))
    return start, 2 .* (target .- start)
end

# Nearest rounding of a reference with about 1e-45 of difference noise.
nearest(got, want) = all(abs.(BigFloat.(got) .- want) .<= big.(eps.(got)) ./ 2 .+ big"1e-40")

@testset "Annulus contact on closed-form flights $T" for T in (Float32, Float64)
    mesh = annulus(T)
    point = (19 / 8, 0, 0)
    for (velocity, wall, face) in (((1, 0, 0), :outer, 2), ((-1, 0, 0), :inner, 1))
        hit = toroidal_annulus_contact(mesh, point, velocity, 1)
        @test (hit.wall, hit.face, hit.outward_sign) == (wall, face, exit_side(face))
        @test hit.exact_time == (1 // 8, 1 // 8) && hit.time == (1 / 8, 1 / 8)
        @test toroidal_annulus_contact(mesh, point, velocity, 1 / 8).wall === wall
        @test toroidal_annulus_contact(mesh, point, velocity, 1 / 16) === nothing
    end
    @test toroidal_annulus_contact(mesh, point, (1, 0, 0), 0) === nothing
    # A toroidal flight leaves where R^2 = (19/8)^2 + t^2 = (5/2)^2. A vertical
    # one touches the inner circle first, which is not a crossing.
    for (start, velocity, offset, square) in
        ((point, (0, 1, 0), 0 // 1, 39 // 64), ((9 / 4, 0, -1 / 8), (0, 0, 1), 1 // 8, 3 // 16))
        hit = toroidal_annulus_contact(mesh, start, velocity, 2)
        lo, hi = hit.exact_time
        @test hit.wall === :outer
        @test (lo - offset)^2 < square < (hi - offset)^2
        @test Q(hit.time[1]) <= lo <= hi <= Q(hit.time[2]) == Q(nextfloat(hit.time[1]))
    end
    @test_throws ArgumentError toroidal_annulus_contact(mesh, (21 / 8, 0, 0), (1, 0, 0), 1)
    @test_throws ArgumentError toroidal_annulus_contact(mesh, point, (1, 0, 0), -1)
end

@testset "Shaped wall contact and reflection $T" for T in (Float32, Float64),
    shape in (ROUND, SHIFTED, TRIANGULAR),
    face in (1, 2)

    mesh = annulus(T, shape)
    p, v = aimed_flight(mesh, face)
    hit = toroidal_annulus_contact(mesh, p, v, 2)
    @test hit.face == face
    lo, hi = hit.exact_time
    side = exit_side(face)
    @test side * level(mesh, along(p, v, BigFloat(lo)), face) <= big"1e-60"
    @test side * level(mesh, along(p, v, BigFloat(hi)), face) >= -big"1e-60"
    # No earlier sample of the flight is outside either wall.
    inside(t) = all(f -> exit_side(f) * level(mesh, along(p, v, t), f) <= big"1e-60", 1:2)
    @test all(inside, range(big"0.0", BigFloat(lo); length = 200))

    at = along(p, v, crossing(mesh, p, v, face, hit.exact_time))
    n = exit_normal(mesh, at, face)
    u = BigFloat.(v)
    reflected = toroidal_annulus_specular_contact(mesh, p, v, 2)
    @test nearest(reflected.outgoing_velocity, u .- 2 * dot3(u, n) .* n)
    @test reflected.specific_wall_impulse == Q.(v) .- Q.(reflected.outgoing_velocity)

    e = (3 / 4, 1 / 2)
    law = H._tah_restitution_wall(T, e)
    drift = H._tah_run_wall_drift(mesh, Q.(p), Q.(v), Q(2), 64, law)
    event = first(drift.events)
    contact = event.contact
    @test contact.face == face
    @test abs(level(mesh, contact.position, face)) <= big"1e-60"
    n = exit_normal(mesh, contact.position, face)
    @test nearest(contact.outgoing_velocity, u .- (1 + e[face]) * dot3(u, n) .* n)
    @test event.specific_ion_heat ≈ -(1 - big(e[face])^2) * dot3(u, n)^2 / 2 rtol = 1e-40
end

@testset "Complete annulus drifts between both walls $T" for T in (Float32, Float64)
    mesh = annulus(T)
    point, velocity = (19 / 8, 0, 0), (1, 0, 0)
    elastic = toroidal_annulus_specular_drift(mesh, point, velocity, 1)
    @test [e.wall for e in elastic.events] == [:outer, :inner, :outer, :inner]
    @test [e.time for e in elastic.events] == [1 // 8, 3 // 8, 5 // 8, 7 // 8]
    @test elastic.position == (19 // 8, 0, 0) && elastic.velocity == (1, 0, 0)
    @test all(iszero, elastic.anchor_displacement) && iszero(elastic.specific_wall_heat)
    @test_throws ArgumentError toroidal_annulus_specular_drift(
        mesh,
        point,
        velocity,
        1;
        max_wall_contacts = 3,
    )
    # Speeds 1, 1/2 and 1/4: contacts at 1/8 and 5/8, then 3/8 at speed 1/4.
    law = H._tah_restitution_wall(T, (1 / 2, 1 / 2))
    passive = H._tah_run_wall_drift(mesh, Q.(point), Q.(velocity), Q(1), 8, law)
    @test [e.contact.time for e in passive.events] == [1 // 8, 5 // 8]
    @test passive.position == (75 // 32, 0, 0) && passive.velocity == (1 / 4, 0, 0)
    @test passive.specific_wall_heat == 15 // 32
    @test iszero(passive.specific_velocity_rounding_work)

    # An exact endpoint continues the same drift. The phase form agrees with it.
    shaped = annulus(T, TRIANGULAR)
    p, v = aimed_flight(shaped, 1)
    phase = toroidal_annulus_material_phase(shaped, p)
    whole = toroidal_annulus_specular_drift(shaped, phase, v, 4)
    @test length(whole.events) >= 2
    @test whole.position == toroidal_annulus_specular_drift(shaped, p, v, 4).position
    @test whole.phase.position == whole.position
    for event in whole.events
        @test abs(level(shaped, event.position, event.face)) <= big"1e-60"
        @test maximum(abs, event.anchor_displacement) <= 3 * Q(eps(T)) / 2
    end
end

@testset "Diffuse annulus walls sample a flux Maxwellian" begin
    T = Float64
    temperature, mass, omega = (1 / 16, 1 / 32), 2, (1 / 4, -1 / 8)
    wall = H._tah_thermal_wall(T, temperature, 11, omega)
    flight(step, marker) = H._TAHThermalFlight(wall, Q(mass), step, 1, marker, UInt64(marker))
    contact(mesh, p, v, h, step, marker) =
        first(H._tah_run_wall_drift(mesh, Q.(p), Q.(v), Q(h), 4096, flight(step, marker)).events)
    # Kinetic change splits into heat, rotation work and rounding.
    function ledger(mesh, v, event)
        c = event.contact
        n = exit_normal(mesh, c.position, c.face)
        x, y, _ = c.position
        u = (-Q(omega[c.face]) * y, Q(omega[c.face]) * x, zero(Q))
        out = Q.(c.outgoing_velocity)
        work = sum(u .* (out .- Q.(v)))
        rounding = c.specific_velocity_rounding_work
        @test (sum(abs2, out) - sum(abs2, Q.(v))) / 2 == event.specific_ion_heat + work + rounding
        relative = BigFloat.(out .- u)
        @test dot3(relative, n) < 0
        speed = sqrt(sum(abs2, relative))
        @test abs(rounding) <= eps(T) * speed * (speed + sqrt(BigFloat(sum(abs2, u))))
        return relative
    end
    for shape in (SHIFTED, TRIANGULAR), face = 1:2
        mesh = annulus(T, shape)
        p, v = aimed_flight(mesh, face)
        for marker = 1:32
            ledger(mesh, v, contact(mesh, p, v, 33 // 64, 1, marker))
        end
        # The step and marker key each draw.
        draw(step) = contact(mesh, p, v, 33 // 64, step, 1).contact
        @test isequal(draw(1), draw(1)) && !isequal(draw(1), draw(2))
    end

    # At (5/2, 0, 0) the outer normal is x, and y and z are tangential.
    count = 2000
    mesh, variance = annulus(T), temperature[2] / mass
    samples = map(1:count) do marker
        event = contact(mesh, (19 / 8, 0, 0), (1, 0, 0), 9 // 64, 1, marker)
        Float64.(ledger(mesh, (1, 0, 0), event))
    end
    # The normal energy over temperature is a unit exponential. Compare the
    # whole distribution, then the tangential Gaussian moments.
    energy = [s[1]^2 / (2 * variance) for s in samples]
    cumulative = -expm1.(-sort(energy))
    gap = maximum(i -> max(i / count - cumulative[i], cumulative[i] - (i - 1) / count), 1:count)
    @test gap < 2.5 / sqrt(count)
    for d = 2:3
        scaled = [s[d] / sqrt(variance) for s in samples]
        @test abs(sum(scaled) / count) < 5 / sqrt(count)
        @test abs(sum(abs2, scaled) / count - 1) < 5 * sqrt(2 / count)
        @test abs(sum(abs2.(scaled) .* (energy .- 1)) / count) < 5 * sqrt(3 / count)
    end
    @test abs(sum(s -> s[2] * s[3], samples) / (count * variance)) < 5 / sqrt(count)
end

@testset "Annulus material phases and stencils $T" for T in (Float32, Float64)
    mesh = annulus(T, TRIANGULAR)
    logical = (mesh.L[1] / 3, T(1 / 7), T(8 / 9))
    phase = toroidal_annulus_material_phase(mesh, logical; coordinates = :logical)
    @test phase.wall === :interior
    @test all(abs.(phase.logical .- logical) .<= 8 * eps(T))
    @test all(abs.(T.(phase.position) .- to_cartesian(mesh, logical)) .<= 8 * eps(T))
    again = toroidal_annulus_material_phase(mesh, phase.position)
    @test again.position == phase.position && again.logical == phase.logical
    for (xi, wall, face) in ((zero(T), :inner, 1), (mesh.L[1], :outer, 2))
        seed = (xi, logical[2], logical[3])
        edge = toroidal_annulus_material_phase(mesh, seed; coordinates = :logical)
        @test edge.wall === wall && edge.logical[1] == xi
        @test abs(level(mesh, edge.position, face)) <= big"1e-60"
    end
    @test_throws ArgumentError toroidal_annulus_material_phase(mesh, (4, 0, 0))
    @test_throws ArgumentError toroidal_annulus_material_phase(mesh, logical; coordinates = :polar)

    stencil = toroidal_annulus_material_stencil(mesh, phase)
    for d = 1:3
        nodes = Q.(mesh.op.coordinates[d])
        (i, j), (a, b) = stencil[d].nodes, stencil[d].weights
        @test a + b == 1 && 0 <= b < 1
        @test a * nodes[i] + b * (j > i ? nodes[j] : nodes[j] + Q(mesh.L[d])) == Q(phase.logical[d])
    end
    # The last toroidal cell closes on the first node.
    @test stencil[3].nodes == (3, 1)
    outer = toroidal_annulus_material_phase(mesh, (mesh.L[1], 0, 0); coordinates = :logical)
    @test toroidal_annulus_material_stencil(mesh, outer)[1] == (nodes = (2, 3), weights = (0, 1))
end

# One marker approaches each wall along its section normal. The rest are cold.
function coupled_fixture(shape = ROUND, ::Type{T} = Float64; walls...) where {T}
    mesh = annulus(T, shape)
    count = (mesh.n[1] - 1) * mesh.n[2] * mesh.n[3]
    p = ParticleSet{3,T}(count; q = 1, m = 1)
    load_toroidal_annulus_cold!(p, mesh; number_density = 1)
    p.id .= UInt64.(1:count)
    fill!(p.tag, UInt32(0))
    gap = 2.0^-16
    for (face, slot, start, wall) in ((1, 1, gap, zero(T)), (2, count, mesh.L[1] - gap, mesh.L[1]))
        p.x[1][slot] = start
        target = to_cartesian(mesh, (wall, p.x[2][slot], p.x[3][slot]))
        normal = exit_normal(mesh, target, face)
        for c = 1:3
            p.v[c][slot] = normal[c] / 4
        end
    end
    state = ToroidalAnnulusHybridPIC(
        mesh,
        [p];
        beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1 / 2),
        pe0 = fill(T(1 / 10), mesh.n),
        pressure_reservoir = (1 / 10, 1 / 10),
        walls...,
    )
    return state, [p]
end

const COUPLED_WALLS = (
    specular = (particle_boundary = :specular,),
    restitution = (particle_boundary = :restitution, wall_restitution = (1 / 2, 3 / 4)),
    thermal = (
        particle_boundary = :thermal,
        wall_temperature = (1 / 16, 1 / 32),
        wall_seed = 7,
        wall_angular_velocity = (1 / 8, -1 / 4),
    ),
    mixed = (
        particle_boundary = :mixed,
        wall_laws = (
            inner = (law = :restitution, coefficient = 1 / 2),
            outer = (law = :thermal, temperature = 1 / 32, seed = 9, angular_velocity = -1 / 4),
        ),
    ),
)

@testset "Coupled annulus step with $name walls, $label section, $T" for (name, shape, label, T) in
                                                                         (
    ((name, ROUND, "round", Float64) for name in keys(COUPLED_WALLS))...,
    (:specular, TRIANGULAR, "shaped", Float64),
    (:mixed, TRIANGULAR, "shaped", Float64),
    (:specular, ROUND, "round", Float32),
    (:mixed, TRIANGULAR, "shaped", Float32),
)
    walls = COUPLED_WALLS[name]
    h = 1 / 1024
    st, species = coupled_fixture(shape, T; walls...)
    p = only(species)
    last_slot = length(p.weight)
    incident = [ntuple(c -> p.v[c][i], 3) for i in (1, last_slot)]
    init!(st, species)
    @test step!(st, species, h) === st
    d = toroidal_annulus_diagnostics(st)
    wall = d.material.last_wall
    @test wall.count == (1, 1)
    heat = get(wall, :heat, (zero(Q), zero(Q)))
    mechanical = get(wall, :mechanical, (zero(Q), zero(Q)))
    @test d.energy.total - d.initial_energy + d.cumulative_outward_work -
          d.cumulative_controller_work - sum(heat) - sum(mechanical) - sum(wall.rounding) ==
          d.cumulative_stage_defect + d.cumulative_rk_defect
    @test d.material.charge_before_density_rounding == sum(d.charge)
    # The source half kicks change the speed 1/4 by far less than one percent.
    coefficients = (
        specular = (1, 1),
        restitution = (1 / 2, 3 / 4),
        thermal = (nothing, nothing),
        mixed = (1 / 2, nothing),
    )[name]
    for (face, slot) in enumerate((1, last_slot))
        e = coefficients[face]
        outgoing = ntuple(c -> p.v[c][slot], 3)
        mw = p.m * p.weight[slot]
        if e === nothing
            @test sum(outgoing .* incident[face]) < 0
            @test !iszero(mechanical[face])
        else
            @test all(isapprox.(outgoing, .-e .* incident[face]; atol = 1 / 400))
            @test heat[face] ≈ -(1 - e^2) * mw / 32 rtol = 1e-2
            impulse = Float64.(wall.impulse[face])
            @test all(isapprox.(impulse, (1 + e) * mw .* incident[face]; atol = mw / 200))
        end
    end
    @test d.material.wall_heat == -sum(heat)

    saved = H._checkpoint_state(st, species)
    mktempdir() do directory
        path = joinpath(directory, "walls.bin")
        save_checkpoint(path, st, species)
        step!(st, species, h)
        restored, particles = coupled_fixture(shape, T; walls...)
        init!(restored, particles)
        load_checkpoint!(restored, particles, path)
        @test isequal(H._checkpoint_state(restored, particles), saved)
        step!(restored, particles, h)
        @test isequal(H._checkpoint_state(restored, particles), H._checkpoint_state(st, species))
    end

    # Two contacts exceed a budget of one, and nothing is published.
    limited, markers = coupled_fixture(shape, T; walls..., max_wall_contacts = 1)
    init!(limited, markers)
    before = H._checkpoint_state(limited, markers)
    @test_throws ArgumentError step!(limited, markers, h)
    @test isequal(H._checkpoint_state(limited, markers), before)
end

@testset "Annulus wall policy admission" begin
    for walls in (
        (particle_boundary = :absorbing,),
        (particle_boundary = :specular, wall_temperature = (1, 1)),
        (particle_boundary = :specular, wall_restitution = (1, 1)),
        (particle_boundary = :restitution, wall_restitution = (0, 1)),
        (particle_boundary = :thermal, wall_temperature = (1, 1)),
        (particle_boundary = :thermal, wall_temperature = (0, 1), wall_seed = 1),
        (particle_boundary = :mixed,),
        (particle_boundary = :mixed, wall_laws = (inner = :specular, outer = (law = :thermal,))),
    )
        @test_throws ArgumentError coupled_fixture(; walls...)
    end
end
end
