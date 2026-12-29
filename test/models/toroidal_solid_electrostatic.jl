# Electrostatic particle motion in a solid torus with reflecting, emitting and collecting walls.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/toroidal_solid.jl")

const Q = Rational{BigInt}
const report = toroidal_solid_diagnostics
const BOXED = toroidal_solid_topology(BOX)
started(mesh, species; options...) = init!(ToroidalSolidElectrostaticPIC(mesh, species; options...))

# Straight Cartesian legs in 256-bit arithmetic between walls nr*R + nz*Z <= B. A contact keeps
# ep of the poloidal and et of the toroidal tangent and returns en of the normal speed.
function reference_flight(mesh, (x0, z), (vr, vt, vz), h, (en, ep, et))
    t = toroidal_solid_topology(mesh)
    ring = [map(BigFloat, (3 + t.meridian[i][1], t.meridian[i][2])) for i in t.wall]
    walls = map(ring, circshift(ring, -1)) do (r1, z1), (r2, z2)
        nr, nz = (z2 - z1, r1 - r2) ./ hypot(r2 - r1, z2 - z1)
        return nr, nz, nr * r1 + nz * z1
    end
    R, z, vr, vt, vz, h = big.((3 + x0, z, vr, vt, vz, h))
    angle, heat, hits = big(0.0), big(0.0), NTuple{6,BigFloat}[]
    while true
        time, face = h, 0
        for (i, (nr, nz, B)) in enumerate(walls)
            b0, b1 = B - nz * z, -nz * vz
            # Square nr*R(t) = b0 + b1*t, then discard roots of the other branch.
            a, b, c = b1^2 - nr^2 * (vr^2 + vt^2), b0 * b1 - nr^2 * R * vr, b0^2 - (nr * R)^2
            root = sqrt(max(b^2 - a * c, zero(a)))
            for s in (iszero(nr) ? (-b0 / b1,) : ((root - b) / a, (-root - b) / a))
                0x1p-180 < s < time || continue
                Rs = hypot(R + vr * s, vt * s)
                outward = nr * ((R + vr * s) * vr + vt^2 * s) / Rs + nz * vz
                if abs(nr * Rs - b0 - b1 * s) < 0x1p-180 && outward > 0
                    time, face = s, i
                end
            end
        end
        x, y = R + vr * time, vt * time
        R, z, angle = hypot(x, y), z + vz * time, angle + atan(y, x)
        vr, vt = (x * vr + y * vt) / R, (x * vt - y * vr) / R
        iszero(face) && return (; R, z, angle, velocity = (vr, vt, vz), heat, hits)
        push!(hits, (R - 3, z, vr, vz, vt, mod(angle / (2 * big(pi)), 1)))
        h -= time
        nr, nz, _ = walls[face]
        normal, before = nr * vr + nz * vz, vr^2 + vt^2 + vz^2
        vr, vz = ep * vr - (ep + en) * normal * nr, ep * vz - (ep + en) * normal * nz
        vt *= et
        heat += (before - vr^2 - vt^2 - vz^2) / 2
    end
end

const PLACES = [(0.25, -0.125), (-0.5, 0.25), (0.125, 0.5), (-0.375, -0.5)]
const VELOCITY = [(1.25, 0.5, 0.75), (-1.0, 0.75, -0.5), (0.5, -1.0, 1.5), (-0.75, 0.25, 1.0)]
const SPIN = [Q(3 + c[1]) * Q(v[2]) for (c, v) in zip(PLACES, VELOCITY)]
# The kicks by the field of this weight stay far below eps. Each flight lasts two time units.
const LIGHT = 2.0^-60
flights(mesh, law = (1, 1, 1)) =
    [reference_flight(mesh, c, v, 2.0, law) for (c, v) in zip(PLACES, VELOCITY)]
flying(mesh, places = PLACES, velocity = VELOCITY; options...) =
    started(mesh, [markers(places, velocity; weight = LIGHT)]; options...)
restitution((en, ep, et)) =
    (normal_restitution = en, poloidal_restitution = ep, toroidal_restitution = et)

@testset "Reflected orbits agree with Cartesian flights" begin
    for mesh in (disk((2, 8)), BOX), law in ((1, 1, 1), (0.75, 0.5, 0.25))
        st = flying(mesh; particle_boundary = :specular, restitution(law)...)
        step!(st, 2.0)
        expected, p, d = flights(mesh, law), only(st.owners), report(st)
        for (i, f) in enumerate(expected)
            # Each leg rounds the velocity, the position and the turn. The turn alone rotates
            # the Cartesian velocity by up to pi*eps/2.
            tolerance = 4eps() * (1 + length(f.hits))
            (vr, vt, vz), (s, c) = f.velocity, sincos(f.angle)
            reference = (f.R - 3, f.z, vr * c - vt * s, vr * s + vt * c, vz)
            stored = (p.x[1][i], p.x[2][i], p.v[1][i], p.v[2][i], p.v[3][i])
            @test maximum(abs, stored .- reference) <= tolerance
            turn = p.x[3][i] - f.angle / (2 * big(pi))
            @test abs(turn - round(turn)) <= tolerance
        end
        @test d.wall_contacts == sum(f -> length(f.hits), expected) >= 4
        kept = [Q(law[3])^length(f.hits) for f in expected]
        @test d.angular_momentum == Q(LIGHT) * sum(kept .* SPIN)
        law == (1, 1, 1) && continue
        heat = sum(row -> sum(row.heat_components), d.restitution.cumulative)
        @test heat ≈ LIGHT * sum(f -> f.heat, expected) rtol = 8eps()
    end
end

@testset "Certified flights agree with exact ones in $T" for T in (Float32, Float64)
    rng, decided, doubtful = Xoshiro(3), 0, 0
    for mesh in (disk((2, 8), T), disk((1, 3), T)), _ = 1:40
        walls = H._tse_polygon_walls(mesh)
        point = (T(rand(rng) - 0.5) / 2, T(rand(rng) - 0.5) / 2, rand(rng, T))
        vr, vz, spin = randn(rng, T, 3)
        flight = (mesh, walls, point, vr, vz, Q(spin) / 3, Q(rand(rng, (1 / 8, 1 / 2, 2))))
        certified = H._tse_certified_drift(flight...)
        if certified === nothing
            # The particle reaches the wall, or the certified numbers cannot tell.
            leaves = try
                H._tse_exact_drift(flight...)
                false
            catch err
                occursin("exits the grounded polygon", sprint(showerror, err)) || rethrow()
            end
            doubtful += !leaves
        else
            decided += 1
            @test certified === H._tse_exact_drift(flight...)
        end
    end
    @test decided >= 25
    @test doubtful <= 4
    # A flight that ends on the wall Z = 1 is left to the exact numbers.
    walls = H._tse_polygon_walls(BOX)
    up(h) = H._tse_certified_drift(BOX, walls, (0.0, 0.5, 0.0), 0.0, 1.0, Q(1), Q(h))
    @test up(1 / 4) !== nothing
    @test up(1 / 2) === nothing
end

@testset "An inner-wall tangency and a short excursion between admissible ends" begin
    # R² = (5/2 - 3t)² + (4t)² = 4 + 25(t - 3/10)². Lowering the second
    # speed by one ulp cuts through R = 2, although R(1/2) is still above 2.
    flight(speed, policy) =
        started(BOX, [markers([(-0.5, 0.25)], [(-3, speed, 0)]; q = 0)]; particle_boundary = policy)
    for policy in (:reject, :specular)
        st = step!(flight(4.0, policy), 1 / 2)
        @test only(only(st.owners).x[1]) ≈ sqrt(5) - 3
        if policy === :specular
            @test report(st).wall_contacts == 0
        end
    end
    st = flight(prevfloat(4.0), :reject)
    check_rejected(() -> step!(st, 1 / 2), "exits the grounded polygon", st)
end

@testset "A contact at the end of a step stays on the wall" begin
    # A neutral particle reaches the top wall Z = 1 at t = 1/2 with R = hypot(3, 3/8).
    R = hypot(3, 3 / 8)
    for (en, ep, et) in ((1, 1, 1), (1 / 2, 1, 1), (1 / 2, 1 / 2, 1), (1, 1 / 2, 1 / 4))
        ion = markers([(0.0, 0.5)], [(0.0, 0.75, 1.0)]; q = 0)
        law = restitution((en, ep, et))
        st = step!(started(BOX, [ion]; particle_boundary = :specular, law...), 1 / 2)
        p, radial, toroidal = only(st.owners), ep * 9 / 32 / R, et * 9 / 4 / R
        @test report(st).wall_contacts == 1
        @test p.x[2] == [1]
        @test only(p.x[1]) ≈ R - 3 atol = 8eps()
        @test p.v[3] == [-en]
        @test hypot(only(p.v[1]), only(p.v[2])) ≈ hypot(radial, toroidal) rtol = 8eps()
        @test Float64(report(st).angular_momentum) ≈ et * 9 / 4 rtol = 8eps()
        # The next step leaves the wall.
        @test only(only(step!(st, 1 / 2).owners).x[2]) == 1 - en / 2
    end
    # The outer wall R = 4 is reached at the same time and sends the particle back.
    ion = markers([(0.5, 0.25)], [(1.0, 0.0, 0.0)]; q = 0)
    st = step!(started(BOX, [ion]; particle_boundary = :specular), 1 / 2)
    p = only(st.owners)
    @test (only(p.x[1]), only(p.x[2])) == (1, 0.25)
    @test (only(p.v[1]), only(p.v[3])) == (-1, 0)
    step!(st, 1 / 2)
    @test only(p.x[1]) ≈ 0.5 atol = 4eps()
end

@testset "The angular momentum follows from the velocity along the torus" begin
    # After a quarter turn the radial direction is y and the toroidal direction is -x.
    velocity = [(-vt, vr, vz) for (vr, vt, vz) in VELOCITY]
    st = started(BOX, [markers(PLACES, velocity; weight = LIGHT, turn = 1 / 4)])
    @test report(st).angular_momentum == Q(LIGHT) * sum(SPIN)
end

@testset "Collectors keep the charge, the momentum and the energy" begin
    places, velocity = [PLACES; (0.125, 0.125)], [VELOCITY; (0.0, 0.0, 0.0)]
    st = step!(flying(BOX, places, velocity; particle_boundary = :absorbing), 2.0)
    d = report(st)
    a, absorbed = d.absorption, d.last_report.absorbed
    @test only(st.owners).id == [5]
    @test d.charge == Q(LIGHT)
    @test [hit.slot for hit in absorbed] == 1:4
    for (hit, f) in zip(absorbed, flights(BOX))
        found = (hit.meridian..., hit.velocity..., hit.turn)
        @test maximum(abs, found .- first(f.hits)) <= 8eps()
    end
    # Wall deposits are linear along a facet, so they keep the charge and its first moments.
    wall = BOXED.meridian[BOXED.wall]
    @test sum(a.surface_charge) == 4Q(LIGHT)
    @test a.particle_plus_collected_charge == 5Q(LIGHT)
    for k = 1:2
        moment = sum(c * x[k] for (c, x) in zip(a.surface_charge, wall))
        @test moment == Q(LIGHT) * sum(hit -> hit.meridian[k], absorbed)
    end
    @test a.facet_area ≈ [12, 8, 8, 12, 8] .* pi
    collected = [Float64(facet.charge) for facet in a.cumulative]
    @test a.mean_collected_charge_density ≈ collected ./ a.facet_area
    @test a.axial_angular_impulse == Q(LIGHT) * sum(SPIN)
    energy = LIGHT * sum(v -> sum(abs2, v), VELOCITY) / 2
    @test Float64(a.collected_kinetic_energy) ≈ energy rtol = 8eps()
    @test_throws "requires the original marker inventory" init!(st)
end

@testset "Signed and zero-weight markers collected on the same facet" begin
    up = (0, 0, 1)
    ions = markers([(0.25, 0.5), (0.0, 0.5)], [up, up]; weight = [2, 0])
    electrons = markers([(-0.25, 0.5)], [up]; q = -1, weight = 2)
    st = started(BOX, [ions, electrons]; particle_boundary = :absorbing)
    # The two charged markers have the same interior hat value, so the grounded
    # potential vanishes. Their wall deposits cancel in total but leave a dipole.
    @test all(iszero, st.potential)
    d = report(step!(st, 1 / 2))
    top = d.absorption.cumulative[4]
    @test top.count == length(d.last_report.absorbed) == 3
    @test (top.charge, top.absolute_charge, top.mass, top.kinetic) == (0, 4, 4, 2)
    @test top.surface_charge == (1 // 2, -1 // 2)
    @test d.absorption.surface_charge == [0, 0, 0, 1 // 2, -1 // 2]
    @test all(p -> isempty(p.weight), st.owners)
    @test all(iszero, d.last_report.weak_charge_transport)
    @test report(step!(st, 1 / 2)).absorption.cumulative == d.absorption.cumulative
end

@testset "A hot facet emits a flux-weighted Maxwellian" begin
    temperature, m, n = 1 / 64, 2, 256
    places = [(-0.5 + i / n, 0.5) for i = 1:n]
    p = markers(places, fill((0.0, 0.0, 8.0), n); q = 0, m)
    # Only the fourth facet, the top, is hit.
    wall = (wall_temperature = (1, 1, 1, temperature, 1), wall_seed = 3)
    st = step!(started(BOX, [p]; particle_boundary = :thermal, wall...), 1 / 8)
    d = report(st)
    samples = [c.sample for c in d.thermal_wall.contacts]
    @test length(samples) == n
    @test p.v[3] == [-s[1] for s in samples]
    @test d.angular_momentum == m * sum(Q(3 + x[1]) * Q(s[3]) for (x, s) in zip(places, samples))
    @test Float64(d.kinetic_energy) ≈ m * sum(s -> sum(abs2, s), samples) / 2 rtol = 8eps()
    # The normal energy is exponential with mean T. Each tangential energy has mean T/2 and
    # deviation T/sqrt(2). Allow five standard errors.
    mean_energy(k) = sum(s -> m * s[k]^2 / 2, samples) / (n * temperature)
    @test abs(mean_energy(1) - 1) < 5 / sqrt(n)
    @test all(k -> abs(mean_energy(k) - 1 / 2) < 5 / sqrt(2n), 2:3)
    heat = sum(row -> sum(row.heat_components), d.thermal_wall.cumulative)
    @test Float64(d.initial_energy - d.kinetic_energy) ≈ heat rtol = 8eps()
    @test sum(row -> row.represented_heat, d.thermal_wall.cumulative) ≈ heat rtol = 8eps()
end

@testset "The same diffuse release can reach a collector in one step" begin
    function fresh(velocity = (0, 0, 1); budget = 2)
        p = markers([(0.0, 0.5)], [velocity]; q = 0)
        return started(
            BOX,
            [p];
            particle_boundary = :absorbing,
            absorbing_facets = (true, true, true, false, true),
            wall_temperature = 1 / 8,
            wall_seed = 3,
            max_wall_contacts = budget,
        )
    end
    release(st) = only(report(step!(st, 1 / 2)).thermal_wall.contacts)
    # Both velocities reach the top at the same time. The seed and address fix the draw.
    normal, oblique = release(fresh()), release(fresh((0.25, 0.5, 1.0)))
    @test normal.address == oblique.address
    @test normal.incoming_ell != oblique.incoming_ell
    speed, _, toroidal = normal.address.sample
    # Vertical motion alone would reach the opposite wall after 2/speed. A side
    # collector may intercept the particle first. Both outcomes need two contacts.
    duration = 1 / 2 + 3 / speed
    limited = fresh(; budget = 1)
    check_rejected(() -> step!(limited, duration), "contact budget exhausted", limited)
    @test release(limited) == normal
    d = report(step!(fresh(), duration))
    hit = only(d.last_report.absorbed)
    @test only(d.thermal_wall.contacts) == normal
    @test hit.ordinal == d.wall_contacts == 2
    @test hit.elapsed > normal.address.elapsed
    @test hit.ell == normal.outgoing_ell == 3Q(toroidal)
    @test d.absorption.axial_angular_impulse == hit.ell
    @test iszero(d.axial_angular_impulse)
end

@testset "Collecting and emitting facets act side by side" begin
    # Only the first particle meets the collecting outer wall first.
    mask, wall = (false, true, true, false, false), (wall_temperature = 1 / 64, wall_seed = 3)
    st = flying(BOX; particle_boundary = :absorbing, absorbing_facets = mask, wall...)
    d = report(step!(st, 2.0))
    @test first(d.last_report.absorbed).slot == 1
    @test length(d.thermal_wall.contacts) >= 3
    @test all(contact -> !mask[contact.address.facet], d.thermal_wall.contacts)
    @test d.angular_momentum + d.axial_angular_impulse == Q(LIGHT) * sum(SPIN)
    # Without a temperature the other facets reflect.
    st = flying(BOX; particle_boundary = :absorbing, absorbing_facets = mask)
    d = report(step!(st, 2.0))
    @test first(d.last_report.absorbed).slot == 1
    @test d.wall_contacts > length(d.last_report.absorbed)
    @test d.angular_momentum + d.absorption.axial_angular_impulse == Q(LIGHT) * sum(SPIN)
end

@testset "The field accelerates each particle by q*E/m" begin
    # The first particle leaves the axis upwards. On the axis the field is the mean over the
    # adjoining triangles. The other particles start at rest.
    places = [(0.0, 0.0); [Tuple(centroid(BOXED, k)) for k in eachindex(BOXED.triangles)]]
    velocity = [(0, 0, 2.0^-12); fill((0, 0, 0), 7)]
    ions = markers(places, velocity; q = 2, m = 1 / 2, weight = 1:8)
    st = started(BOX, [ions]; permittivity = 3)
    fields = map(eachindex(BOXED.triangles)) do k
        gradient = functions_at(BOXED, k, POINTS[1]).gradient
        slope = mixture(map(i -> st.potential[i], BOXED.triangles[k]), gradient)
        return -collect(slope), triangle_volume(BOXED, k)
    end
    h = 2.0^-16
    step!(st, h)
    found = [[ions.v[1][i], ions.v[3][i] - velocity[i][3]] ./ (4h) for i = 1:8]
    fan = filter(k -> 1 in BOXED.triangles[k], eachindex(fields))
    axis = sum(k -> prod(fields[k]), fan) / sum(k -> fields[k][2], fan)
    # The first particle feels the second half of its kick in the triangle that it enters.
    entered = only(filter(fan) do k
        shares = functions_at(BOXED, k, POINTS[1]).gradient
        return all(g -> along(g, (0, h) .- centroid(BOXED, k)) > -1 / 3, shares)
    end)
    expected = [[(axis + fields[entered][1]) / 2]; first.(fields)]
    @test all(<=(1e-7), map(gap, found, expected))
end

@testset "The energy error has the second order" begin
    mesh = disk((2, 8))
    t = toroidal_solid_topology(mesh)
    function fresh()
        velocity = [(1, 4, -1), (-2, 2, 1), (0, -2, 2), (-1, 8, 1)]
        places = [centroid(t, k) for k in (2, 6, 9, 23)]
        ions = markers(places, velocity; weight = [4, 3, 2, 5], scale = 1 / 32)
        law = (q = -1, m = 1 / 4, weight = [2, 4], scale = 1 / 32)
        places = [centroid(t, k) for k in (15, 20)]
        electrons = markers(places, [(1, 6, 0), (2, -4, -2)]; law...)
        return started(mesh, [ions, electrons]; permittivity = 2)
    end
    energy(d) = d.kinetic_energy + d.electrostatic_energy
    (_, coarse), (st, fine) = drift(fresh, energy, 1 / 2, 4), drift(fresh, energy, 1 / 2, 8)
    # Particles stay in their triangles, where the force is the exact gradient of the energy.
    @test 3.9 < coarse / fine < 4.1
    opening, d = fresh(), report(st)
    @test (d.time, d.step, d.charge) == (1 / 2, 8, 8)
    @test d.angular_momentum == report(opening).angular_momentum
    charge = toroidal_solid_charge(mesh, opening.owners)
    r = toroidal_solid_poisson!(zeros(length(charge)), mesh, charge; permittivity = 2)
    @test report(opening).electrostatic_energy == r.energy
    @test opening.charge == charge
end

@testset "Refused steps and inputs" begin
    alone(place, velocity; options...) = flying(BOX, [place], [velocity]; options...)
    specular = (; particle_boundary = :specular)
    for (message, st, h) in (
        ("exits the grounded polygon", flying(BOX), 2),
        ("exits the grounded polygon", alone((-0.5, 0.0), (-1.0, 0.0, 0.0)), 1),
        ("contact budget exhausted", flying(BOX; specular..., max_wall_contacts = 1), 8),
        # The walls R = 4 and Z = 1 are reached together. No unique normal exists there.
        ("reaches a polygon corner", alone((0.0, 0.0), (0.5, 0.0, 0.5); specular...), 4),
        ("reaches an imported facet junction", alone((0.0, 0.0), (0.5, 0.0, 0.0); specular...), 4),
        ("time step must be nonnegative", flying(BOX), -1),
    )
        check_rejected(() -> step!(st, h), message, st)
    end
    st = flying(BOX)
    only(st.owners).v[1][1] += 1
    @test_throws "particle views changed; call init!" step!(st, 1)
    step!(init!(st), 0)
    st.potential[1] += 1
    @test_throws "public field views changed" step!(st, 1)
    init!(st)
    only(st.owners).weight[1] += 1
    @test_throws "fixed population storage" step!(st, 1)
    st._busy[] = true
    @test_throws "already has an active operation" step!(st, 1)

    ion(; velocity = (0, 0, 0), options...) = markers([(0.0, 0.5)], [velocity]; options...)
    model(species = [ion()]; options...) = ToroidalSolidElectrostaticPIC(BOX, species; options...)
    refused(message, species = [ion()]; options...) = message => () -> model(species; options...)
    hot = (particle_boundary = :thermal, wall_seed = 1)
    near = 1 - 1 // big(10)^30
    check_inputs(
        "initialize the solid toroidal PIC" => () -> step!(model(), 1),
        "velocity must be finite" => () -> init!(model([ion(; velocity = (NaN, 0, 0))])),
        refused("requires at least one population", ParticleSet{3,Float64}[]),
        refused("positive mass and nonnegative weights", [ion(; weight = -1)]),
        refused("roles overlap", (p = ion(); [p, p])),
        refused("permittivity must be positive"; permittivity = 0),
        refused("positive Poisson residual tolerance"; rtol = 0),
        refused("particle boundary must be"; particle_boundary = :open),
        refused("budget must be a positive integer"; specular..., max_wall_contacts = 0),
        refused("normal restitution must lie in (0,1]"; specular..., normal_restitution = 0),
        refused("poloidal restitution must lie in [0,1]"; specular..., poloidal_restitution = 2),
        refused("preserve its nonunit value"; specular..., normal_restitution = near),
        refused("preserve its interior value"; specular..., toroidal_restitution = near),
        refused("coefficients require particle_boundary=:specular"; normal_restitution = 0.5),
        refused("mask requires particle_boundary=:absorbing"; absorbing_facets = (true,)),
        refused(
            "Boolean mask in facet order";
            particle_boundary = :absorbing,
            absorbing_facets = (true,),
        ),
        refused("seed require particle_boundary=:thermal"; wall_temperature = 1),
        refused("requires an integer wall_seed"; hot..., wall_seed = true, wall_temperature = 1),
        refused("a temperature or one per facet"; hot..., wall_temperature = (1, 1)),
        refused("wall temperature must be finite and positive"; hot..., wall_temperature = 0),
    )
end

@testset "A solid marker's energy can lie beyond the Float64 exponent range" begin
    for k in (-1074, -538, -537, -536, 0, 511, 512, 513)
        speed = ldexp(1.0, k)
        p = markers([(0.0, 0.0)], [(0, 0, speed)]; q = 0)
        st = started(BOX, [p])
        expected = Q(speed)^2 / 2
        @test report(st).kinetic_energy == expected
        @test iszero(report(st).cartesian_kinetic_rounding)
        step!(st, ldexp(1.0, -max(k, 0) - 4))
        @test H._checkpoint_state(st).initial_energy == expected
        @test report(st).kinetic_energy == expected
        @test iszero(report(st).cumulative_energy_change)
    end
end
