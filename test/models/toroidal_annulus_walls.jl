# Straight ion flights between the walls of the toroidal annulus: where they end, how each wall
# law turns them, and the exact positions that connect one flight with the next.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# The walls are the tubes with the radii 1/4 and 1/2 around the circle R = 2.
const RADII = (; R0 = 2.0, r_inner = 0.25, r_outer = 0.5)
const ROUND = (; elongation = 1.0, Z0 = 0.0, vertical_shift = 0.0, radial_shift = 0.0)
const SHIFTED = (; elongation = 1.5, Z0 = 0.125, vertical_shift = 0.125, radial_shift = -0.0625)
annulus(T = Float64; shape = ROUND, triangularity = 0.0) =
    ToroidalAnnulusGrid((3, 3, 3); RADII..., shape..., triangularity, T)

# The section r = const of the documented map with its angle eliminated. Negative is inside.
function level(mesh, (x, y, z), face)
    r = big(face == 1 ? mesh.r_inner : mesh.r_outer)
    height = (z - mesh.Z0 - mesh.vertical_shift * r) / mesh.elongation
    center = mesh.R0 + mesh.radial_shift * r + mesh.triangularity * height^2 / r
    return (sqrt(big(x)^2 + big(y)^2) - center)^2 + height^2 - r^2
end
side(face) = face == 1 ? 1 : -1

# The unit normal of a wall that points into the plasma, from central differences.
function normal(mesh, point, face)
    h, at = big"1e-30", BigFloat[point...]
    shifted(d, s) = [at[i] + (i == d) * s * h for i = 1:3]
    difference(d) = level(mesh, shifted(d, 1), face) - level(mesh, shifted(d, -1), face)
    return side(face) * normalize(map(difference, 1:3))
end

# The first wall that a flight leaves, and the time, from fine samples and bisection.
function first_exit(mesh, p, v, duration)
    left(t) = findfirst(face -> side(face) * level(mesh, p + t * v, face) < -big"1e-60", 1:2)
    times = BigFloat(duration) / 300 .* (0:300)
    k = findfirst(t -> left(t) !== nothing, times)
    k === nothing && return nothing
    lo, hi = times[k-1], times[k]
    while hi - lo > big"1e-60"
        middle = (lo + hi) / 2
        left(middle) === nothing ? (lo = middle) : (hi = middle)
    end
    return left(hi), lo
end

# Wall laws with heat wrap the record of the contact.
contact(event) = hasproperty(event, :contact) ? event.contact : event
heat(event) = hasproperty(event, :contact) ? event.specific_ion_heat : zero(Q)
nearest(got, want) = all(abs.(big.(got) - want) .<= big.(eps.(got)) / 2 .+ big"1e-40")

@testset "Exact contact signs and counts on the open flight" begin
    # Include both endpoints, a tangency, rational roots off the binary grid and an
    # eighth-degree polynomial, as for a section with triangularity.
    for roots in
        (Q[-1, 0, 1], Q[-1, 1//3, 1], Q[1//2, 1//2], Q[0, 1//5, 1//3, 1//3, 1//2, 4//7, 1, 2])
        poly = Q[5//11]
        for root in roots
            poly = H._tah_specular_polynomial_product(poly, Q[-root, 1])
        end
        integers = H._tah_contact_integers(poly)
        for t in [roots; Q[0, 1//11, 7//15, 1, 3]]
            @test H._tah_contact_sign(integers, t) == sign(prod(t .- roots))
        end
        for h in Q[1//7, 1//3, 7//9, 1, 3]
            bound = H._tah_contact_root_bound(poly, h)
            count = sum(r -> 0 < r < h, roots)
            @test bound >= count && iseven(bound - count)
            @test bound >= 2 || bound == length(unique(filter(r -> 0 < r < h, roots)))
        end
    end
    # Two sign changes alone do not prove that there is a crossing. The polynomial
    # (t-1)^2 + 1/4 stays positive, and (t-1)^2 only touches zero.
    for poly in (Q[5//4, -2, 1], Q[1, -2, 1])
        @test H._tah_contact_root_bound(poly, Q(2)) == 2
        @test H._tah_contact_first_exit(poly, -1, Q(2)) === nothing
    end
end

@testset "Integer contact polynomial preserves the physical level" begin
    for shape in (ROUND, SHIFTED), tri in (-0.25, 0.25)
        mesh = annulus(; shape, triangularity = tri)
        for speed in ((0, 0, 0), (1 // 3, -1 // 5, 0), (-2 // 7, 3 // 5, 7 // 11)),
            radius in (mesh.r_inner, mesh.r_outer)

            p, v, r = (Q(9 // 4), Q(1 // 7), Q(1 // 9)), Q.(speed), Q(radius)
            polynomial = H._tah_contact_polynomial(mesh, p, v, radius)
            @test all(isinteger, polynomial)
            @test abs(reduce(gcd, numerator.(polynomial))) == 1
            # Evaluate the equation of the tube directly at nine distinct
            # times, enough to identify a polynomial of degree at most eight.
            function value(t)
                x, y, z = p .+ t .* v
                h = (z - Q(mesh.Z0) - Q(mesh.vertical_shift) * r) / Q(mesh.elongation)
                c = Q(mesh.R0) + Q(mesh.radial_shift) * r + Q(tri) * h^2 / r
                return (x^2 + y^2 + h^2 + c^2 - r^2)^2 - 4c^2 * (x^2 + y^2)
            end
            scale = first(polynomial) / value(Q(0))
            @test scale > 0
            for t in Q.(-4:4) ./ 7
                @test H._tah_contact_eval(polynomial, t) == scale * value(t)
            end
        end
    end
    mesh = annulus(; triangularity = 0.25)
    rest = (Q(0), Q(0), Q(0))
    @test isempty(H._tah_contact_polynomial(mesh, (Q(5 // 2), Q(0), Q(0)), rest, mesh.r_outer))
end

@testset "Signs at an irrational wall time" begin
    bracket = (Q(7 // 5), Q(3 // 2))
    # The root sqrt(2) is shared by these two polynomials, but the third
    # root of the cubic lies outside the flight.
    factor = Q[-2, 0, 1]
    cubic = H._tah_specular_polynomial_product(factor, Q[3, 1])
    root = H._TAHSpecularRoot(cubic, 1, bracket)
    for poly in (Q[2//7, -1, 1], Q[-3, 1], Q[0, 1//13])
        side = sign(H._tah_contact_eval(poly, first(bracket)))
        @test H._tah_contact_interval_sign(poly, bracket...) == side
        @test H._tah_specular_sign(root, poly) == side
        @test H._tah_specular_sign(root, -poly) == -side
        @test root.bracket == bracket
        @test H._tah_specular_polynomial_product(poly, poly) ==
              H._tah_specular_polynomial_product(poly, copy(poly))
    end
    @test H._tah_contact_interval_sign(factor, bracket...) == 0
    @test H._tah_specular_sign(root, factor) == 0
    @test H._tah_specular_sign(root, cubic) == 0
    @test H._tah_specular_sign(root, Q[-10//7, 1]) == -1
    @test last(root.bracket) <= 10 // 7
    @test H._tah_specular_sign(root, Q[-7//5, 1]) == 1
    @test iszero(H._tah_contact_eval(Q[], Q(0)))
end

# Follow a drift from wall to wall. `turn(face, ordinal, v, crossing, position)` gives the
# velocity after a contact, `spin` the angular velocity of both walls.
function check_legs(@nospecialize(turn), mesh, @nospecialize(drift), start, speed, duration, spin)
    T, p, v, rest = eltype(mesh.r), Q[start...], Q[speed...], Q(duration)
    # The documented bounds of a displacement, half a unit in the last place of the major
    # radius and of the height that the outer wall reaches.
    width = Q(mesh.R0) + (1 + Q(mesh.radial_shift)) * Q(mesh.r_outer)
    height = (Q(mesh.elongation) + abs(Q(mesh.vertical_shift))) * Q(mesh.r_outer)
    bounds, tiny = (width, width, height) .// big(2)^precision(T), big"1e-55"
    for (ordinal, event) in enumerate(drift.events)
        c, elapsed = contact(event), Q(duration) - rest
        face, time = first_exit(mesh, p, v, rest)
        lo, hi = c.exact_contact_time
        @test c.face == face && c.wall === (:inner, :outer)[face] && lo <= elapsed + time <= hi
        # The ion stops just before the wall and moves to an exact point of the wall.
        @test c.time == lo && Q[c.incoming_velocity...] == v
        @test Q[c.position...] - Q[c.anchor_displacement...] == p + (lo - elapsed) * v
        @test abs(level(mesh, c.position, face)) < big"1e-60"
        @test all(abs.(c.anchor_displacement) .<= bounds)
        missed = c.position .- (p + time * v)
        @test all(d -> c.anchor_error[d][1] - tiny < missed[d] < c.anchor_error[d][2] + tiny, 1:3)
        @test nearest([c.outgoing_velocity...], turn(face, ordinal, v, p + time * v, c.position))
        # The energy comes from heat, from the moving wall and from rounding the velocity.
        out, wall = Q[c.outgoing_velocity...], Q(spin[face]) * Q[-c.position[2], c.position[1], 0]
        change, rounding = (dot(out, out) - dot(v, v)) / 2, c.specific_velocity_rounding_work
        @test change == heat(event) + dot(wall, out - v) + rounding
        @test abs(rounding) <= eps(T) * norm(out - wall) * (norm(out - wall) + norm(wall))
        @test Q[c.specific_wall_impulse...] == v - out
        p, v, rest = Q[c.position...], out, Q(duration) - lo
    end
    @test first_exit(mesh, p, v, rest) === nothing
    @test Q[drift.position...] == p + rest * v && Q[drift.velocity...] == v
    total(name) = sum(event -> Q[getproperty(contact(event), name)...], drift.events)
    @test Q[drift.anchor_displacement...] == total(:anchor_displacement)
    @test Q[drift.specific_wall_impulse...] == total(:specific_wall_impulse)
    @test Q[drift.specific_ion_impulse...] == -total(:specific_wall_impulse)
    @test Q[drift.specific_velocity_rounding_work] == total(:specific_velocity_rounding_work)
    @test drift.specific_wall_heat == -sum(heat, drift.events)
end

@testset "A flight ends where it first leaves the annulus in $T" for T in (Float32, Float64)
    mesh, middle = annulus(T), (19 / 8, 0.0, 0.0)
    hit(point, velocity, duration) = toroidal_annulus_contact(mesh, point, velocity, duration)
    # Along x the walls are 1/8 away. The time is exact, also in a flight of 0.3.
    for (speed, face, wall) in ((-1.0, 1, :inner), (1.0, 2, :outer)), duration in (1.0, 0.125, 0.3)
        eighth = (1 // 8, 1 // 8)
        receipt = (; face, wall, outward_sign = -side(face), exact_time = eighth, time = eighth)
        @test hit(middle, (speed, 0.0, 0.0), duration) == receipt
    end
    # The line of this inboard flight also meets the inner wall, but on the other side.
    @test hit((13 / 8, 0.0, 0.0), (-1.0, 0.0, 0.0), 3.75).exact_time == (1 // 8, 1 // 8)
    # A toroidal flight leaves where (19/8)^2 + t^2 = (5/2)^2. A vertical one touches the inner
    # circle, which is no exit, and leaves where (1/4)^2 + (t - 1/8)^2 = (1/2)^2. A chord crosses
    # the outer wall twice, where (47/32)^2 + (t - 15/16)^2 = (3/2)^2.
    toroidal, vertical = (middle, (0.0, 1.0, 0.0)), ((9 / 4, 0.0, -1 / 8), (0.0, 0.0, 1.0))
    chord = (47 / 32, -15 / 16, 0.0), (0.0, 1.0, 0.0)
    roots = sqrt(big(39)) / 8, (1 + sqrt(big(12))) / 8, (30 - sqrt(big(95))) / 32
    for (flight, time) in zip((toroidal, vertical, chord), roots)
        exit = hit(flight..., 1.25)
        (lo, hi), (before, after) = exit.exact_time, exit.time
        @test exit.wall === :outer && lo < time < hi
        @test Q(before) <= lo && hi <= Q(after) && after == nextfloat(before)
    end
    @test hit(vertical..., 0.25) === hit(middle, (1.0, 0.0, 0.0), 0.0625) === nothing
    @test hit(middle, (0.0, 0.0, 0.0), 1.0) === nothing
    # Without a duration only the start is checked, here on the outer wall.
    @test hit((5 / 2, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0) === nothing
    # From a point on the wall it leaves at once, also along the tangent, or it crosses.
    for (velocity, time) in (((1.0, 0.0, 0.0), 0), ((0.0, 1.0, 0.0), 0), ((-1.0, 0.0, 0.0), 1 // 4))
        @test hit((5 / 2, 0.0, 0.0), velocity, 1.0).exact_time == (time, time)
    end
end

@testset "Wall contact bounds with a shared integer polynomial in $T" for T in (Float32, Float64)
    # t(1-t)(t-r) has a second zero at each boundary. Its only interior
    # root is r. The two boundary zeros cannot own an interior crossing.
    sub = Q(nextfloat(zero(T)))
    for root in (sub / 3, sub, 3sub / 2, Q(1 // 3), Q(1 // 2), Q(prevfloat(one(T))))
        for outward in (-1, 1)
            p = outward .* Q[0, -root, 1+root, -1]
            original = deepcopy(p)
            bracket = (zero(Q), one(Q))
            (lo, hi), (a, b) = H._tah_contact_machine_bracket(T, p, outward, bracket)
            @test p == original
            @test Q(a) <= lo <= root <= hi <= Q(b)
            @test a == b ? Q(a) == root : nextfloat(a) == b
            @test lo == hi ? lo == root : 0 < lo < root < hi < 1
        end
    end
    # Large integer coefficients share their numerators with the sign work.
    common = big(3)^400
    p = Q[-common, 3common]
    original = deepcopy(p)
    @test first(H._tah_contact_machine_bracket(T, p, 1, (Q(0), Q(2 // 3)))) ==
          (Q(1 // 3), Q(1 // 3))
    @test p == original
end

@testset "Contacts with closed forms are exact in $T" for T in (Float32, Float64)
    mesh = annulus(T)
    drift(p, v, h) = toroidal_annulus_specular_drift(mesh, p, v, h; max_wall_contacts = 4)
    half = H._tah_restitution_wall(T, (0.5, 0.5))
    lossy(p, v, h) = H._tah_run_wall_drift(mesh, Q.(p), Q.(v), Q(h), 2, half)
    radial = (19 / 8, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0
    elastic, passive = drift(radial...), lossy(radial...)
    @test [e.time for e in elastic.events] == [1, 3, 5, 7] .// 8
    @test [e.wall for e in elastic.events] == [:outer, :inner, :outer, :inner]
    @test elastic.position == (19 // 8, 0, 0) && elastic.velocity == (1, 0, 0)
    # The speeds are 1, 1/2 and 1/4. Each contact keeps a quarter of the energy.
    @test [e.contact.time for e in passive.events] == [1, 5] .// 8
    @test passive.position == (75 // 32, 0, 0) && passive.velocity == (1 / 4, 0, 0)
    @test passive.specific_wall_heat == 15 // 32

    # A vertical flight meets the inner circle after half its time, at a 3-4-5 triangle with
    # the normal (4/5, -3/5). Its normal velocity is -3/5.
    vertical = Q.((11 // 5, 0, -291 // 640)), (0.0, 0.0, 1.0), 39 / 64
    for (law, e, velocity) in ((drift, 1, (24, 0, 7) .// 25), (lossy, 1 // 2, (36, 0, 23) .// 50))
        result = law(vertical...)
        c = contact(only(result.events))
        @test c.exact_contact_time == (39 // 128, 39 // 128) && all(iszero, c.anchor_displacement)
        @test c.position == (11 // 5, 0, -3 // 20) && c.outgoing_velocity == T.(velocity)
        @test result.specific_wall_heat == (1 - e^2) * (3 // 5)^2 / 2
    end
    # At the speed 25/32 this contact comes at 39/100. That is no binary number, but the
    # components of the new velocity are.
    slower = first(drift(vertical[1], (0.0, 0.0, 25 / 32), 1.0).events)
    lo, hi = slower.exact_contact_time
    @test lo < 39 // 100 < hi && slower.outgoing_velocity == (3 / 4, 0, 7 / 32)
    # The wall is met after half of a duration that is no binary number either.
    halfway, _ = H._tah_annular_contact(mesh, Q.(radial[1]), Q.((3 // 8, 0, 0)), Q(2 // 3))
    @test halfway.exact_time == (1 // 3, 1 // 3)

    # A toroidal flight from x = 75/32 meets the outer wall at y = 5*sqrt(31)/32. The y
    # component 1 - 2*(y/R)^2 = 97/128 is a stored number although the time is irrational.
    toroidal = (75 / 32, 0.0, 0.0), (0.0, 1.0, 0.0)
    receipt = toroidal_annulus_specular_contact(mesh, toroidal..., 2.0)
    outgoing = (T(-15 * sqrt(big(31)) / 128), T(97 / 128), zero(T))
    impulse, (lo, hi) = Q.(outgoing) .- (0, 1, 0), receipt.contact.exact_time
    @test lo < 5 * sqrt(big(31)) / 32 < hi && receipt.remaining_time == (2 - hi, 2 - lo)
    @test receipt.outgoing_velocity == outgoing
    @test receipt.specific_ion_impulse == impulse && receipt.specific_wall_impulse == .-impulse
    @test receipt.specific_velocity_rounding_work == (sum(abs2, Q.(outgoing)) - 1) / 2
    @test toroidal_annulus_specular_contact(mesh, toroidal..., 0.5) === nothing
    # From x = 5/2*s the y component becomes v*(2s^2 - 1). For these values it lies in the
    # middle between two stored numbers, and the one with an even last digit is taken.
    v, s = T === Float32 ? (1, 7681 // 2^13) : (5 // 4, 65000001 // 2^26)
    even = toroidal_annulus_specular_contact(mesh, (5 // 2 * s, 0, 0), (0, v, 0), 2)
    @test even.outgoing_velocity[2] == T(big(v * (2s^2 - 1)))

    # This vertical flight takes half its time to the outer wall. One unit in the last place of
    # the time moves the ion by three times the largest height error, so the contact needs a
    # sharper time.
    p, v, law = (37 / 16, 0.0, -3 / 8), (0.0, 0.0, 3 / 2), H._tah_restitution_wall(T, (1, 3 / 4))
    fast = H._tah_run_wall_drift(mesh, Q.(p), Q.(v), Q(1), 1, law)
    check_legs(mesh, fast, p, v, 1.0, (0, 0)) do face, _, v, _, at
        v - 7 // 4 * dot(v, normal(mesh, at, face)) * normal(mesh, at, face)
    end
end

@testset "Every wall law holds in shaped sections" begin
    # In the triangular section this flight meets the inner wall at an angle of five degrees.
    p, v, duration = (1.9375, 0.0, 0.5625), (-0.5, 0.25, -0.625), 1.5
    e, temperature, spin, seed = (0.75, 0.5), (0.25, 0.125), (0.25, -0.125), UInt64(11)
    key = (; mass = Q(2), step = 3, population = 2, marker = 5, id = UInt64(7))
    fly(mesh, law) = H._tah_run_wall_drift(mesh, Q.(p), Q.(v), Q(duration), 64, law)
    # A wall with the restitution e, and one that emits a sample and moves with its rotation.
    bounce(e, v, n) = v - (1 + e) * dot(v, n) * n
    function emit(face, ordinal, at, n, spin)
        vn, (vt, vp), _ = H._tah_thermal_lanes(temperature[face], seed, key, face, ordinal)
        toroidal = [-at[2], at[1], 0] / sqrt(at[1]^2 + at[2]^2)
        return vn * n + vt * toroidal + vp * cross(toroidal, n) + spin[face] * [-at[2], at[1], 0]
    end
    for triangularity in (0.0, 0.125)
        mesh = annulus(; shape = SHIFTED, triangularity)
        phase = toroidal_annulus_material_phase(mesh, p)
        elastic = toroidal_annulus_specular_drift(mesh, phase, v, duration)
        check_legs(mesh, elastic, p, v, duration, (0, 0)) do face, _, v, crossing, _
            bounce(1, v, normal(mesh, crossing, face))
        end
        @test Set(event.face for event in elastic.events) == Set(1:2)
        @test elastic.phase.position == elastic.position
        mapped = to_cartesian(mesh, elastic.phase.logical)
        @test collect(mapped) ≈ Float64[elastic.position...] atol = 8eps()

        passive = fly(mesh, H._tah_restitution_wall(Float64, e))
        check_legs(mesh, passive, p, v, duration, (0, 0)) do face, _, v, _, at
            bounce(e[face], v, normal(mesh, at, face))
        end
        # Only the inner wall rotates.
        halted = (spin[1], 0.0)
        wall = H._tah_thermal_wall(Float64, temperature, seed, halted)
        diffuse = fly(mesh, H._TAHThermalFlight(wall, values(key)...))
        check_legs(mesh, diffuse, p, v, duration, halted) do face, ordinal, _, _, at
            emit(face, ordinal, at, normal(mesh, at, face), halted)
        end
    end
    walls(spin) = H._tah_thermal_wall(Float64, temperature, seed, spin)
    @test walls(nothing) === walls((0, 0)) !== walls(spin)
    # Each wall can have its own law.
    mesh = annulus(; shape = SHIFTED, triangularity = 0.125)
    outer = (; law = :thermal, temperature = temperature[2], seed, angular_velocity = spin[2])
    policy = H._tah_mixed_wall_policy(Float64, (; inner = :specular, outer))
    mixed = fly(mesh, H._TAHMixedFlight{Float64}(policy, values(key)...))
    check_legs(mesh, mixed, p, v, duration, (0, spin[2])) do face, ordinal, v, crossing, at
        face == 1 && return bounce(1, v, normal(mesh, crossing, face))
        return emit(face, ordinal, at, normal(mesh, at, face), spin)
    end
    @test Set(contact(event).face for event in mixed.events) == Set(1:2)
end

@testset "Thermal walls emit the flux of a Maxwellian" begin
    key = (; mass = Q(2), step = 1, population = 1, marker = 1, id = UInt64(1))
    draw(; seed = UInt64(11), face = 2, ordinal = 1, change...) =
        H._tah_thermal_lanes(0.5, seed, (; key..., change...), face, ordinal)
    # The variance T/m is 1/4. The normal energy over T is a unit exponential, the tangential
    # velocities are Gaussian, and all three are independent.
    count = 4000
    samples = [draw(; marker) for marker = 1:count]
    velocities = stack(s -> 2 * Float64[s[1], s[2]...], samples; dims = 1)
    energy, tangents = velocities[:, 1] .^ 2 / 2, velocities[:, 2:3]
    @test Float64.(last.(samples)) ≈ vec(sum(abs2, velocities; dims = 2)) / 8 rtol = 4eps()
    cumulative = -expm1.(-sort(energy))
    @test maximum(abs, cumulative - ((1:count) .- 0.5) / count) < 2 / sqrt(count)
    @test maximum(abs, sum(tangents; dims = 1)) < 4 * sqrt(count)
    @test maximum(abs, tangents' * tangents / count - I) < 4 * sqrt(2 / count)
    @test maximum(abs, (tangents .^ 2)' * (energy .- 1)) < 4 * sqrt(3 * count)
    # Every part of the key changes the draw, and equal keys repeat it.
    changes = (; step = 2, population = 2, marker = 2, id = UInt64(2), ordinal = 2, face = 1)
    others = [draw(; (name => value,)...) for (name, value) in pairs(changes)]
    @test allunique([draw(), draw(; seed = UInt64(12)), others...]) && draw() == draw()
end

@testset "Exact positions keep a rounded logical view in $T" for T in (Float32, Float64)
    mesh = annulus(T; shape = SHIFTED, triangularity = 0.125)
    phase(point; options...) = toroidal_annulus_material_phase(mesh, point; options...)
    # The section r = 3/8 at the poloidal angle of a 3-4-5 triangle and the toroidal angle of a
    # 5-12-13 triangle, which lies in the last cell.
    R = 2 + 3 // 8 * (-1 // 16 + 3 // 5 + 1 // 8 * (4 // 5)^2)
    position = Q.((R * 5 // 13, -R * 12 // 13, 1 // 8 + 3 // 8 * (1 // 8 + 3 // 2 * 4 // 5)))
    inside = phase(position)
    @test inside.position == position && inside.wall === :interior && inside.logical[1] == 1 / 8
    angles = [atan(4, 3), 2pi - atan(12, 5)] / 2pi
    @test [inside.logical[2:3]...] ≈ angles rtol = 4eps(T)
    again = phase(inside.logical; coordinates = :logical)
    @test Float64[again.position...] ≈ Float64[position...] rtol = 8eps(T)
    # The weights of the nodes around the marker give back its coordinates, across the seam too.
    stencil = toroidal_annulus_material_stencil(mesh, inside)
    @test stencil[3].nodes == (3, 1)
    for d = 1:3
        (i, j), (a, b), nodes = stencil[d].nodes, stencil[d].weights, Q.(mesh.op.coordinates[d])
        @test a + b == 1 && a >= 0 && b >= 0
        @test a * nodes[i] + b * (nodes[j] + (j < i)) == Q(inside.logical[d])
    end
    inner, outer = (nodes = (1, 2), weights = (1, 0)), (nodes = (2, 3), weights = (0, 1))
    for (face, wall, xi, axis) in ((1, :inner, zero(T), inner), (2, :outer, mesh.L[1], outer))
        edge = phase((xi, 0.3, 0.9); coordinates = :logical)
        @test edge.wall === wall && edge.logical[1] == xi
        @test abs(level(mesh, edge.position, face)) < big"1e-60"
        @test toroidal_annulus_material_stencil(mesh, edge)[1] == axis
    end
    # Just below the seam the angle rounds to one, which is the coordinate zero.
    @test phase((Q(19 // 8), -Q(10)^-40, Q(1 // 8))).logical[3] === zero(T)
    # The logical radius of a point just off the inner wall rounds to that of the wall.
    r = 1 // 4 + Q(10)^-400
    near = phase((2 + r * 15 // 16, Q(0), 1 // 8 + r // 8))
    @test near.wall === :interior && near.logical === (zero(T), zero(T), zero(T))
    # A flight starts from the exact position.
    moved = toroidal_annulus_specular_drift(mesh, inside, (0.0, 1.0, 0.0), 1 / 64)
    @test moved.position == position .+ (0, 1 // 64, 0)
end

@testset "Flights without a defined contact are refused" begin
    mesh, point, velocity = annulus(), (19 / 8, 0.0, 0.0), (1.0, 0.0, 0.0)
    fly(p, v = velocity, h = 1.0; options...) =
        toroidal_annulus_specular_drift(mesh, p, v, h; options...)
    meet((p, v), law) = H._tah_run_wall_drift(mesh, Q.(p), Q.(v), Q(1), 64, law)
    lossy(T = Float64; e = (0.5, 0.5)) = H._tah_restitution_wall(T, e)
    thermal(temperature = (1.0, 1.0), spin = 0.0; seed = 1) =
        H._tah_thermal_wall(Float64, temperature, seed, (spin, spin))
    diffuse(wall = thermal(); mass = 1) = H._TAHThermalFlight(wall, Q(mass), 1, 1, 1, UInt64(1))
    phase(point; coordinates = :logical) = toroidal_annulus_material_phase(mesh, point; coordinates)
    # The tangent of the outer wall, and a flight that crosses this wall along the line of its
    # inflection. Both have no normal velocity when they leave.
    tangent = (5 / 2, 0.0, 0.0), (0.0, 1.0, 0.0)
    inflection = Q.((8 // 5, 0, 3 // 10) .- (3, 10, 4) .// 64), (3.0, 10.0, 4.0)
    # This velocity leaves by less than its rounding error, so the turned velocity equals it.
    slow = Q.((12 // 5, 0, 3 // 10)), (-2.25 - 2eps(2.25), 0.0, 3.0 + 3eps(3.0))
    # Here the wall moves so fast that the emitted velocity is lost in the sum.
    corner, fast = ((3 / 2, 2.0, 0.0), (3.0, 4.0, 0.0)), thermal((1.0, 1.0), 2.0^60)
    hot = diffuse(thermal((1e308, 1e308)); mass = nextfloat(0.0))
    # A position and a mesh whose stored geometry was changed.
    changed, bent = ToroidalAnnulusMaterialPhase(Q.(point), (0.0, 0.0, 0.0), :interior), annulus()
    bent.r[2] += 1
    # The walls of a model, and the laws of its inner wall.
    walls(boundary; limit = 1, laws = nothing, heat = nothing, spin = nothing, e = nothing) =
        () -> H._tah_material_policy(Float64, boundary, limit, heat, nothing, spin, e, laws)
    inner(law) = walls(:mixed; laws = (; inner = law, outer = :specular))
    source = (; law = :thermal, temperature = 1.0, seed = 1)
    @test fly(point, velocity, 1 / 16; max_wall_contacts = 0).position == (39 // 16, 0, 0)
    @test walls(:specular; limit = 0)().max_wall_contacts == 0
    check_inputs(
        "flight position must be finite" =>
            () -> toroidal_annulus_contact(mesh, (NaN, 0.0, 0.0), velocity, 1.0),
        "Cartesian position must be finite" => () -> fly((NaN, 0.0, 0.0)),
        "Cartesian position must be finite" => () -> fly((Q(1 // 0), Q(0), Q(0))),
        "flight velocity must be finite" => () -> fly(point, (Inf, 0.0, 0.0)),
        "flight duration must be finite" => () -> fly(point, velocity, Inf),
        "nonnegative and survive conversion" => () -> fly(point, velocity, -1.0),
        "nonnegative and survive conversion" => () -> fly(point, velocity, big"1e-400"),
        "starts outside the closed annulus" => () -> fly((nextfloat(5 / 2), 0.0, 0.0)),
        "starts outside the closed annulus" => () -> fly((prevfloat(9 / 4), 0.0, 0.0)),
        "limit must be a nonnegative Int" => () -> fly(point; max_wall_contacts = -1),
        "contact budget exhausted" => () -> fly(point; max_wall_contacts = 3),
        "specular contact requires a strictly outward" => () -> fly(tangent...),
        "specular contact requires a strictly outward" => () -> fly(inflection...),
        "restitution requires a strictly outward" => () -> meet(tangent, lossy()),
        "thermal contact requires a strictly outward" => () -> meet(tangent, diffuse()),
        "not strictly inward at stored precision" => () -> fly(slow...),
        "stored velocity does not enter the anchor" => () -> meet(slow, lossy()),
        "does not enter its physical anchor" => () -> meet(corner, diffuse(fast)),
        "outside its materialized range" => () -> meet(corner, hot),
        "starts outside the closed Cartesian" => () -> phase((2, 0, 0); coordinates = :cartesian),
        "logical radius is outside" => () -> phase((0.3, 0.0, 0.0)),
        "logical coordinate must be finite" => () -> phase((0.1, NaN, 0.0)),
        "must be :cartesian or :logical" => () -> phase(point; coordinates = :polar),
        "differs from its Cartesian" => () -> toroidal_annulus_material_stencil(mesh, changed),
        "differs from its Cartesian" => () -> fly(changed),
        "radius cache changed" => () -> toroidal_annulus_contact(bent, point, velocity, 1.0),
        "radius cache changed" => () -> toroidal_annulus_material_phase(bent, point),
        "radius cache changed" => () -> toroidal_annulus_material_stencil(bent, changed),
        "coefficients must lie in (0, 1]" => () -> lossy(; e = (0.0, 1.0)),
        "coefficients must lie in (0, 1]" => () -> lossy(; e = (1.0, 1.5)),
        "loses its nonunit value" => () -> lossy(Float32; e = (1.0, prevfloat(1.0))),
        "wall_restitution requires (inner, outer)" => () -> lossy(; e = 1.0),
        "wall temperature must be finite and positive" => () -> thermal((1.0, 0.0)),
        "wall_temperature requires (inner, outer)" => () -> thermal(1.0),
        "wall angular velocity must be finite" => () -> thermal((1.0, 1.0), Inf),
        "angular velocity disappears" => () -> thermal((1.0, 1.0), big"1e-400"),
        "wall_angular_velocity requires (inner, outer)" =>
            () -> H._tah_thermal_wall(Float64, (1.0, 1.0), 1, 1.0),
        "require an integer wall_seed" => () -> thermal(; seed = 1.0),
        "wall seed must be nonnegative" => () -> thermal(; seed = -1),
        "particle_boundary must be :reject" => walls(:periodic),
        "contact limit must be a nonnegative Int" => walls(:specular; limit = -1),
        "angular velocity require :thermal" => walls(:specular; heat = (1.0, 1.0)),
        "angular velocity require :thermal" => walls(:specular; spin = (1.0, 1.0)),
        "wall_laws requires particle_boundary=:mixed" => walls(:specular; laws = (;)),
        "wall_restitution requires particle_boundary" => walls(:specular; e = (0.5, 0.5)),
        "named inner and outer wall faces" => walls(:mixed; laws = (; inner = :specular)),
        "requires :specular or a restitution or thermal law" => inner(:thermal),
        "only the parameters of its selected law" => inner((; law = :restitution)),
        "only the parameters of its selected law" => inner((; source..., coefficient = 1.0)),
        "wall temperature must be real" => inner((; source..., temperature = "1")),
        "wall angular velocity must be real" => inner((; source..., angular_velocity = "1")),
    )
end
