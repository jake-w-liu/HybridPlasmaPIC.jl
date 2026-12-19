module ToroidalSolidModelTests
using Test
using HybridPlasmaPIC
const Q = Rational{BigInt}

# Truncation errors quoted below come from independent Float64 ports of each discretization.
# Contact errors come from an exact rational port compared with 60-digit Cartesian flights.

disk(counts, T = Float64) = ToroidalSolidGrid(counts; R0 = 3, a = 1, T)
centroid(t, nodes) = map(+, (t.meridian[i] for i in nodes)...) ./ 3
moment(t, values, d) =
    Float64(sum(centroid(t, nodes)[d] * v for (nodes, v) in zip(t.triangles, values)))
# Triangle fluxes of the current-free field Bphi = 1/R.
vacuum_flux(mesh) = toroidal_solid_hall_fields(ToroidalSolidHall(mesh)).toroidal_flux_weights
function triangle_volume(t, nodes)
    (x1, z1), (x2, z2), (x3, z3) = (t.meridian[i] for i in nodes)
    area = ((x2 - x1) * (z3 - z1) - (z2 - z1) * (x3 - x1)) / 2
    return 2pi * Float64(area * (3 + centroid(t, nodes)[1]))
end

# Velocities are multiplied by scale. Every marker starts at toroidal turn zero.
function markers(chart, velocity; q = 1, m = 1, weight = 1, scale = 1)
    p = ParticleSet{3,Float64}(length(chart); q, m)
    for i in eachindex(chart)
        p.x[1][i], p.x[2][i] = chart[i]
        p.x[3][i] = 0
        for d = 1:3
            p.v[d][i] = scale * velocity[i][d]
        end
    end
    p.weight .= weight
    return p
end

plain(x) = x
plain(x::Union{Tuple,NamedTuple,AbstractVector}) = map(plain, x)
plain(p::ParticleSet) = (p.x, p.v, p.weight, p.id, p.tag)
state(st::ToroidalSolidElectrostaticPIC) = (st.owners, st.potential)
state(st::ToroidalSolidHall) = toroidal_solid_hall_fields(st)
state(st::ToroidalSolidHybridPIC) = toroidal_solid_hybrid_snapshot(st)
report(st) = toroidal_solid_diagnostics(st)
observe(st) = deepcopy(plain((report(st), state(st))))

function check_rejection(st, h)
    before = observe(st)
    @test_throws ArgumentError step!(st, h)
    @test isequal(observe(st), before)
end

# Final state and total energy change after equal steps over a time span.
function drift(fresh, energy, span, steps)
    st = fresh()
    before = energy(report(st))
    foreach(_ -> step!(st, span / steps), 1:steps)
    return st, Float64(energy(report(st)) - before)
end

# Both formats must restore the saved state and repeat the next step bit for bit.
function check_restart(st, fresh, h)
    mktempdir() do directory
        raw, archive = joinpath(directory, "torus.bin"), joinpath(directory, "torus.run")
        save_checkpoint(raw, st)
        archive_run(archive, st)
        saved = observe(st)
        step!(st, h)
        future = observe(st)
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            other = fresh()
            restore!(other, path)
            @test isequal(observe(other), saved)
            step!(other, h)
            @test isequal(observe(other), future)
        end
    end
end

@testset "Meridian volume, loading and charge moments" begin
    for T in (Float32, Float64)
        mesh = disk((2, 8), T)
        t = toroidal_solid_topology(mesh)
        # Pappus: an octagon of area 4*sin(pi/4) centred on R0. Only the directions and 2pi round.
        @test isapprox(Float64(sum(t.volume)), 24pi * sinpi(1 / 4); rtol = 4eps(T))
        p = ParticleSet{3,T}(2 * (length(t.triangles) + 1); q = 2, m = 1)
        load_toroidal_solid_cold!(p, mesh; number_density = 3, toroidal_samples = 2)
        charge = toroidal_solid_charge(mesh, p)
        # Barycentric weights reproduce constants and linear functions exactly.
        @test sum(charge) == 2 * sum(Q, p.weight)
        for d = 1:2
            @test sum(c * x[d] for (c, x) in zip(charge, t.meridian)) ==
                  2 * sum(Q(w) * Q(x) for (w, x) in zip(p.weight, p.x[d]))
        end
        # Rounded weights and points move a nodal charge by 0.9 eps in the port.
        @test all(i -> abs(charge[i] / (6 * t.volume[i]) - 1) <= 4Q(eps(T)), eachindex(charge))
        nodal = [1 + 2x - z for (x, z) in t.meridian]
        @test toroidal_solid_gather(mesh, nodal, (T(1 / 8), T(-1 / 4), T(1 / 2))) == 3 // 2
        # Radius 0.95 at 22.5 degrees lies between the apothem 0.92 and the circle.
        outside = (T(0.95 * cospi(1 / 8)), T(0.95 * sinpi(1 / 8)), zero(T))
        @test_throws ArgumentError toroidal_solid_gather(mesh, nodal, outside)
    end
end

# phi = 1 - x^2 - z^2 solves -div(grad(phi)) = 4 + 2x/R and vanishes at the wall vertices.
function manufactured(mesh)
    t = toroidal_solid_topology(mesh)
    charge = [(4 + 2x[1] / (3 + x[1])) * v for (x, v) in zip(t.meridian, t.volume)]
    potential = zeros(length(charge))
    receipt = toroidal_solid_poisson!(potential, mesh, charge)
    defect = maximum(i -> abs(potential[i] - Float64(1 - sum(abs2, t.meridian[i]))), t.free)
    return (; t, potential, defect, deficit = 1 - Float64(receipt.energy) / (6 * pi^2))
end

@testset "Poisson convergence and imported numbering" begin
    coarse, fine = manufactured(disk((3, 12))), manufactured(disk((6, 24)))
    # Port: nodal errors 0.04285 and 0.01068, energy deficits 0.1244 and 0.0326 from 6*pi^2.
    @test fine.defect < 0.011 && log2(coarse.defect / fine.defect) > 1.9
    @test 0 < fine.deficit < 0.033 && log2(coarse.deficit / fine.deficit) > 1.9
    # Reversed numbering and clockwise triangles describe the same torus.
    n = length(coarse.t.meridian)
    vertices = reverse([(Float64(3 + x), Float64(z)) for (x, z) in coarse.t.meridian])
    triangles = [(n + 1 - a, n + 1 - c, n + 1 - b) for (a, b, c) in coarse.t.triangles]
    imported = manufactured(ToroidalSolidGrid(vertices, triangles; R0 = 3))
    original = n + 1 .- imported.t.input_vertex
    # The residual gate times the inverse stiffness norm is 1.92*sqrt(eps) for each solve.
    @test maximum(abs, imported.potential - coarse.potential[original]) <= 4 * sqrt(eps())
end

# Meridian [2,4] x [-1,1]. Facets in order: bottom, lower outer, upper outer, top, inner.
const BOX = ToroidalSolidGrid(
    [(2, -1), (4, -1), (4, 0), (4, 1), (2, 1), (3, 0), (2.5, 0.25)],
    [(6, 1, 2), (6, 2, 3), (6, 3, 4), (6, 4, 5), (6, 5, 7), (5, 1, 7), (1, 6, 7)];
    R0 = 3,
)

# Straight Cartesian legs in 256-bit arithmetic between walls nr*R + nz*Z <= B. A contact keeps
# ep of the poloidal and et of the toroidal tangent and returns en of the normal speed.
function reference_flight(mesh, (x0, z), (vr, vt, vz), h, (en, ep, et))
    t = toroidal_solid_topology(mesh)
    corners = [map(BigFloat, (3 + t.meridian[i][1], t.meridian[i][2])) for i in t.wall]
    walls = map(corners, circshift(corners, -1)) do (r1, z1), (r2, z2)
        nr, nz = (z2 - z1, r1 - r2) ./ hypot(r2 - r1, z2 - z1)
        (nr, nz, nr * r1 + nz * z1)
    end
    R, z, vr, vt, vz, h = big.((3 + x0, z, vr, vt, vz, h))
    angle, heat, hits = big(0.0), big(0.0), NTuple{5,BigFloat}[]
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
        push!(hits, (R - 3, z, vr, vz, vt))
        h -= time
        nr, nz, _ = walls[face]
        normal, before = nr * vr + nz * vz, vr^2 + vt^2 + vz^2
        vr, vz = ep * vr - (ep + en) * normal * nr, ep * vz - (ep + en) * normal * nz
        vt *= et
        heat += (before - vr^2 - vt^2 - vz^2) / 2
    end
end

const CHART = [(0.25, -0.125), (-0.5, 0.25), (0.125, 0.5), (-0.375, -0.5)]
const VELOCITY = [(1.25, 0.5, 0.75), (-1.0, 0.75, -0.5), (0.5, -1.0, 1.5), (-0.75, 0.25, 1.0)]
const SPIN = [Q(3 + c[1]) * Q(v[2]) for (c, v) in zip(CHART, VELOCITY)]
# Self-field kicks from this weight stay far below eps. Each flight lasts two time units.
const LIGHT = 2.0^-60
flights(mesh, law = (1, 1, 1)) =
    [reference_flight(mesh, c, v, 2.0, law) for (c, v) in zip(CHART, VELOCITY)]
function ballistic(mesh, chart = CHART, velocity = VELOCITY; kwargs...)
    ions = markers(chart, velocity; weight = LIGHT)
    return init!(ToroidalSolidElectrostaticPIC(mesh, [ions]; kwargs...))
end

@testset "Reflected orbits against Cartesian flights" begin
    for (mesh, law) in ((disk((2, 8)), (1, 1, 1)), (BOX, (1, 1, 1)), (BOX, (0.75, 0.5, 0.25)))
        coefficients = (:normal_restitution, :poloidal_restitution, :toroidal_restitution)
        fresh() = ballistic(mesh; particle_boundary = :specular, NamedTuple{coefficients}(law)...)
        st, expected = fresh(), flights(mesh, law)
        step!(st, 2.0)
        p, d = only(st.owners), report(st)
        for (i, f) in enumerate(expected)
            # Each leg rounds the velocity, the position and the turn. The turn alone rotates
            # the Cartesian velocity by up to pi*eps/2. Port maximum: 4.6 eps over three legs.
            tolerance = 4eps() * (1 + length(f.hits))
            (vr, vt, vz), (s, c) = f.velocity, sincos(f.angle)
            reference = (f.R - 3, f.z, vr * c - vt * s, vr * s + vt * c, vz)
            stored = (p.x[1][i], p.x[2][i], p.v[1][i], p.v[2][i], p.v[3][i])
            @test all(abs.(stored .- reference) .<= tolerance)
            turn = p.x[3][i] - f.angle / (2 * big(pi))
            @test abs(turn - round(turn)) <= tolerance
        end
        @test d.wall_contacts == sum(f -> length(f.hits), expected) >= 4
        kept = [Q(law[3])^length(f.hits) for f in expected]
        @test d.angular_momentum == Q(LIGHT) * sum(kept .* SPIN)
        if law != (1, 1, 1)
            heat = sum(row -> sum(row.heat_components), d.restitution.cumulative)
            # Port: 0.02 eps. Each contact contributes a few roundings of its velocity.
            @test isapprox(heat, LIGHT * sum(f -> f.heat, expected); rtol = 8eps())
            check_restart(st, fresh, 0.5)
        end
    end
    check_rejection(ballistic(BOX), 2.0)
    # R = 4 and Z = 1 are reached together at t = 2, where no unique normal exists.
    corner = ballistic(BOX, [(0.0, 0.0)], [(0.5, 0.0, 0.5)]; particle_boundary = :specular)
    check_rejection(corner, 4.0)
end

@testset "Collected charge, momentum and energy" begin
    chart, velocity = [CHART; (0.125, 0.125)], [VELOCITY; (0.0, 0.0, 0.0)]
    st = ballistic(BOX, chart, velocity; particle_boundary = :absorbing)
    step!(st, 2.0)
    d = report(st)
    a, absorbed = d.absorption, d.last_report.absorbed
    @test only(st.owners).id == [5] && d.charge == Q(LIGHT)
    @test [hit.slot for hit in absorbed] == 1:4
    for (hit, f) in zip(absorbed, flights(BOX))
        @test all(abs.((hit.meridian..., hit.velocity...) .- first(f.hits)) .<= 8eps())
    end
    # Wall deposits are linear along a facet, so they keep the charge and its first moments.
    wall = toroidal_solid_topology(BOX).meridian[(end-4):end]
    @test sum(a.surface_charge) == 4Q(LIGHT)
    for k = 1:2
        @test sum(c * x[k] for (c, x) in zip(a.surface_charge, wall)) ==
              Q(LIGHT) * sum(hit -> hit.meridian[k], absorbed)
    end
    @test a.axial_angular_impulse == Q(LIGHT) * sum(SPIN)
    energy = LIGHT * sum(v -> sum(abs2, v), VELOCITY) / 2
    @test isapprox(a.collected_kinetic_energy, energy; rtol = 8eps())
end

@testset "Thermal emission and mixed walls" begin
    temperature, m, n = 1 / 64, 2, 256
    p = markers([(-0.5 + i / n, 0.5) for i = 1:n], fill((0.0, 0.0, 8.0), n); q = 0, m)
    wall = (wall_temperature = temperature, wall_seed = 3)
    st = init!(ToroidalSolidElectrostaticPIC(BOX, [p]; particle_boundary = :thermal, wall...))
    step!(st, 1 / 8)
    d = report(st)
    samples = [c.sample for c in d.thermal_wall.contacts]
    @test length(samples) == n && p.v[3] == [-s[1] for s in samples]
    # The flux-weighted normal energy is exponential with mean T. Each tangential energy has
    # mean T/2 and deviation T/sqrt(2). Allow five standard errors.
    mean_energy(k) = sum(s -> m * s[k]^2 / 2, samples) / (n * temperature)
    @test abs(mean_energy(1) - 1) < 5 / sqrt(n)
    @test all(k -> abs(mean_energy(k) - 1 / 2) < 5 / sqrt(2n), 2:3)
    heat = sum(row -> sum(row.heat_components), d.thermal_wall.cumulative)
    @test isapprox(d.initial_energy - d.kinetic_energy, heat; rtol = 8eps())

    # Only the first marker meets the collecting outer wall first. The others re-emit.
    mask = (false, true, true, false, false)
    fresh() = ballistic(BOX; particle_boundary = :absorbing, absorbing_facets = mask, wall...)
    st = fresh()
    step!(st, 2.0)
    d = report(st)
    @test first(d.last_report.absorbed).slot == 1 && length(d.thermal_wall.contacts) >= 3
    check_restart(st, fresh, 0.25)
end

@testset "Electrostatic energy and conserved totals" begin
    mesh = disk((2, 8))
    t = toroidal_solid_topology(mesh)
    points(cells) = [map(Float64, centroid(t, t.triangles[k])) for k in cells]
    function fresh()
        velocity = [(1, 4, -1), (-2, 2, 1), (0, -2, 2), (-1, 8, 1)]
        ions = markers(points((2, 6, 9, 23)), velocity; weight = [4, 3, 2, 5], scale = 1 / 32)
        velocity = [(1, 6, 0), (2, -4, -2)]
        species = (q = -1, m = 1 / 4, weight = [2, 4], scale = 1 / 32)
        electrons = markers(points((15, 20)), velocity; species...)
        return init!(ToroidalSolidElectrostaticPIC(mesh, [ions, electrons]))
    end
    energy(d) = d.kinetic_energy + d.electrostatic_energy
    (_, coarse), (st, fine) = drift(fresh, energy, 1 / 2, 4), drift(fresh, energy, 1 / 2, 8)
    # Markers stay in their triangles, where the P1 force is the exact gradient of the field
    # energy. Only the second-order splitting error is left: the port gives 3.998.
    @test 3.9 < coarse / fine < 4.1
    opening, d = report(fresh()), report(st)
    @test d.charge == 8 && d.angular_momentum == opening.angular_momentum
    check_rejection(st, 64.0)
end

@testset "Rotating equilibrium load" begin
    mesh = disk((2, 6))
    laws = (
        (q = 1, m = 1, temperature = 0.3, reference_density = 1, angular_velocity = 0.1),
        (q = -1, m = 0.1, temperature = 0.2, reference_density = 1, angular_velocity = 0),
    )
    seed = toroidal_solid_rotating_equilibrium(mesh, laws)
    t = toroidal_solid_topology(mesh)
    for (p, law) in zip(seed.species, laws), (k, nodes) in enumerate(t.triangles)
        rows = (27k-26):27k
        R, w = 3 + p.x[1][27k], p.weight[rows]
        phi = toroidal_solid_gather(mesh, seed.potential, ntuple(d -> p.x[d][27k], 3))
        exponent = law.m * law.angular_velocity^2 * (R^2 - 9) / 2 - law.q * phi
        number = triangle_volume(t, nodes) * exp(Float64(exponent / law.temperature))
        # A few roundings enter each weight and velocity, and 27 terms enter each sum.
        @test isapprox(sum(w), number; rtol = 64eps())
        # The single toroidal sample is at half a turn, where vx = -vr and vy = -vphi.
        mean(v) = sum(w .* v) / sum(w)
        thermal = law.temperature / law.m
        for (d, bulk) in enumerate((0, -law.angular_velocity * R, 0))
            @test abs(mean(p.v[d][rows]) - bulk) <= 64eps() * sqrt(thermal)
            @test isapprox(mean((p.v[d][rows] .- bulk) .^ 2), thermal; rtol = 64eps())
        end
    end
    @test seed.field.residual <= sqrt(eps()) * maximum(abs, seed.charge[t.free])
end

@testset "Hall harmonic, drives, transport and energy order" begin
    mesh = disk((2, 8))
    flux = 2 .* vacuum_flux(mesh)
    st = ToroidalSolidHall(mesh; toroidal_flux = flux, resistivity = 1 / 8)
    # Bphi = 2/R carries no current. Port: the octagon misses 0.102 of its circular energy.
    @test 0 < 1 - Float64(report(st).magnetic_energy) / (8 * pi^2 * (3 - sqrt(8))) < 0.11
    step!(st, 1 / 2)
    fields = toroidal_solid_hall_fields(st)
    @test fields.toroidal_flux == flux && all(iszero, fields.poloidal_flux)

    mesh = disk((3, 12))
    t = toroidal_solid_topology(mesh)
    psi = [1 - sum(abs2, x) for x in t.meridian]
    # A large elementary charge removes J x B. With Omega = Z and 1/n = 1 + x/2 the flux per
    # area grows as dpsi/dR = -2x from rotation and as z from the pressure drive.
    st = ToroidalSolidHall(
        mesh;
        poloidal_flux = psi,
        electron_density = [1 / (1 + centroid(t, nodes)[1] / 2) for nodes in t.triangles],
        elementary_charge = 2.0^40,
        angular_velocity = last.(t.meridian),
        electron_pressure = 2^40 .* psi,
    )
    # Integral of |grad(psi)|^2 / (2R^2) over the torus. Port deficit 0.0366.
    continuous = 8 * pi^2 * (18 - 19 * sqrt(8) / 3)
    @test isapprox(Float64(report(st).magnetic_energy), continuous; rtol = 0.04)
    h = 2.0^-10
    step!(st, h)
    flux = toroidal_solid_hall_fields(st).toroidal_flux
    @test iszero(sum(flux))
    # Port errors 0.041 and 0.100 on this mesh.
    @test isapprox(moment(t, flux, 1) / h, -pi / 2; rtol = 0.05)
    @test isapprox(moment(t, flux, 2) / h, pi / 4; rtol = 0.11)

    # Adaptive quadrature of the continuous Hall circulation for psi = (1 - r^2)^3 gives the
    # reference. Port error 0.055.
    mesh = disk((4, 16))
    t = toroidal_solid_topology(mesh)
    st = ToroidalSolidHall(mesh; poloidal_flux = [(1 - sum(abs2, x))^3 for x in t.meridian])
    step!(st, h)
    flux = toroidal_solid_hall_fields(st).toroidal_flux
    @test isapprox(moment(t, flux, 2) / h, 0.0733213983; rtol = 0.06)

    mesh = disk((2, 6))
    shape = vacuum_flux(mesh)
    fresh() = ToroidalSolidHall(
        mesh;
        poloidal_flux = [1 - sum(abs2, x) for x in toroidal_solid_topology(mesh).meridian],
        toroidal_flux = shape .* [1 + (k - 1) / 36 for k in eachindex(shape)],
    )
    energy(d) = d.magnetic_energy
    (st, coarse), (_, fine) = drift(fresh, energy, 1 / 8, 2), drift(fresh, energy, 1 / 8, 4)
    # The Hall term does no work, so only the RK4 drift is left. Port ratio 26.9.
    @test 16 < coarse / fine < 40
    check_rejection(st, 1e300)
    check_restart(st, fresh, 1 / 32)
end

# One decay of psi = 1 - r^2 and R*Bphi = 4Z with unit resistivity. The large elementary charge
# removes J x B.
function resistive_decay(counts, steps)
    mesh = disk(counts)
    t = toroidal_solid_topology(mesh)
    height = [centroid(t, nodes)[2] for nodes in t.triangles]
    st = ToroidalSolidHall(
        mesh;
        poloidal_flux = [1 - sum(abs2, x) for x in t.meridian],
        toroidal_flux = 4 .* Float64.(height) .* vacuum_flux(mesh),
        elementary_charge = 2.0^40,
        resistivity = 1,
    )
    observed() = (
        Float64(report(st).magnetic_energy),
        moment(t, toroidal_solid_hall_fields(st).toroidal_flux, 2),
    )
    flux = sum(toroidal_solid_hall_fields(st).toroidal_flux)
    before = observed()
    foreach(_ -> step!(st, 1 / 32 / steps), 1:steps)
    @test sum(toroidal_solid_hall_fields(st).toroidal_flux) == flux
    return observed() ./ before
end

@testset "Resistive decay, Hall drift and an imported Hall restart" begin
    # A polynomial Galerkin solution on the unit disk, converged to nine digits, gives the
    # remaining energy and first Z moment at t = 1/32. Port errors: 0.0294 and 0.00764, then
    # 0.0116 and 0.00236.
    exact = (0.752887210, 0.891547600)
    coarse, fine = map(((2, 8), (3, 12)), (2, 8)) do counts, steps
        abs.(resistive_decay(counts, steps) .- exact)
    end
    @test all(fine .<= (0.012, 0.0025))
    @test all(log.(coarse ./ fine) ./ log(3 / 2) .> 2)

    # A toroidal field F = R*Bphi drifts along Z by dF/dt = 2F*dF/dZ/R^2. For
    # F = 1 + (1 - r^2)^3/2 quadrature gives the rate of the Z moment. Port errors: 0.241, 0.0945.
    defects = map(((2, 8), (3, 12))) do counts
        mesh = disk(counts)
        t = toroidal_solid_topology(mesh)
        bump = [Float64(1 - sum(abs2, centroid(t, nodes)))^3 for nodes in t.triangles]
        before = (1 .+ bump ./ 2) .* vacuum_flux(mesh)
        st = ToroidalSolidHall(mesh; toroidal_flux = before)
        step!(st, 2.0^-10)
        fields = toroidal_solid_hall_fields(st)
        @test all(iszero, fields.poloidal_flux)
        change = moment(t, fields.toroidal_flux, 2) - moment(t, before, 2)
        return abs(change * 2^10 / -0.0355107208 - 1)
    end
    @test defects[2] < 0.1 && log(defects[1] / defects[2]) / log(3 / 2) > 2

    shape = vacuum_flux(BOX)
    fresh() = ToroidalSolidHall(
        BOX;
        poloidal_flux = [(1 - x^2) * (1 - z^2) for (x, z) in toroidal_solid_topology(BOX).meridian],
        toroidal_flux = shape .* [1 + k / 8 for k in eachindex(shape)],
        resistivity = 1 / 8,
    )
    boxed = fresh()
    step!(boxed, 1 / 32)
    check_restart(boxed, fresh, 1 / 64)
end

@testset "Hybrid orbit, energy order and canonical momentum" begin
    mesh = disk((1, 4))
    shape = vacuum_flux(mesh)
    function orbit_defects(steps)
        ion = markers([(0.25, 0.1)], [(0.25, 0.5, 0.125)]; m = 1 / 2, weight = 1e-18)
        field = (toroidal_flux = 3 .* shape, background_charge_density = 1)
        st = ToroidalSolidHybridPIC(mesh, ion; field...)
        foreach(_ -> step!(st, 2 / steps), 1:steps)
        p = only(toroidal_solid_hybrid_snapshot(st).ions)
        vx, vy, vz = first.(p.v)
        # Bphi = 3/R conserves the speed and the axial momentum vz - (q/m)*3*log(R).
        pz = vz - 0.125 - 6 * log((3 + p.x[1][1]) / 3.25)
        return [vx^2 + vy^2 + vz^2 - 0.328125, pz]
    end
    coarse, fine = orbit_defects(8), orbit_defects(16)
    # Port: -7.36e-5 and -5.20e-6, with ratios 31.3 and 20.3.
    @test all(abs.(coarse) .< 1e-4) && all(16 .< coarse ./ fine .< 40)

    mesh = disk((2, 6))
    shape = vacuum_flux(mesh)
    t = toroidal_solid_topology(mesh)
    chart = [map(Float64, centroid(t, nodes)) for nodes in t.triangles]
    velocity = [(k % 3 == 0 ? 2 : -1, iseven(k) ? 4 : -4, k % 4 < 2 ? 2 : -2) for k = 0:17]
    weight = [triangle_volume(t, nodes) for nodes in t.triangles]
    fresh() = ToroidalSolidHybridPIC(
        mesh,
        markers(chart, velocity; weight, scale = 1 / 32);
        poloidal_flux = [(1 - sum(abs2, x)) / 4 for x in t.meridian],
        toroidal_flux = 1.5 .* shape,
    )
    energy(d) = d.magnetic_energy + d.ion_kinetic_energy
    (_, coarse), (st, fine) = drift(fresh, energy, 1 / 8, 1), drift(fresh, energy, 1 / 8, 2)
    # Port ratio 20.9.
    @test 16 < coarse / fine < 40
    s = toroidal_solid_hybrid_snapshot(st)
    p = only(s.ions)
    for i in eachindex(p.weight)
        # m*R*vphi + q*psi from the published velocity and flux, with a few roundings.
        sine, cosine = sincospi(2 * p.x[3][i])
        psi = toroidal_solid_gather(mesh, s.poloidal_flux, ntuple(d -> p.x[d][i], 3))
        momentum = (3 + p.x[1][i]) * (cosine * p.v[2][i] - sine * p.v[1][i]) + psi
        @test abs(momentum - only(s.canonical_momentum)[i]) <= 8eps()
    end
    check_rejection(st, 64.0)
    check_restart(st, fresh, 1 / 32)
end

@testset "Orbit across triangles with jumping poloidal fields" begin
    # psi = 1 - r^2 and Bphi = 3/R stay fixed because the background charge removes J x B.
    # The ion crosses several triangles, and the P1 gradient of psi jumps at each edge.
    # The closing (X, Z, vR, vZ) comes from a Cartesian RK4 orbit with 20000 steps.
    exact = (-0.17280584, 0.55624141, -0.83892178, -0.47441545)
    coarse, fine = map(((2, 8), (3, 12))) do counts
        mesh = disk(counts)
        st = ToroidalSolidHybridPIC(
            mesh,
            markers([(0.5, 0.1)], [(0.0, 0.25, 1.0)]; m = 1 / 2, weight = 1e-18);
            poloidal_flux = [1 - sum(abs2, x) for x in toroidal_solid_topology(mesh).meridian],
            toroidal_flux = 3 .* vacuum_flux(mesh),
            background_charge_density = 2.0^40,
        )
        foreach(_ -> step!(st, 1 / 16), 1:16)
        p = only(toroidal_solid_hybrid_snapshot(st).ions)
        sine, cosine = sincospi(2 * p.x[3][1])
        vr = cosine * p.v[1][1] + sine * p.v[2][1]
        found = (p.x[1][1], p.x[2][1], vr, p.v[3][1])
        return hypot((found .- exact)[1:2]...), hypot((found .- exact)[3:4]...)
    end
    # Port errors: 0.0407 and 0.0926, then 0.0113 and 0.0313.
    @test all(fine .< (0.012, 0.033)) && all(log.(coarse ./ fine) ./ log(3 / 2) .> 2)
end

@testset "Coupled compressional wave with Hall drift" begin
    # A small dipole F = R*Bphi = 3*(1 + a*z*(3 - r^2)/2) crosses a cold uniform plasma. A
    # Zernike Galerkin solution of the linear continuous equations gives its remaining
    # amplitude, and the X dipole made by Hall drift alone, at t = 1/2.
    exact = (0.485, 0.2235)
    amplitude = 2.0^-20
    coarse, fine = map(((2, 8), (3, 12)), (2, 4)) do counts, steps
        mesh = disk(counts)
        t = toroidal_solid_topology(mesh)
        chart = map(t.triangles) do nodes
            # One marker at the volume centroid gives every vertex the same density.
            radius = [3 + t.meridian[i][1] for i in nodes]
            share = (sum(radius) .+ radius) ./ (4 * sum(radius))
            ntuple(d -> Float64(sum(share[k] * t.meridian[nodes[k]][d] for k = 1:3)), 2)
        end
        weight = [triangle_volume(t, nodes) for nodes in t.triangles]
        rest = fill((0.0, 0.0, 0.0), length(chart))
        center = [map(Float64, centroid(t, nodes)) for nodes in t.triangles]
        dipole = [z * (3 - x^2 - z^2) / 2 for (x, z) in center]
        shape = vacuum_flux(mesh)
        st = ToroidalSolidHybridPIC(
            mesh,
            markers(chart, rest; q = 4, weight);
            toroidal_flux = 3 .* (1 .+ amplitude .* dipole) .* shape,
        )
        foreach(_ -> step!(st, 1 / 2 / steps), 1:steps)
        flux = toroidal_solid_hybrid_snapshot(st).toroidal_flux
        wave = (flux ./ 3 .- shape) ./ amplitude
        remaining = sum(wave .* dipole) / sum(dipole .^ 2 .* shape)
        turned = sum(wave .* first.(center)) / sum(dipole .* last.(center) .* shape)
        return abs.((remaining, turned) .- exact)
    end
    # Port errors: 0.0963 and 0.0392, then 0.0422 and 0.0094.
    @test all(fine .< (0.044, 0.011)) && all(log.(coarse ./ fine) ./ log(3 / 2) .> 1.9)
end
end
