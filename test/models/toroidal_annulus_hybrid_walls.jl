# Ions between the walls of the toroidal annulus. The fields act in two half steps, and between
# them the ions fly freely from contact to contact. test/models/toroidal_annulus_walls.jl checks
# single flights and the wall laws in general positions.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# The highest points of both walls lie above each other in this section, at R = 3.
const SHAPE = (;
    elongation = 1.5,
    Z0 = 0.5,
    vertical_shift = 0.25,
    radial_shift = -0.25,
    triangularity = 0.25,
)
const TOPS = ([3, 0, 11 // 8], [3, 0, 9 // 4])
const SPEED = 7 / 8

# Four ions of the second population fly up or down to a highest point. The first and the last
# one arrive in the middle of the first step, the other two in the middle of the second step.
const CONTACTS = (
    (; marker = 1, face = 1, step = 1),
    (; marker = 2, face = 1, step = 2),
    (; marker = 29, face = 2, step = 2),
    (; marker = 30, face = 2, step = 1),
)

function plasma(h; field = 0.0, pressure = 0.0, tracers = false, options...)
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 3.0, r_inner = 0.5, r_outer = 1.0, SHAPE...)
    ions = [ParticleSet{3,Float64}(30; q = k, m = 2k - 1) for k = 1:2]
    for (k, p) in enumerate(ions)
        load_toroidal_annulus_cold!(p, mesh; number_density = 1 / k)
        p.id .= 100k .+ (1:30)
    end
    p = ions[2]
    if tracers
        p.weight .= 0
        foreach(c -> p.v[c] .= cos.((c + 2) .* (1:30)) ./ 8, 1:3)
    end
    for (; marker, face, step) in CONTACTS
        # The height changes by 7/4 of the radius, so this distance takes the time (step - 1/2)*h.
        distance = (step - 1 / 2) * h / 2
        place = (face == 1 ? distance : 0.5 - distance, 0.25, 0.0)
        foreach(d -> p.x[d][marker] = place[d], 1:3)
        foreach(d -> p.v[d][marker] = d < 3 ? 0.0 : (face == 1 ? -SPEED : SPEED), 1:3)
    end
    rings = H._tah_ring_geometry(mesh)
    frames = H._tah_node_frames(mesh, rings)
    beta0 = ntuple(3) do c
        return map(CartesianIndices(mesh.n)) do node
            return Float64(rings[node[1], node[2]].J * frames[node].dual[c][3] * Q(field))
        end
    end
    pe0 = [pressure * (1 + mesh.r[i] / 4) for i = 1:3, j = 1:5, k = 1:3]
    bath = (; number_density = 0.5, heat_capacity = 4.0, initial_temperature = 2 * pressure)
    reservoirs = (; pressure_reservoir = (bath, fill(pressure, 5, 3)), div_atol = 1.0)
    st = ToroidalAnnulusHybridPIC(mesh, ions; beta0, pe0, reservoirs..., options...)
    return init!(st, ions), ions
end

const HOT = (; temperature = 1 / 16, seed = UInt64(7), omega = 1 / 8)
const COLD = (; temperature = 1 / 32, seed = UInt64(7), omega = -1 / 4)
const MIXED = (;
    particle_boundary = :mixed,
    wall_laws = (
        inner = (law = :restitution, coefficient = 0.5),
        outer = (law = :thermal, temperature = 1 / 32, seed = 7, angular_velocity = -1 / 4),
    ),
)
const LAWS = (
    ("Specular", (; particle_boundary = :specular), ((; e = 1), (; e = 1))),
    (
        "Passive",
        (; particle_boundary = :restitution, wall_restitution = (0.5, 0.75)),
        ((; e = 1 // 2), (; e = 3 // 4)),
    ),
    (
        "Rotating thermal",
        (;
            particle_boundary = :thermal,
            wall_temperature = (1 / 16, 1 / 32),
            wall_seed = 7,
            wall_angular_velocity = (1 / 8, -1 / 4),
        ),
        (HOT, COLD),
    ),
    ("Mixed", MIXED, ((; e = 1 // 2), COLD)),
)

# An ion meets a highest point head-on. Return its velocity after the contact, and the heat and
# the work that it takes from the wall per mass.
function reflect(wall, ions, (; marker, face, step))
    s, inward = Q(SPEED), face == 1 ? 1 : -1
    haskey(wall, :e) && return [0, 0, inward * wall.e * s], (wall.e^2 - 1) * s^2 / 2, Q(0)
    key = (; mass = Q(3), step, population = 2, marker, id = ions[2].id[marker])
    normal, (toroidal, poloidal), energy =
        H._tah_thermal_lanes(wall.temperature, wall.seed, key, face, 1)
    # The wall moves with this speed along y. It drags the ion and works on it.
    speed = 3 * Q(wall.omega)
    along = Q(Float64(toroidal + speed))
    v = [inward * poloidal, along, inward * normal]
    return v, energy - (s^2 + speed^2) / 2, speed * along
end

@testset "$name walls book momentum and energy" for (name, options, walls) in LAWS
    h = 1 / 4
    st, ions = plasma(h; options...)
    p = ions[2]
    Base.@trace_compile step!(st, ions, h)
    first_wall = toroidal_annulus_diagnostics(st, ions).material.last_wall
    Base.@trace_compile step!(st, ions, h)
    d = Base.@trace_compile toroidal_annulus_diagnostics(st, ions)
    (; phases, last_wall, cumulative_wall, wall_heat, charge_before_density_rounding) = d.material
    heats = works = Q(0)
    for contact in CONTACTS
        (; marker, face, step) = contact
        v, heat, work = reflect(walls[face], ions, contact)
        mass = 3 * Q(p.weight[marker])
        @test [Q(p.v[c][marker]) for c = 1:3] == v
        # Without fields the ion moves on along a straight line.
        @test [phases[2][marker].position...] == TOPS[face] + Q((2.5 - step) * h) * v
        wall = step == 1 ? first_wall : last_wall
        @test wall.count[face] == 1
        arrival = Q[0, 0, face == 1 ? -SPEED : SPEED]
        @test [wall.impulse[face]...] == mass * (arrival - v)
        haskey(wall, :heat) && @test wall.heat[face] == mass * heat
        haskey(wall, :mechanical) && @test wall.mechanical[face] == mass * work
        @test abs(wall.rounding[face]) < 1e-16
        heats += mass * heat
        works += mass * work
    end
    @test cumulative_wall.count == (2, 2)
    @test cumulative_wall.impulse == map(.+, first_wall.impulse, last_wall.impulse)
    @test wall_heat == -heats
    @test d.energy.total - d.initial_energy == heats + works + sum(cumulative_wall.rounding)
    @test d.accounting_defect == 0
    @test charge_before_density_rounding == sum(d.charge)
end

@testset "The ions fly between two half turns about the field" begin
    h = 1 / 4
    st, ions = plasma(h; field = 2.0, tracers = true, MIXED...)
    p = ions[2]
    places() = stack(phase -> Float64[phase.position...], st.material.history.phases[2])
    start, v = places(), stack(p.v; dims = 1)
    Base.@trace_compile step!(st, ions, h)
    # The charge 2 and the mass 3 turn vx + i*vy by the angle -4/3 in unit time.
    z = -4im / 3 * h / 2
    turn = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24
    flying = turn * (v[1, :] + im * v[2, :])
    turned = turn * flying
    free = 2:29
    moved = start + h * [real(flying)'; imag(flying)'; v[3, :]']
    @test places()[:, free] ≈ moved[:, free] rtol = 1e-14
    after = [real(turned)'; imag(turned)'; v[3, :]']
    @test stack(p.v; dims = 1)[:, free] ≈ after[:, free] rtol = 1e-14
    # The wall sends one ion back in the middle of its flight, and the field turns it afterwards.
    vx, vy, vz = reflect(COLD, ions, last(CONTACTS))[1]
    sent = turn * Float64(vx + im * vy)
    @test [p.v[c][30] for c = 1:3] ≈ [real(sent), imag(sent), vz] rtol = 1e-14
end

@testset "A run between mixed walls restarts bit for bit" begin
    h = 1 / 32
    fresh() = plasma(h; field = 2.0, pressure = 0.25, MIXED...)
    Base.@trace_compile check_restart(fresh, (st, ions) -> step!(st, ions, h))
end
