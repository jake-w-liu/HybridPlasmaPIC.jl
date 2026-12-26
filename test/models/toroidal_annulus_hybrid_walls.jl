# Momentum, heat and work that ions exchange with the walls of the toroidal annulus. The file
# test/models/toroidal_annulus_walls.jl checks single flights and the wall laws in general
# positions.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing. Loops avoid compiled code for
# each type of record.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/annulus_walls.jl")

const HOT = (; temperature = 1 / 16, seed = UInt64(7), omega = 1 / 8)
const COLD = (; temperature = 1 / 32, seed = UInt64(7), omega = -1 / 4)
const THERMAL = (;
    particle_boundary = :thermal,
    wall_temperature = (1 / 16, 1 / 32),
    wall_seed = 7,
    wall_angular_velocity = (1 / 8, -1 / 4),
)
const RESTING = (; THERMAL..., wall_angular_velocity = nothing)
const TWIN = (; particle_boundary = :mixed, wall_laws = (inner = :specular, outer = :specular))
const LAWS = (
    ("Specular", (; particle_boundary = :specular), ((; e = 1), (; e = 1))),
    ("Passive", PASSIVE, ((; e = 1 // 2), (; e = 3 // 4))),
    ("Rotating thermal", THERMAL, (HOT, COLD)),
    ("Mixed", MIXED, ((; e = 1 // 2), COLD)),
    ("Elastic", ELASTIC, ((; e = 1), (; e = 1))),
    ("Twin specular", TWIN, ((; e = 1), (; e = 1))),
)

@testset "Only identical material kick states can share a rate" begin
    st, ions = plasma(1 / 4; field = 0.0, tracers = true, MIXED...)
    w = st.work
    H._tah_copy!(w.old, ions, st.beta, st.fields.pe)
    foreach(a -> fill!(a, 0.0), (w.old.beta..., w.old.pe))
    H._tah_copy!(w.trial, w.old.species, w.old.beta, w.old.pe)
    @test H._tah_same_kick(w)
    for a in (w.trial.pe, w.trial.beta..., w.trial.species[2].v...)
        original = first(a)
        a[1] = -0.0
        @test !H._tah_same_kick(w)
        a[1] = nextfloat(original)
        @test !H._tah_same_kick(w)
        a[1] = original
        @test H._tah_same_kick(w)
    end
    step!(st, ions, 1 / 4)
    for rate in w.rates
        @test all(iszero, rate.pe)
        @test all(a -> all(iszero, a), rate.beta)
        @test all(p -> all(a -> all(iszero, a), p.v), rate.particles)
    end
end

@testset "Independent exact directions in the wall and momentum sums" begin
    partial = H._TAHPartialSums()
    total = zero(Q)
    @test H._tah_sum_terms(partial) == total
    # A dyadic parameter produces an odd denominator on the unit circle. Check every
    # prefix, so both incomplete blocks and carries across several levels are exercised.
    for i = 1:65
        t = Q(i) / 128
        term = (-1)^i * 2t / (1 + t^2)
        H._tah_add_term!(partial, term)
        total += term
        @test H._tah_sum_terms(partial) == total
        @test length(partial) == ndigits(i; base = 2)
    end
    H._tah_add_term!(partial, -total)
    @test iszero(H._tah_sum_terms(partial))
end

@testset "Moving wall work cancels the anchor without dropping any residue" begin
    combine = H._tah_rotating_face_energy
    rounding = heat = mechanical = kinetic = zero(Q)
    for i = 1:33
        # A dyadic parameter gives the rational wall velocity at unit angular speed.
        t = Q(i) / 64
        u = (-2t / (1 + t^2), (1 - t^2) / (1 + t^2))
        before, after = (Q(i) / 16, Q(-1)), (Q(1) / 2, -Q(i) / 32)
        sampled, mass = Q(3) / 4, Q(i) / 128
        heat += mass * (sampled - sum(abs2, before .- u) / 2)
        rounding += mass * (sum(abs2, after .- u) / 2 - sampled)
        mechanical += mass * sum(u .* (after .- before))
        kinetic += mass * (sum(abs2, after) - sum(abs2, before)) / 2
        @test combine(rounding, heat, mechanical) == kinetic
    end
    # Mechanical work can require extra factors of two. Either divisibility
    # check can also fail for edited receipts. Compare with ordinary fractions.
    a, b = Q(1) / 3, Q(1) / 5
    for work in (zero(Q), -a - b, -a - b - Q(1) / 128, Q(1) / 7, a)
        @test combine(a, b, work) == a + b + work
    end
end

# An ion meets a highest point head-on. Return its velocity after the contact, and the heat and
# the work that it takes from the wall per mass.
function reflect(wall, ions, (; marker, face, step))
    s, inward = Q(SPEED), face == 1 ? 1 : -1
    haskey(wall, :e) && return [0, 0, inward * wall.e * s], (wall.e^2 - 1) * s^2 / 2, Q(0)
    key = (; mass = Q(3), step, population = 2, marker, id = ions[2].id[marker])
    normal, (toroidal, poloidal), energy =
        H._tah_thermal_lanes(wall.temperature, wall.seed, key, face, 1)
    # The wall moves with this speed about the z axis. It drags the ion and works on it.
    speed = 3 * Q(wall.omega)
    along, across = Q(Float64(toroidal + speed)), inward * poloidal
    tangent = face == 1 ? [across, along] : [-along, across]
    return [tangent; inward * normal], energy - (s^2 + speed^2) / 2, speed * along
end

@testset "$name walls book momentum and energy" for (name, options, walls) in LAWS
    h = 1 / 4
    st, ions = plasma(h; field = 0.0, options...)
    p = ions[2]
    step!(st, ions, h)
    first_wall = getfield(toroidal_annulus_diagnostics(st, ions), :material).last_wall
    step!(st, ions, h)
    # Each law has its own type of diagnostics, and `d.energy` would be compiled for all of them.
    d = toroidal_annulus_diagnostics(st, ions)
    energy, material = getfield(d, :energy), getfield(d, :material)
    (; phases, last_wall, cumulative_wall, wall_heat, charge_before_density_rounding) = material
    spin = zero(Q)
    for (k, population) in enumerate(ions), i in eachindex(population.weight)
        x, y, _ = phases[k][i].position
        vx, vy = Q(population.v[1][i]), Q(population.v[2][i])
        spin += Q(population.m) * Q(population.weight[i]) * (x * vy - y * vx)
    end
    @test getfield(d, :mechanical_axial_angular_momentum) == spin
    heats, works, spins = Q(0), Q(0), zeros(Q, 2, 2)
    for contact in CONTACTS
        (; marker, face, step) = contact
        v, heat, work = reflect(walls[face], ions, contact)
        mass = 3 * Q(p.weight[marker])
        @test [Q(p.v[c][marker]) for c = 1:3] == v
        # Without fields the ion moves on along a straight line.
        @test [phases[2][marker].position...] == TOPS[face] + Q((2.5 - step) * h) * v
        wall = step == 1 ? first_wall : last_wall
        @test wall.count[face] == 1
        impulse = mass * (Q[0, 0, face == 1 ? -SPEED : SPEED] - v)
        @test [wall.impulse[face]...] == impulse
        spins[face, step] = TOPS[face][1] * impulse[2] - TOPS[face][2] * impulse[1]
        haskey(wall, :heat) && @test wall.heat[face] == mass * heat
        haskey(wall, :mechanical) && @test wall.mechanical[face] == mass * work
        @test abs(wall.rounding[face]) < 1e-16
        heats += mass * heat
        works += mass * work
    end
    if haskey(material, :last_axial_wall_impulse)
        @test [material.last_axial_wall_impulse...] == spins[:, 2]
        @test [material.cumulative_axial_wall_impulse...] == spins[:, 1] + spins[:, 2]
    end
    @test cumulative_wall.count == (2, 2)
    @test cumulative_wall.impulse == map(.+, first_wall.impulse, last_wall.impulse)
    @test wall_heat == -heats
    gained = energy.total - getfield(d, :initial_energy)
    @test gained == heats + works + sum(cumulative_wall.rounding)
    @test getfield(d, :accounting_defect) == 0
    @test charge_before_density_rounding == sum(getfield(d, :charge))
end

@testset "The ions fly between two half turns about the field" begin
    h = 1 / 4
    st, ions = plasma(h; field = 2.0, tracers = true, div_atol = 1.0, MIXED...)
    p = ions[2]
    places() = stack(phase -> Float64[phase.position...], st.material.history.phases[2])
    start, v = places(), stack(p.v; dims = 1)
    step!(st, ions, h)
    # The charge 2 and the mass 3 turn vx + i*vy by the angle -4/3 in unit time.
    z = -4im / 3 * h / 2
    turn = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24
    flying = turn * (v[1, :] + im * v[2, :])
    turned = turn * flying
    free = 2:17
    moved = start + h * [real(flying)'; imag(flying)'; v[3, :]']
    @test places()[:, free] ≈ moved[:, free] rtol = 1e-14
    after = [real(turned)'; imag(turned)'; v[3, :]']
    @test stack(p.v; dims = 1)[:, free] ≈ after[:, free] rtol = 1e-14
    # The wall sends one ion back in the middle of its flight, and the field turns it afterwards.
    vx, vy, vz = reflect(COLD, ions, last(CONTACTS))[1]
    sent = turn * ComplexF64(vx + im * vy)
    @test [p.v[c][18] for c = 1:3] ≈ [real(sent), imag(sent), vz] rtol = 1e-14
end

@testset "Each choice of walls has a configuration of its own" begin
    laws(; options...) = (; MIXED..., wall_laws = merge(MIXED.wall_laws, values(options)))
    policies = (
        (;),
        (; particle_boundary = :specular),
        (; particle_boundary = :specular, max_wall_contacts = 0),
        PASSIVE,
        (; PASSIVE..., wall_restitution = (0.75, 0.5)),
        RESTING,
        (; RESTING..., wall_temperature = (1 / 32, 1 / 16)),
        (; RESTING..., wall_seed = 8),
        THERMAL,
        (; THERMAL..., wall_angular_velocity = (0.0, 1 / 8)),
        MIXED,
        laws(; inner = :specular),
        laws(; outer = (; MIXED.wall_laws.outer..., seed = 8)),
        laws(; outer = (; law = :thermal, temperature = 1 / 32, seed = 7)),
        ELASTIC,
        TWIN,
    )
    settings = Any[]
    foreach(options -> push!(settings, first(plasma(1 / 4; options...))._configuration), policies)
    @test allunique(settings)
end

@testset "An archive describes its walls" begin
    walls = (
        (;) => "; stage-domain ions",
        (; particle_boundary = :specular) => "; stationary specular ions",
        PASSIVE => "; stationary ion restitution",
        RESTING => "; diffuse thermal ions",
        THERMAL => "; rotating diffuse thermal ions",
        ELASTIC => "; independent stationary ion wall laws",
        MIXED => "; independent rotating ion wall laws",
    )
    in_directory() do directory
        for (options, text) in walls
            file = archive_run(joinpath(directory, "archive"), first(plasma(1 / 4; options...)))
            @test endswith(load_archive(file).meta.boundary_desc, text)
        end
    end
end
