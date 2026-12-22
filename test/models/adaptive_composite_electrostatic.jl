# Electrostatic particles on an adaptive mesh between grounded, periodic or insulated walls.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/adaptive_composite.jl")

# On 2×2 unit cells, the Green's function of the bilinear elements is a sum over modes. A mode
# of an axis has a shape with its slope, a stiffness, a mass and a norm, all with respect to the
# lumped mass. Its nodal values are (0, 1, 0) between grounded walls, (1, -1) along a period,
# and (1, 0, -1) and (1, -1, 1) between insulated walls. The last two also have the constant.
flat(x) = (1, 0)
bend(x) = (2abs(mod(x, 2) - 1) - 1, 2sign(mod(x, 2) - 1))
const MODES = (
    grounded = ((x -> (1 - abs(x - 1), sign(1 - x)), 2, 2 / 3, 1),),
    periodic = ((flat, 0, 1, 2), (bend, 4, 1 / 3, 2)),
    insulated = ((flat, 0, 1, 2), (x -> (1 - x, -1), 2, 2 / 3, 1), (bend, 4, 1 / 3, 2)),
)
# Potential and field at one point, for charges whose clouds lie inside the cells.
function coulomb(walls, charges, points, (x, y))
    result = zeros(3)
    for (f, s, m, n) in MODES[walls[1]], (g, t, l, k) in MODES[walls[2]]
        rate = (s * l + m * t) * n * k
        iszero(rate) && continue
        (a, da), (b, db) = f(x), g(y)
        source = sum(e * f(p[1])[1] * g(p[2])[1] for (e, p) in zip(charges, points))
        result += source / rate * [a * b, -da * b, -a * db]
    end
    return result
end
# Potential a + b x + c y + d x y and its field.
outer((a, b, c, d), (x, y)) = [a + b * x + c * y + d * x * y, -b - d * y, -c - d * x]
near(a, b) = all(<(1e-11), abs.(a .- b))

# Walls, coefficients of the outer potential, the options that produce it, and the version of
# the file format.
const NEUTRAL = (; background_charge = 1 / 4, periodic_neutrality = :neutralize)
const BOXES = (
    (
        (:grounded, :grounded),
        (0.5, 0.25, -0.75, 0.5),
        (; electrode_corners = (0.5, 1, -1, 1.5), background_charge = 1 / 4),
        4,
    ),
    ((:grounded, :periodic), (0, 0.5, 0, 0), (; electrode_gradient = (0.5, 0)), 2),
    ((:grounded, :insulated), (1, -0.5, 0, 0), (; electrode_corners = (1, 0, 1, 0)), 4),
    ((:periodic, :periodic), (0, -0.5, 0.25, 0), (; harmonic_field = (0.5, -0.25)), 20),
    ((:periodic, :insulated), (0, -0.5, 0, 0), (; harmonic_field = (0.5, 0), NEUTRAL...), 20),
    (
        (:insulated, :insulated),
        (0, -0.25, -0.5, 0),
        (; neumann_flux = ((-1 // 4, 1 // 4), (-1 // 2, 1 // 2))),
        6,
    ),
)
const CENTRES = [[x, y] for x in (0.5, 1.5), y in (0.5, 1.5)]

@testset "Exact motion between $(box[1][1]) and $(box[1][2]) walls" for box in BOXES
    walls, c, options, version = box
    periodic, h = walls .== :periodic, 1 / 4
    q, m, w = [0.6, 0.6, -0.7], [2.4, 2.4, 0.7], [0.7, 0, 0.6]
    X, V = motion(walls)
    # A uniform background loads the nodes like four charges in the middle of the cells.
    charges, points = [q .* w; fill(get(options, :background_charge, 0), 4)], [X; vec(CENTRES)]
    inner(p) = coulomb(walls, charges, points, p)
    field(p) = inner(p) + outer(c, p)
    energy() = sum(e * (inner(p)[1] / 2 + outer(c, p)[1]) for (e, p) in zip(charges, points))
    function kick!()
        for (v, x, rate) in zip(V, X, q ./ m)
            v[1:2] += h / 2 * rate * field(x)[2:3]
        end
    end
    st, species = model(walls; options...)
    start, before, work = composite_electrostatic_diagnostics(st, species), energy(), 0
    for _ = 1:2
        old = deepcopy(X)
        kick!()
        foreach((x, v) -> x .+= h * v[1:2], X, V)
        kick!()
        step!(st, species, h)
        result = composite_electrostatic_diagnostics(st, species)
        none = (; last_work = 0, cumulative_work = 0)
        ledger = get(result, :electrode, get(result, :harmonic, none))
        work += ledger.last_work
        wrapped = [ifelse.(periodic, mod.(x, 2), x) for x in X]
        @test near(reduce(vcat, [stack(ps.x) for ps in species]), stack(wrapped; dims = 1))
        @test near(reduce(vcat, [stack(ps.v) for ps in species]), stack(V; dims = 1))
        # Fixed voltages and the uniform field of a torus do work. A fixed flux does none.
        @test near(result.field_energy - start.field_energy - work, energy() - before)
        @test near(result.kinetic_energy, sum(m .* w .* sum.(abs2, V)) / 2)
        @test result.total_energy == result.kinetic_energy + result.field_energy
        @test work == ledger.cumulative_work && result.accounting_defect == 0
        # The works of the kicks and of the moving charges balance both energies.
        report = result.last_step_report
        @test near([report.kick_defect, report.field_defect], 0)
        # The lines between the cells are at whole numbers.
        passed = sum(count(floor.(x) .!= floor.(y)) for (x, y) in zip(old, X))
        @test sum(e -> count(e.axes), report.crossings; init = 0) == passed
    end

    means = [[field(p)[d+1] for p in CENTRES] for d = 1:2]
    interior, ghosts = patch_electric_field(st, 1; ghost_layers = 1)
    @test interior == patch_electric_field(st, 1) && near(interior[1], means[1])
    @test near(interior[2], means[2]) && iszero(interior[3])
    for (cell, value) in ghosts
        p = (cell.lower .+ cell.upper) ./ 2
        solid = any(.!periodic .& .!(0 .< p .< 2))
        @test solid ? value === nothing : near(value, [field(p)[2:3]; 0])
    end
    point = (0.3, 1.7)
    @test near(composite_electric_field(st, point .+ 4 .* periodic), [field(point)[2:3]; 0])

    # Inside a cell, the normal field does not depend on the distance from the face.
    result, mesh = composite_electrostatic_diagnostics(st, species), st.mesh
    normal(f, k, axis) = iszero(k) ? 0 : f((mesh.lower[k] .+ mesh.upper[k]) ./ 2)[axis+1]
    flux(faces, f = field) =
        [s.area * (normal(f, s.left, s.axis) - normal(f, s.right, s.axis)) for s in faces]
    @test near(result.interior_normal_flux_jumps, flux(mesh.faces[result.interior_faces]))
    @test near(get(result, :seam_normal_flux_jumps, []), flux(mesh.seams))
    # The mean fields of the cells do not hold the uniform field of a torus.
    uniform = get(options, :harmonic_field, (0, 0))
    own = [[normal(field, k, d) - uniform[d] for k = 1:4] for d = 1:2]
    @test near(result.E_mean[1], own[1]) && near(result.E_mean[2], own[2])
    if :grounded in walls
        outward = flux(mesh.faces[result.boundary_faces])
        @test near(result.outward_boundary_flux, outward) && near(result.weak_gauss_residual, 0)
        # The walls carry the opposite of all charges.
        @test near(sum(result.net_wall_charge), -sum(charges))
        @test near(result.physical_flux_reaction_defect, sum(outward) - sum(charges))
        voltage = sum(e * outer(c, p)[1] for (e, p) in zip(charges, points))
        electrode = result.electrode
        @test near(electrode.voltage_energy, voltage)
        # Without charges, the voltages times the charges of the walls are twice the energy.
        stored = 2 * ((c[2] + c[4])^2 + (c[3] + c[4])^2 + 2c[4]^2 / 3)
        potentials = [outer(c, x)[1] for x in mesh.vertices[mesh.masters[mesh.boundary]]]
        @test near(electrode.vacuum_field_energy, stored)
        @test near(sum(potentials .* electrode.vacuum_nodal_reaction), 2stored)
    else
        @test result.inventory.neutralizing_charge == -sum(charges)
        @test near(result.full_gauss_residual, 0)
        average = all(periodic) ? :harmonic_mean_field : :volume_mean_electric_field
        @test near(result[average][1:2], sum.(own) ./ 4)
    end
    if :insulated in walls
        faces = mesh.faces[result.neumann_boundary_faces]
        prescribed = haskey(result, :neumann) ? result.neumann.prescribed_face_flux : 0
        @test near(result.neumann_outward_flux, flux(faces))
        haskey(result, :neumann) && @test near(result.neumann.represented_face_flux, flux(faces))
        @test near(prescribed, flux(faces, p -> outer(c, p)))
    end
    if haskey(result, :harmonic)
        @test result.harmonic.field_energy == 2 * sum(abs2, outer(c, (1, 1))[2:3])
    end
    @test format(st) == (version, kind(version))
    check_restart(() -> model(walls; options...), (st, species) -> step!(st, species, h))
end

@testset "An archive describes the walls" begin
    for (walls, options, version, name, text) in (
        ((:grounded, :grounded), (;), 1, :adaptive, "grounded Cartesian composite box"),
        ((:grounded, :periodic), (;), 1, :mixed_adaptive, "mixed Cartesian composite box"),
        ((:periodic, :periodic), NEUTRAL, 1, :periodic_adaptive, "periodic Cartesian composite"),
        ((:periodic, :insulated), NEUTRAL, 3, :neumann_adaptive, "box with Neumann axes"),
    )
        st = build(walls, pair(walls); options...)
        @test format(st) == (version, Symbol(name, :_composite_es))
        @test occursin(text, H._ace_boundary_description(st))
    end
end

@testset "The walls and the material cannot change under a prescribed uniform field" begin
    st, species = model((:periodic, :insulated); harmonic_field = (0.5, 0), NEUTRAL...)
    flux, message = ((0, 0), (1, -1)), "requires fixed vacuum homogeneous boundaries"
    for change! in (
        () -> set_neumann_flux!(st, species, flux),
        () -> set_electrostatic_boundary_profiles!(st, species, flux, nothing),
        () -> set_dielectric_permittivity!(st, species, 2),
    )
        check_rejected(change!, message, st, species)
    end
end
