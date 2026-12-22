# Electrostatic particles on an adaptive mesh between grounded, periodic or insulated walls.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC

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

# Walls, coefficients of the outer potential, and the options that produce it.
const NEUTRAL = (; background_charge = 1 / 4, periodic_neutrality = :neutralize)
const BOXES = (
    (
        (:grounded, :grounded),
        (0.5, 0.25, -0.75, 0.5),
        (; electrode_corners = (0.5, 1, -1, 1.5), background_charge = 1 / 4),
    ),
    ((:grounded, :periodic), (0, 0.5, 0, 0), (; electrode_gradient = (0.5, 0))),
    ((:grounded, :insulated), (1, -0.5, 0, 0), (; electrode_corners = (1, 0, 1, 0))),
    ((:periodic, :periodic), (0, -0.5, 0.25, 0), (; harmonic_field = (0.5, -0.25))),
    ((:periodic, :insulated), (0, -0.5, 0, 0), (; harmonic_field = (0.5, 0), NEUTRAL...)),
    (
        (:insulated, :insulated),
        (0, -0.25, -0.5, 0),
        (; neumann_flux = ((-1 // 4, 1 // 4), (-1 // 2, 1 // 2))),
    ),
)
const CENTRES = [[x, y] for x in (0.5, 1.5), y in (0.5, 1.5)]

function population(q, m, w, X, V)
    ps = ParticleSet{2,Float64}(length(w); q, m)
    rows = (eachrow(stack(X))..., eachrow(stack(V))..., w)
    foreach(copyto!, (ps.x..., ps.v..., ps.weight), rows)
    return ps
end
# An ion with a weightless companion and an electron. Both charges pass the lines x = 1 and
# y = 1 in the first two steps. In a periodic direction, these lines are moved to the seam.
function motion(walls)
    X = [mod.(x .+ (walls .== :periodic), 2) for x in ([0.8, 0.85], [0.3, 1.6], [1.45, 0.4])]
    return X, [[1.5, 1.25, 0.5], [0.5, -0.8, 0], [-1.2, 0.2, 0]]
end
function pair(walls = (:grounded, :grounded))
    X, V = motion(walls)
    ions = population(1, 4, [1 / 2, 0], X[1:2], V[1:2])
    return [ions, population(-2, 2, [1 / 4], X[3:3], V[3:3])]
end
function build(walls, species; cells = (2, 2), split = (), options...)
    periodic, neumann = walls .== :periodic, walls .== :insulated
    mesh = CartesianAMRHierarchy(cells, Float64.(cells), split; periodic, neumann)
    clouds = YeeTriangularCloud.((1 / 16, 1 / 8))
    return AdaptiveCompositeElectrostaticPIC(mesh, species; clouds, rtol = 1e-13, options...)
end
function model(walls = (:grounded, :grounded), species = pair(walls); options...)
    return init!(build(walls, species; options...), species), species
end

@testset "Exact motion between $(walls[1]) and $(walls[2]) walls" for (walls, c, options) in BOXES
    periodic, h = walls .== :periodic, 1 / 4
    q, m, w = [1, 1, -2], [4, 4, 2], [1 / 2, 0, 1 / 4]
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
        @test work == ledger.cumulative_work && result.accounting_defect == 0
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
    if :grounded in walls
        outward = flux(mesh.faces[result.boundary_faces])
        @test near(result.outward_boundary_flux, outward) && near(result.weak_gauss_residual, 0)
        # The walls carry the opposite of all charges.
        @test near(sum(result.net_wall_charge), -sum(charges))
        @test near(result.physical_flux_reaction_defect, sum(outward) - sum(charges))
        voltage = sum(e * outer(c, p)[1] for (e, p) in zip(charges, points))
        @test near(result.electrode.voltage_energy, voltage)
    else
        @test result.inventory.neutralizing_charge == -sum(charges)
        @test near(result.full_gauss_residual, 0)
    end
    if :insulated in walls
        faces = mesh.faces[result.neumann_boundary_faces]
        prescribed = haskey(result, :neumann) ? result.neumann.prescribed_face_flux : 0
        @test near(result.neumann_outward_flux, flux(faces))
        @test near(prescribed, flux(faces, p -> outer(c, p)))
    end
    if haskey(result, :harmonic)
        @test result.harmonic.field_energy == 2 * sum(abs2, outer(c, (1, 1))[2:3])
    end
    check_restart(() -> model(walls; options...), (st, species) -> step!(st, species, h))
end

@testset "Adaptation splits the cell of a charge and joins cells in a smooth field" begin
    # The mean field has the second difference 0.26 in the cell of the unit charge at (5/4, 5/4)
    # and at most 0.19 in the others.
    species = [population(1, 1, [1], [[1.25, 1.25]], [[0, 0, 0]])]
    walls = (:grounded, :grounded)
    st, species = model(walls, species; cells = (4, 4))
    limits(high, low, level = 1) =
        (; refine_threshold = high, coarsen_threshold = low, max_level = level, buffer = 0)
    adapt!(st, species; limits(1 / 4, 0.0)...)
    report = st.last_regrid_report
    @test st.mesh.refinements == ((0, (2, 2)),) && report.selection.refine_tags == 1
    @test (report.before_leaves, report.after_leaves) == (16, 19)
    # Nothing changes between the thresholds.
    adapt!(st, species; limits(10.0, 0.0, 2)...)
    @test st.regrid_count == 1
    adapt!(st, species; limits(10.0, 5.0)...)
    @test isempty(st.mesh.refinements) && st.last_regrid_report.selection.coarsened == 1
    @test st.mesh_work == 0
    for (message, options) in (
        "hysteresis thresholds are invalid" => limits(1.0, 2.0),
        "must be nonnegative Int-sized" => limits(1.0, 0.0, -1),
    )
        check_rejected(() -> adapt!(st, species; options...), message, st, species)
    end
    # On a torus, the largest difference of 0.36 is in the cell above the charge or left of it.
    # The next one is 0.25. Here, both of these cells lie across a seam.
    for (x, cell) in (([0.5, 3.75], (1, 1)), ([0.25, 0.5], (4, 1)))
        others = [population(1, 1, [1], [x], [[0, 0, 0]])]
        options = (; cells = (4, 4), periodic_neutrality = :neutralize)
        torus, _ = model((:periodic, :periodic), others; options...)
        adapt!(torus, others; limits(0.3, 0.0)...)
        @test torus.mesh.refinements == ((0, cell),)
    end
    # Cells of different materials stay apart.
    species = [population(1, 1, [1], [[1.25, 1.25]], [[0, 0, 0]])]
    layers = (; split = ((0, (1, 1)),), permittivity = [1, 1, 1, 2, 3, 4, 5])
    st, species = model(walls, species; layers...)
    adapt!(st, species; limits(10.0, 5.0)...)
    @test st.regrid_count == 0
    operation = () -> adapt!(st, species; limits(10.0, 5.0, 0)...)
    check_rejected(operation, "below the existing deepest leaf", st, species)
end
