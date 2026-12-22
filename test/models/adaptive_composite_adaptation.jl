# Adaptation of the mesh, invalid options and failed operations of the adaptive model.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/adaptive_composite.jl")

@testset "Adaptation splits the cell of a charge and joins cells in a smooth field" begin
    # The mean field has the second difference 0.26 in the cell of the unit charge at (5/4, 5/4)
    # and at most 0.19 in the others.
    species = [population(1, 1, [1], [[1.25, 1.25]], [[0, 0, 0]])]
    walls = (:grounded, :grounded)
    st, _ = model(walls; species, cells = (4, 4))
    limits(high, low, level = 1) =
        (; refine_threshold = high, coarsen_threshold = low, max_level = level, buffer = 0)
    adapt!(st, species; limits(1 / 4, 0.0)...)
    report = st.last_regrid_report
    @test st.mesh.refinements == ((0, (2, 2)),) && report.selection.refine_tags == 1
    @test (report.before_leaves, report.after_leaves) == (16, 19)
    # The mean field of the split cell is the mean over its parts.
    whole, parts = patch_electric_field(st, 1), patch_electric_field(st, 2)
    @test size(whole[1]) == (4, 4) && [sum(E) / 4 for E in parts] ≈ [E[2, 2] for E in whole]
    # All of the 16 cells can be selected, none can have been joined, and one is split.
    for (count, most) in (:refine_tags => 16, :coarsened => 0, :balance_refined => 1)
        st.last_regrid_report = put(most, :selection, count)(report)
        step!(st, species, 0)
        st.last_regrid_report = put(most + 1, :selection, count)(report)
        @test_throws "selection/topology bounds differ" step!(st, species, 0)
    end
    st.last_regrid_report = put(-1, :selection, :refine_tags)(report)
    @test_throws "selection counts are invalid" step!(st, species, 0)
    st.last_regrid_report = report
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
    # On a torus with ε = 2, the largest difference of 0.18 is in the cell above the charge or
    # left of it. The next one is 0.12. Here, both of these cells lie across a seam.
    for (x, cell) in (([0.5, 3.75], (1, 1)), ([0.25, 0.5], (4, 1)))
        others = [population(1, 1, [1], [x], [[0, 0, 0]])]
        options = (; cells = (4, 4), periodic_neutrality = :neutralize, permittivity = 2)
        torus, _ = model((:periodic, :periodic); species = others, options...)
        adapt!(torus, others; limits(0.15, 0.0)...)
        @test torus.mesh.refinements == ((0, cell),)
        result = composite_electrostatic_diagnostics(torus, others)
        jumps = result.dielectric.seam_normal_displacement_jumps
        @test jumps == 2 * result.seam_normal_flux_jumps && any(!iszero, jumps)
    end
    # Cells of different materials stay apart.
    species = [population(1, 1, [1], [[1.25, 1.25]], [[0, 0, 0]])]
    layers = (; split = ((0, (1, 1)),), permittivity = [1, 1, 1, 2, 3, 4, 5])
    st, _ = model(walls; species, layers...)
    adapt!(st, species; limits(10.0, 5.0)...)
    @test st.regrid_count == 0
    operation = () -> adapt!(st, species; limits(10.0, 5.0, 0)...)
    check_rejected(operation, "below the existing deepest leaf", st, species)
end

@testset "Invalid options and particles are refused" begin
    tube, torus = (:grounded, :periodic), (:periodic, :periodic)
    closed, tiny = (:insulated, :insulated), big(10.0)^-400
    ramp = (0.0, 1.0, 0.0, 1.0)
    refuse(walls = (:grounded, :grounded); options...) =
        () -> build(walls, pair(walls); options...)
    knots(steps, corners; options...) =
        refuse(; electrode_program = (; steps, corners), options...)
    load(change!) = () -> (species = pair(); change!(species); model(; species))
    # A potential of 1e149 over a cell of width 1e-160 has a mean field above 1e308.
    small = (; L = (2e-160, 2e-160), clouds = YeeTriangularCloud.((1e-161, 1e-161)))
    strong = [population(1, 1, [1e150], [[5e-161, 5e-161]], [[0, 0, 0]])]
    check_inputs(
        "one original physical cloud per axis" => refuse(; clouds = (YeeTriangularCloud(1 / 8),)),
        "tolerances must be finite nonnegative" => refuse(; rtol = -1),
        "converted tolerance pair is invalid" => refuse(; rtol = 1),
        "iteration limit must be a nonnegative Int" => refuse(; maxiter = -1),
        "neutrality policy does not match" => refuse(; periodic_neutrality = :neutralize),
        "background_charge must be finite" => refuse(; background_charge = NaN),
        "must equal the prescribed outward flux" => refuse(torus; background_charge = 1.0),
        "one finite electrode slope per axis" => refuse(; electrode_gradient = (0.5,)),
        "must vanish on periodic and Neumann axes" => refuse(tube; electrode_gradient = (0, 1)),
        "slope must survive conversion" => refuse(; electrode_gradient = (tiny, 0)),
        "either adaptive composite electrode slopes or corner voltages" =>
            refuse(; electrode_gradient = (1, 0), electrode_corners = ramp),
        "one electrode voltage per box corner" => refuse(; electrode_corners = (0.0, 1.0)),
        "must be constant along periodic" => refuse(tube; electrode_corners = (0.0, 0.0, 1.0, 1.0)),
        "voltage must survive conversion" => refuse(; electrode_corners = (tiny, 0, 0, 0)),
        "requires a conducting axis" => refuse(torus; electrode_corners = (1.0, 1.0, 1.0, 1.0)),
        "requires steps and corner profiles" => refuse(; electrode_program = (; steps = [0])),
        "needs matched nonempty steps and profiles" => knots([0, 1], [ramp]),
        "knots require nonnegative Int steps" => knots([-1], [ramp]),
        "steps must increase strictly from zero" => knots([1], [ramp]),
        "knots require explicit corner voltages" => knots([0], [nothing]),
        "program replaces fixed electrode voltages" => knots([0], [ramp]; electrode_corners = ramp),
        "requires vacuum and no harmonic drive" => knots([0], [ramp]; permittivity = 2.0),
        "one (lower, upper) pair per axis" => refuse(closed; neumann_flux = ((0, 0),)),
        "Neumann flux must be finite" => refuse(closed; neumann_flux = ((NaN, 0), (0, 0))),
        "one density per physical face corner" =>
            refuse(closed; neumann_flux = (((1, 2, 3), 0), (0, 0))),
        "must match across periodic seams" =>
            refuse((:periodic, :insulated); neumann_flux = ((0, 0), ((1, 2), 0))),
        "requires a Neumann axis" => refuse(; neumann_flux = ((1, -1), (0, 0))),
        "ordinary Vector storage at mesh precision" =>
            () -> build((:grounded, :grounded), [ParticleSet{2,Float32}(1)]),
        "velocity is nonfinite" => load(s -> s[1].v[3][1] = NaN),
        "weights must be finite nonnegative" => load(s -> s[1].weight[1] = -1),
        "position is nonfinite" => load(s -> s[1].x[1][1] = NaN),
        "storage roles overlap" => load(s -> s[1].v = s[1].v[[1, 1, 3]]),
        "mean electric field exceeds" => () -> model(; species = strong, small...),
    )
end

@testset "A failed operation changes nothing, and changes from outside are noticed" begin
    st, species = model()
    field(x) = () -> composite_electric_field(st, x)
    remesh(L) = () -> regrid!(st, species, CartesianAMRHierarchy((2, 2), L))
    for (message, operation) in (
        "requires nonnegative dt" => () -> step!(st, species, -1),
        "duration rounds to zero" => () -> step!(st, species, 1 // big(10)^400),
        "nearest rounding and gradual underflow" =>
            () -> without_subnormals(() -> step!(st, species, 1 / 4)),
        "outside its admitted physical box" => () -> step!(st, species, 4),
        "outside its admitted physical box" => field((2.5, 1.0)),
        "requires finite coordinates" => field((NaN, 1.0)),
        "field patch index is invalid" => () -> patch_electric_field(st, 2),
        "regrid dimension/precision differs" => remesh((2.0f0, 2.0f0)),
        "must preserve base/domain and boundaries" => remesh((2.0, 4.0)),
    )
        check_rejected(operation, message, st, species)
    end
    before = saved_state(st, species)
    @test isempty(differences(saved_state(step!(st, species, 0), species), before))
    step!(st, species, 1 / 4)
    check_rejected(() -> step!(st, species, 1 / 8), "fixed after first success", st, species)
    check_stale_particles(st, species)
    # One iteration solves the only equation of four cells, but not the two of a split mesh.
    st, species = model(; maxiter = 1)
    split = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),))
    message = "failed original residual/status admission"
    check_rejected(() -> regrid!(st, species, split), message, st, species)
    # A charge at the center of the box feels no force until it has moved.
    for (message, x) in ("first kick is nonfinite" => 0.5, "final kick is nonfinite" => 1)
        heavy = [population(1e100, 1e-200, [1], [[x, 1]], [[0.25, 0, 0]])]
        st, _ = model(; species = heavy)
        check_rejected(() -> step!(st, heavy, 1 / 4), message, st, heavy)
    end

    for (message, change!) in (
        "changed; call init!" => (_, species) -> species[1].weight[1] = 1,
        "population/component identity changed" =>
            (_, species) -> species[1].weight = copy(species[1].weight),
        "particle count changed" =>
            (_, species) -> foreach(a -> push!(a, a[1]), H._sce_particle_arrays(species[1])),
        "population count differs" => (_, species) -> pop!(species),
        "binding metadata changed" => (st, _) -> pop!(st._counts),
        "public potential storage changed" => (st, _) -> st.phi = zeros(5),
        "physical potential is invalid" =>
            (st, _) -> foreach(phi -> fill!(phi, NaN), (st.phi, st._state.phi)),
        "immutable configuration changed" => (st, _) -> st.maxiter = 5,
        "physical mesh binding changed" => (st, _) -> st.mesh = H._camr_rebuild(st.mesh),
    )
        st, species = model()
        change!(st, species)
        @test_throws message step!(st, species, 1 / 4)
        @test_throws message H._checkpoint_state(st, species)
    end
    st, species = model()
    limits = (; refine_threshold = 1.0, coarsen_threshold = 0.0, max_level = 1)
    check_busy(
        st,
        species,
        () -> regrid!(st, species, st.mesh),
        () -> adapt!(st, species; limits...),
        () -> composite_electric_field(st, (1.0, 1.0)),
    )
    st, species = model()
    species[1].q = 2
    @test_throws "original q/m differ from construction" init!(st, species)
    new = build((:grounded, :grounded), pair())
    @test_throws "call init! before" step!(new, new._owners, 1 / 4)
end
