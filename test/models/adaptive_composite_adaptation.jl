# Adaptation of the mesh, invalid options and failed operations of the adaptive model.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/adaptive_composite.jl")

function damaged_mesh()
    mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0))
    mesh.free[1] += 1
    return mesh
end

@testset "A cold solve and the first step constrain the work history" begin
    st, species = model((:periodic, :periodic))
    @test any(!iszero, st.phi)
    check_damage(
        (st, species),
        "does not match original represented field" =>
            put(0, :current, :last_solve_report, :iterations),
    )
    step!(st, species, 1 / 16)
    # Opposite errors preserve the total defect and total energy balance.
    shift = put(raise, :field_defect) ∘ put(lower, :kick_defect)
    message = "first step differs from its cumulative defects"
    check_damage((st, species), message => shift)
    split = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),); periodic = true)
    regrid!(st, species, split)
    check_damage((st, species), message => shift)
    st.field_defect += 1
    st.kick_defect -= 1
    @test_throws message step!(st, species, 0)
end

@testset "The saved drift and field determine the final kick" begin
    st, species = model((:periodic, :periodic))
    step!(st, species, 1 / 16)
    @test !iszero(species[1].v[1][1])
    # A reversal preserves speed, position, field and the work ledger.
    flip(path...) = put(-, path..., :species, 1, :v, 1, 1)
    message = "final kick differs from the saved velocity"
    check_damage((st, species), message => flip(:current))
    mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),); periodic = true)
    regrid!(st, species, mesh)
    # Editing both records preserves the agreement of the two particle lists.
    check_damage((st, species), message => flip(:current) ∘ flip(:history, :state))
end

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
    # Charges can lie behind grounded faces, but not behind periodic ones.
    tube, others = model((:periodic, :grounded))
    split = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),); periodic = (true, false))
    receipt = regrid!(tube, others, split).last_regrid_report
    strata = (:after_inventory, :strata)
    tube.last_regrid_report = (put(raise, strata..., 4) ∘ put(lower, strata..., 6))(receipt)
    @test_throws "axis has wall-tail charge" step!(tube, others, 0)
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

@testset "A zero-source coarsening constrains the solve and regrid receipts" begin
    st, species =
        model((:periodic, :periodic); split = ((0, (1, 1)),), species = [ParticleSet{2,Float64}(0)])
    adapt!(st, species; refine_threshold = 1.0, coarsen_threshold = 0.5, max_level = 1)
    step!(st, species, 1 / 16)
    @test isempty(st.mesh.refinements) && st.last_regrid_report.max_residual == 0
    check_damage(
        (st, species),
        "does not match original represented field" =>
            put(1, :current, :last_solve_report, :iterations),
        "selection/topology bounds differ" => put(0, :last_regrid_report, :selection, :max_level),
        "regrid residual exceeds its recorded bound" =>
            put(raise, :last_regrid_report, :after_inventory, :gauge_residual),
    )
end

@testset "The first regrid accounts for all mesh work on a torus" begin
    st, species = model((:periodic, :periodic))
    mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),); periodic = true)
    step!(st, species, 1 / 16)
    regrid!(st, species, mesh)
    @test format(st) == (1, :periodic_adaptive_composite_es)
    # Preserve the local field difference and the global energy identity separately.
    change =
        put(raise, :last_regrid_report, :field_before) ∘ put(lower, :last_regrid_report, :mesh_work)
    for _ = 1:2
        @test st.last_regrid_report.mesh_work == st.mesh_work
        check_damage((st, species), "differs from its signed mesh ledger" => change)
        step!(st, species, 1 / 16)
    end
end

@testset "Remesh energies agree with the next physical step" begin
    st, species = model((:periodic, :periodic))
    mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),); periodic = true)
    regrid!(st, species, mesh)
    step!(st, species, 1 / 16)
    message = "remesh differs from the next step's starting energy"
    # Shifting both endpoints equally preserves signed work.
    shift(name) = put(raise, :last_regrid_report, name)
    check_damage(
        (st, species),
        message => shift(:field_before) ∘ shift(:field_after),
        message => shift(:kinetic_before) ∘ shift(:kinetic_after),
    )
end

@testset "Equal-size meshes cannot replace the preceding physical tree" begin
    old, other = ((0, (1, 1)),), ((0, (2, 2)),)
    st, species = model((:periodic, :periodic); split = old)
    torus(split = ()) = CartesianAMRHierarchy((2, 2), (2.0, 2.0), split; periodic = true)
    step!(st, species, 1 / 16)
    regrid!(st, species, torus())
    report = st.last_regrid_report
    @test report.before_dofs == length(torus(other).free) == 4
    @test report.before_leaves == length(torus(other).addresses) == 7
    changed = put(other, :last_regrid_report, :before_refinements)
    check_damage((st, species), "historical regrid source topology differs" => changed)
    # A second regrid at the same clock need not start on the physical mesh.
    regrid!(st, species, torus(other))
    @test H._checkpoint_state(st, species).last_regrid_report.before_refinements == ()
    regrid!(st, species, torus())
    step!(st, species, 1 / 16)
    st.last_regrid_report = put(old, :before_refinements)(st.last_regrid_report)
    @test_throws "topology receipt differs" step!(st, species, 0)
end

@testset "Invalid options and particles are refused" begin
    tube, torus = (:grounded, :periodic), (:periodic, :periodic)
    closed, tiny = (:insulated, :insulated), big(10.0)^-400
    ramp = (0.0, 1.0, 0.0, 1.0)
    refuse(walls = (:grounded, :grounded); options...) = () -> build(walls, pair(walls); options...)
    knots(steps, corners; options...) = refuse(; electrode_program = (; steps, corners), options...)
    load(change!) = () -> (species = pair(); change!(species); model(; species))
    # A potential of 1e149 over a cell of width 1e-160 has a mean field above 1e308.
    small = (; L = (2e-160, 2e-160), clouds = YeeTriangularCloud.((1e-161, 1e-161)))
    strong = [population(1, 1, [1e150], [[5e-161, 5e-161]], [[0, 0, 0]])]
    check_inputs(
        "one original physical cloud per axis" => refuse(; clouds = (YeeTriangularCloud(1 / 8),)),
        "tolerances must be finite nonnegative" => refuse(; rtol = -1),
        "converted tolerance pair is invalid" => refuse(; rtol = 1),
        "converted tolerance pair is invalid" => refuse(; rtol = 0),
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
        "steps must increase strictly from zero" => knots([0, 0], [ramp, ramp]),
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
        "nearest rounding and gradual underflow" => () -> without_subnormals(refuse()),
        "constraint cache changed" =>
            () -> AdaptiveCompositeElectrostaticPIC(damaged_mesh(), pair(); small.clouds),
    )
    @test build((:grounded, :grounded), pair(); rtol = 0, atol = 1e-9).rtol == 0
end

@testset "The active solve count agrees with the cold start" begin
    function charged(; options...)
        p = ParticleSet{2,Float64}(1)
        p.x[1][1], p.x[2][1], p.weight[1] = 0.5, 0.5, 1.0
        return model(; species = [p], options...)
    end
    st, species = charged()
    # K = 8/3 and b = 1/4. The scaled matrix and Jacobi operator are [1].
    @test st.phi == [3 / 32] && st._state.solve_report.iterations == 1
    change(k) = put(k, :current, :last_solve_report, :iterations)
    cap = put("maximum number of iterations exceeded", :current, :last_solve_report, :status)
    reason = "active field differs from its original solve"
    # Both counts are in bounds. The second edit supplies the corresponding
    # earlier solver message as well, leaving all field diagnostics intact.
    check_damage((st, species), reason => change(2), reason => cap ∘ change(2))
    regrid!(st, species, CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),)))
    step!(st, species, 1 / 16)
    # The remesh witness still describes the start of the epoch.
    count = st._state.solve_report.iterations
    @test count > 0 && length(st.phi) == 2
    check_damage((st, species), reason => change(count == 1 ? 2 : 1))
    loose, other = charged(; atol = 10.0)
    @test iszero(loose._state.solve_report.iterations)
    check_damage((loose, other), reason => change(1))
    emptyfield = model(; species = [ParticleSet{2,Float64}(0)])
    @test first(emptyfield).phi[1] === 0.0
    check_damage(
        emptyfield,
        "does not match original represented field" => put(-0.0, :current, :phi, 1),
    )
end

@testset "Replay preserves earlier CG exit statuses and all numerical evidence" begin
    exact = "x is a zero-residual solution"
    ordinary = "solution good enough given atol and rtol"
    limit = "maximum number of iterations exceeded"
    for (charged, maxiter, atol, status, cycles) in (
        (false, 0, 0.0, exact, 0),
        (true, 0, 0.0, ordinary, 1),
        (true, 1, 0.0, limit, 1),
        (true, 0, 10.0, ordinary, 0),
    )
        ps = ParticleSet{2,Float64}(Int(charged))
        if charged
            ps.x[1][1], ps.x[2][1], ps.weight[1] = 0.5, 0.5, 1.0
        end
        st, species = model(; species = [ps], maxiter, atol)
        state = st._state
        source = H._ace_source(st, st.mesh, species)
        @test state.solve_report.iterations == cycles
        previous = put(status, :status)(state.solve_report)
        replay(r) = H._ace_material_check_original_solve(st, state.operator, st.phi, r, source)
        @test replay(previous) === nothing
        @test_throws "original solve" replay(put(raise, :iterations)(previous))
        wrong = status == ordinary ? exact : ordinary
        @test_throws "original solve" replay(put(wrong, :status)(previous))
        # A regular file without any retained transition also checks the status.
        reason = "does not match original represented field"
        damage(s) = put(s, :current, :last_solve_report, :status)
        check_damage(
            (st, species),
            reason => damage(wrong),
            reason => damage(""),
            reason => damage("residual within tolerance "),
            reason => damage("maximum number of iterations reached"),
        )
        saved = H._checkpoint_state(st, species)
        H._restore_checkpoint_state!(st, species, damage(status)(saved))
        @test H._checkpoint_state(st, species).current.last_solve_report.status == status
    end
    emptyrun() = model(; species = [ParticleSet{2,Float64}(0)])
    st, species = emptyrun()
    regrid!(st, species, CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),)))
    saved = H._checkpoint_state(st, species)
    @test saved.schema_version == 19
    original = put(exact, :regrid_witness, :before, :last_solve_report, :status)(saved)
    original = put(exact, :regrid_witness, :after_solve_report, :status)(original)
    dest, others = emptyrun()
    @test_throws "endpoint differs" H._restore_checkpoint_state!(dest, others, original)
    @test iszero(dest.regrid_count)
    original = put(exact, :current, :last_solve_report, :status)(original)
    H._restore_checkpoint_state!(dest, others, original)
    @test H._checkpoint_state(dest, others).current.last_solve_report.status == exact
    step!(dest, others, 1 / 16)
    mixed = H._checkpoint_state(dest, others)
    @test mixed.current.last_solve_report.status == "residual within tolerance"
    @test mixed.regrid_witness.after_solve_report.status == exact
    H._restore_checkpoint_state!(st, species, mixed)
    step!(st, species, 1 / 16)
    @test st.step == 2
end

@testset "Previous topology and dielectric checks survive a step and restore" begin
    for D in (2, 3)
        n = ntuple(_ -> 3, D)
        refinements = ((0, ntuple(_ -> 1, D)), (0, n))
        old = CartesianAMRHierarchy(n, Float64.(n), refinements; periodic = true)
        cells = H._acq_material_cells(n, old.refinements)
        @test sort(cells.addresses) == sort(old.addresses)
        values = [i % 3 == 1 ? 2 : 3 for i in eachindex(old.addresses)]
        regions = H._acq_material_regions(old, values)
        record = sort!(collect(regions); by = first)
        @test H._ace_material_from_record(cells, record) == regions
        @test_throws "merge distinct dielectric" H._ace_material_from_record(cells, record[2:end])
        @test_throws "noncanonical" H._ace_material_from_record(cells, reverse(record))
    end
    split = ((0, (1, 1)), (0, (2, 2)))
    walls = (:periodic, :periodic)
    st, species = model(walls; split, permittivity = 2)
    coarse = CartesianAMRHierarchy((2, 2), (2.0, 2.0); periodic = true)
    regrid!(st, species, coarse)
    step!(st, species, 1 / 16)
    twin, others = model(walls; permittivity = 2)
    H._restore_checkpoint_state!(twin, others, H._checkpoint_state(st, species))
    @test twin._previous_shape === st._previous_shape
    @test twin._previous_shape.refinements === split
    check_damage(
        (twin, others),
        "topology receipt differs" => put(raise, :last_regrid_report, :before_dofs),
        "topology receipt differs" => put(reverse, :last_regrid_report, :before_refinements),
    )
    init!(twin, others)
    @test twin._previous_shape === nothing
end

@testset "One field solve has one receipt even across a profile change" begin
    emptyrun(; options...) = model(; species = [ParticleSet{2,Float64}(0)], options...)
    mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),))
    corners(v) = (0.0, 0.0, 0.0, v)
    # The old spelling is legal for every one of these zero-source solves.
    # Changing one copy alone cannot describe a single solve.
    change(path...) = put("x is a zero-residual solution", path..., :status)
    previous = change(:history, :state, :last_solve_report)
    st, species = emptyrun(; electrode_corners = corners(0.25))
    set_electrode_corners!(st, species, corners(0.5))
    check_damage(
        (st, species),
        "current boundary potential differs" => change(:electrode_transition, :after_solve_report),
    )
    set_electrode_corners!(st, species, corners(0.75))
    check_damage(
        (st, species),
        "Neumann series changed its ending field" =>
            change(:neumann_series, :latest, :after_solve_report),
    )
    regrid!(st, species, mesh)
    check_damage(
        (st, species),
        "boundary transition and next regrid differ" =>
            change(:neumann_series, :regrid, :before, :last_solve_report),
    )
    st, species = emptyrun()
    step!(st, species, 1 / 16)
    regrid!(st, species, mesh)
    check_damage((st, species), "physical step and regrid source differ" => previous)
    program = (steps = (0, 1), corners = (corners(0.25), corners(0.5)))
    st, species = emptyrun(; electrode_program = program)
    step!(st, species, 1 / 16)
    check_damage((st, species), "physical and Neumann field receipts differ" => previous)
    st, species = emptyrun(; permittivity = 2.0)
    set_dielectric_permittivity!(st, species, 3.0)
    step!(st, species, 1 / 16)
    set_dielectric_permittivity!(st, species, 4.0)
    check_damage((st, species), "material and physical-step fields disagree" => previous)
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
        "constraint cache changed" => () -> regrid!(st, species, damaged_mesh()),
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
    # An empty box has no energy.
    none = [ParticleSet{2,Float64}(0)]
    st, _ = model(; species = none)
    regrid!(step!(st, none, 1 / 4), none, split)
    @test st.initial_energy == st.physical_defect == st.mesh_work == 0
    # A charge at the center of the box feels no force until it has moved.
    for (message, x) in ("first kick is nonfinite" => 0.5, "final kick is nonfinite" => 1)
        heavy = [population(1e100, 1e-200, [1], [[x, 1]], [[0.25, 0, 0]])]
        st, _ = model(; species = heavy)
        check_rejected(() -> step!(st, heavy, 1 / 4), message, st, heavy)
    end

    function share!(st, species)
        species[1].v = species[1].v[[1, 1, 3]]
        return st._components[1] = H._sce_particle_arrays(species[1])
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
        "constraint cache changed" => (st, _) -> st.mesh.free[1] += 1,
        "operator cache changed" => (st, _) -> st._state.operator.diagonal[1] += 1,
        "ownership bins changed" => (st, _) -> st._state.bins.particle[1] = 2,
        "storage roles overlap" => share!,
    )
        st, species = model()
        change!(st, species)
        @test_throws message step!(st, species, 1 / 4)
        @test_throws message H._checkpoint_state(st, species)
    end
    st, species = model()
    limits = (; refine_threshold = 1.0, coarsen_threshold = 0.0, max_level = 1)
    check_calls(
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
