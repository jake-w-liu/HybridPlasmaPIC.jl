# Adaptive electrostatic particles while the material changes between the steps, also together
# with the voltages or the flux through insulated walls.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/composite_profiles.jl")

const TRANSITION, SERIES, PROFILE = :material_transition, :material_series, :profile_series
label(kind, version) =
    put(Symbol(kind, :_adaptive_composite_es), :integrator) ∘ put(version, :schema_version)

@testset "The material changes at fixed and at changing voltages" begin
    changes = (; ε = 3.0), :split, :step, (; ε = 2.5), 15, (; c = 0.5, ε = 2.0), :step
    static, repeated = follow((; c = 0.25, ε = 2.0), :step, 5, changes...)
    crossing = H._AdaptiveCompositeCrossing{2}(1, 1, 1 // 2, 1, 1, (true, false))
    prior = (:current, :prior_electrode_phi)
    work = put(raise, STEP..., :field_before) ∘ put(raise, STEP..., :source_work)
    defects = put(lower, STEP..., :trajectory_defect) ∘ put(lower, STEP..., :total_defect)
    refuse(
        static,
        "aliases live/private/geometry" => put(static[2][1].phi, :current, :phi),
        "noncanonical or unsupported fields" => s -> (; s..., extra = 1),
        "require canonical Int tuples" => put((((0, 1), (1, 2)),), :current, :refinements),
        "exact-type vectors/scalars" =>
            put(x -> [merge(p, (; q = 1)) for p in x], :current, :species),
        "saved solve receipt type differs" => put(nothing, :current, :last_solve_report),
        "saved step receipt type differs" => put(1, STEP...),
        "saved prior work field type differs" => put(1, prior...),
        "saved transport type differs" => put(1, :current, :transport),
        "prior work field is invalid" => put(NaN, prior..., 1),
        "fails original Gauss" => put(x -> 2x, prior..., 1),
        "last step chronology differs" => put(raise, STEP..., :step_after),
        "last step interval is invalid" => put(1e-9, STEP..., :time_before),
        "step exact scalars are invalid" => put(INFINITE, STEP..., :kick_work),
        "step work identities differ" => put(raise, STEP..., :kick_work),
        "its ending physical state" =>
            put(raise, STEP..., :kinetic_before) ∘ put(raise, STEP..., :kinetic_after),
        "crossing receipt is invalid" => put(x -> [x; crossing], STEP..., :crossings),
        "step work differs from its original rows" => work ∘ defects,
        "electrode voltage energy is invalid" => put(raise, :electrode_regrid_offset),
        "electrode work differs from the voltage ledger" =>
            put(raise, :initial_electrode_voltage_energy) ∘ put(lower, :initial_energy),
    )
    latest = (SERIES, :latest)
    # Two other split cells side by side have one more free vertex.
    beside = put(((0, (1, 1)), (0, (1, 2))), RECEIPT, :before_refinements)
    refuse(
        repeated,
        "count or work prefix differs" => put(0, SERIES, :count),
        "history electrode prefix differs" => put(raise, SERIES, :prefix, :electrode_work),
        "history work receipt differs" => put(INFINITE, latest..., :report, :cross),
        "regrid material epoch differs" => put(0, SERIES, :regrid, :transition_count),
        "different active profiles" => put(reverse, latest..., :after_material),
        "material differs from its epoch" => put(reverse, SERIES, :regrid, :material),
        "series chronology differs" => put(0.1, latest..., :time),
        "precedes another mesh or clock" => put(9, RECEIPT, :step),
        "regrid differs from the fixed clock" => put(1 / 32, RECEIPT, :time),
        "regrid work differs" => WARMER,
        "historical regrid source topology differs" => beside ∘ put(4, RECEIPT, :before_dofs),
        "its original solve" => put(raise, latest..., :before, :last_solve_report, :iterations),
        "exchange differs from its replay" => trade(latest...),
        "latest material field differs" => put(raise, :current, :last_solve_report, :iterations),
        "changed particle values" => put(raise, latest..., :before, :species, 1, :id, 1),
    )
end

@testset "A dielectric fills the box and leaves it, and then the voltage vanishes" begin
    changes = (; ε = 2.0), :step, 17, (; ε = 1.0), :split, (; c = 0.0), :step, 18
    filled, grounded = follow((; c = 0.25), changes...)
    material, voltage = (PROFILE, :first_vacuum_transition), (PROFILE, :first_corner_transition)
    refuse(
        filled,
        "corner history differs" => label(:corner_profile_series, 18),
        "vacuum transition differs" => put((; count = 2, vacuum_after = false), material...),
        "vacuum witness differs from the first crossing" =>
            put((; count = 1, vacuum_after = true), material...),
        "material history seed energy differs" => SEEDED,
    )
    refuse(
        grounded,
        "corner transition differs" => put((; count = 4, fallback_after = true), voltage...),
        "corner witness differs from the first crossing" =>
            put((; count = 3, fallback_after = false), voltage...),
        "series epoch differs" => put(2, :epoch_start_step) ∘ put(1 / 8, :epoch_start_time),
        "its boundary epoch" => put((0.0, 0.0, 0.0, 9.0), PROFILE, :regrid, :corners),
        "transition differs from the fixed clock" => put(1 / 32, PROFILE, :latest, :last_dt),
        "next boundary transition differ" =>
            put(raise, PROFILE, :regrid, :before, :species, 1, :id, 1),
    )
end

@testset "A material with principal directions turns the field" begin
    start, turned = (; walls = INSULATED, d = [0.25, 0.5]), (; ε = [3.0 -1; -1 2])
    operations = 9, :step, turned, (; d = [0.5, -0.25]), :split, 16, :step
    _, joint = follow((; start..., ε = [2.0 1; 1 3]), operations...)
    latest = (PROFILE, :latest)
    refuse(
        joint,
        "inconsistent electrode ownership" => put((0.0, 0.0, 0.0, 1.0), latest..., :before_corners),
        "vacuum history differs from its schema" => label(:vacuum_dielectric_profile_series, 17),
        "saved material region layout" => put(nothing, latest..., :before_material),
        "historical material region layout" => put(empty, latest..., :before_material),
        "material regions are noncanonical" => put(reverse, latest..., :before_material),
        "and next regrid differ" => put(raise, PROFILE, :regrid, :before, :species, 1, :id, 1),
    )
    operations = 8, (; ε = [1.0 0; 0 3]), 14, :step
    _, initial = follow((; start..., ε = [2.0 0; 0 0.5]), operations...)
    vacuum(ε) = map(x -> one.(x), ε)
    refuse(
        initial,
        "material layout differs" => put(nothing, TRANSITION, :after_phi),
        "transition work must be finite" => put(INFINITE, TRANSITION, :report, :cross),
        "requires one fixed hierarchy" => put(1, :regrid_count),
        "dielectric material is noncanonical" => put(vacuum, TRANSITION, :before_permittivity),
        "transition has physical history" => put(1.0, TRANSITION, :before, :last_dt),
        "transition seed energy differs" => put(raise, :initial_energy),
        "ending dielectric field differs" => put(x -> 2x, TRANSITION, :after_phi, 1),
        "transition work differs" => put(raise, TRANSITION, :report, :cross),
        "differs from its transition" =>
            put(raise, TRANSITION, :before, :state, :species, 1, :id, 1),
        "clock must be zero" => put(1.0, :last_dt),
        "physical history is not empty" => REMESHED,
    )
end

@testset "A change that the history cannot repeat is refused" begin
    ramp = merge(START, (; γ = 0.5, ε = 2.0))
    st, species = model(ramp)
    regrid!(st, species, box(ramp, FINE))
    for (message, operation) in (
        "requires a grounded fallback" =>
            () -> set_electrode_corners!(st, species, (0.0, 0.0, 0.0, 1.0)),
        "material history requires the original remesh" =>
            () -> set_dielectric_permittivity!(st, species, 3),
        "profile history requires the original remesh" =>
            () -> set_dielectric_permittivity!(st, species, 1),
    )
        check_rejected(operation, message, st, species)
    end
    regions = st._configuration.dielectric_regions
    reverse!(regions)
    @test_throws "dielectric material regions changed" step!(st, species, 1 / 16)
    pop!(regions)
    @test_throws "dielectric material region inventory changed" step!(st, species, 1 / 16)
    st._busy[] = true
    for change! in (
        () -> set_neumann_flux!(st, species, nothing),
        () -> set_electrode_corners!(st, species, nothing),
        () -> set_electrostatic_boundary_profiles!(st, species, nothing, nothing),
        () -> set_dielectric_permittivity!(st, species, 3),
    )
        @test_throws "already has an active operation" change!()
    end
end
