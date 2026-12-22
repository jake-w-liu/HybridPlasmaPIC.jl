# Adaptive electrostatic particles while the material changes between the steps, also together
# with the voltages.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/composite_profiles.jl")

const SERIES, PROFILE = :material_series, :profile_series

@testset "The material changes at fixed and at changing voltages" begin
    # Two changes before the first step.
    follow((; c = 0.25, ε = 2.0), (; ε = 3.0), (; ε = 2.5), :step)
    # The second file holds a change right after a new mesh.
    changes = (; ε = 3.0), :split, :step, (; ε = 2.5), 15, :step, :join, (; ε = 3.5), 15
    joint = (; c = 0.5, ε = 2.0), :step
    static, repeated = follow((; c = 0.25, ε = 2.0), :step, 5, changes..., joint...)
    # A particle passes a face at the fraction t of the step.
    crossing(t, cell) = H._AdaptiveCompositeCrossing{2}(1, 1, t, 1, cell, (true, false))
    passed(t, cell) = put(x -> [x; crossing(t, cell)], STEP..., :crossings)
    prior = (:current, :prior_electrode_phi)
    work = put(raise, STEP..., :field_before) ∘ put(raise, STEP..., :source_work)
    defects = put(lower, STEP..., :trajectory_defect) ∘ put(lower, STEP..., :total_defect)
    refuse(
        static,
        "aliases live/private/geometry" => put(static[2][1].phi, :current, :phi),
        "aliases live/private/geometry" => put(static[2][1]._state.phi, :current, :phi),
        "storage roles overlap" => put(v -> v[[1, 2, 2]], :current, :species, 1, :v),
        "noncanonical or unsupported fields" => s -> (; s..., extra = 1),
        "prior work field is invalid" => put(NaN, prior..., 1),
        "fails original Gauss" => put(x -> 2x, prior..., 1),
        "last step chronology differs" => put(raise, STEP..., :step_after),
        "last step interval is invalid" => put(1e-9, STEP..., :time_before),
        "step exact scalars are invalid" => put(INFINITE, STEP..., :kick_work),
        "step work identities differ" => put(raise, STEP..., :kick_work),
        "its ending physical state" =>
            put(raise, STEP..., :kinetic_before) ∘ put(raise, STEP..., :kinetic_after),
        "crossing receipt is invalid" => passed(1 // 2, 1),
        "crossing receipt is invalid" => passed(3 // 2, 2),
        "step work differs from its original rows" => work ∘ defects,
        "electrode voltage energy is invalid" => put(raise, :electrode_regrid_offset),
        "electrode work differs from the voltage ledger" =>
            put(raise, :initial_electrode_voltage_energy) ∘ put(lower, :initial_energy),
    )
    check_record(
        H._ace_payload_arrays,
        static,
        :current,
        (),
        "exact-type vectors/scalars" => put(x -> [merge(p, (; q = 1)) for p in x], :species),
        "saved solve receipt type differs" => put(nothing, :last_solve_report),
        "saved step receipt type differs" => put(1, :last_step_report),
        "saved prior work field type differs" => put(1, :prior_electrode_phi),
        "saved transport type differs" => put(1, :transport),
    )
    cells, st = put(((0, 1), (1, 2)), :refinements)(static[1].current), static[2][1]
    @test_throws "require canonical Int tuples" H._ace_prepare_payload(st, cells)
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
        # Both values are right, but they share memory.
        "storage roles overlap" =>
            s -> put(s.material_series.regrid.material, latest..., :before_material)(s),
    )
    parts = (:prefix,), (:latest,), (:latest, :report), (:regrid,)
    check_record(H._ace_material_series_arrays, repeated, SERIES, parts)
    # Files of versions 11 and 16 hold other records.
    series, st = repeated[1].material_series, repeated[2][1]
    @test_throws "schema has material history" H._ace_series_arrays(series, st; composed = false)
    @test_throws "profile format differs" H._ace_material_series_arrays(series, st; composed = true)
end

@testset "A dielectric fills the box and leaves it, and then the voltage vanishes" begin
    changes = (; ε = 2.0), :step, 17, (; ε = 1.0), :split, (; c = 0.0), :step, 18
    filled, grounded = follow((; c = 0.25), changes...)
    material, voltage = (PROFILE, :first_vacuum_transition), (PROFILE, :first_corner_transition)
    refuse(
        filled,
        "corner history differs" => label(18),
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
        "series epoch differs" => put(3, PROFILE, :regrid, :transition_count),
        "vacuum witness differs from the first crossing" =>
            put(1, PROFILE, :regrid, :transition_count),
        "corner witness differs from the first crossing" =>
            put(0, PROFILE, :regrid, :transition_count) ∘
            put((; count = 1, fallback_after = false), voltage...),
        "its boundary epoch" => put((0.0, 0.0, 0.0, 9.0), PROFILE, :regrid, :corners),
        "transition differs from the fixed clock" => put(1 / 32, PROFILE, :latest, :last_dt),
        "next boundary transition differ" =>
            put(raise, PROFILE, :regrid, :before, :species, 1, :id, 1),
    )
end

@testset "Another mesh changes the charge of the plates around two materials" begin
    # The materials form a checkerboard. No particle carries a charge, so that the voltages times
    # the charges of the plates are twice the energy of the field, on every mesh.
    plates = merge(START, (; walls = PLATES, γ = 0.5))
    ε = [floor(x) == floor(y) ? 1 : 9 for (x, y) in box(plates).lower]
    st, species = model(merge(plates, (; ε)))
    regrid!(st, species, box(plates, FINE))
    result = composite_electrostatic_diagnostics(st, species)
    electrode, change = result.electrode, result.mesh_work
    @test near(electrode.weighted_reaction_pairing, 2 * result.field_energy)
    @test near(electrode.regrid_reaction_change, 2change) && change > 0.01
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
    check_calls(
        st,
        species,
        () -> set_neumann_flux!(st, species, nothing),
        () -> set_electrode_corners!(st, species, nothing),
        () -> set_electrostatic_boundary_profiles!(st, species, nothing, nothing),
        () -> set_dielectric_permittivity!(st, species, 3),
    )
    regions = st._configuration.dielectric_regions
    reverse!(regions)
    @test_throws "dielectric material regions changed" step!(st, species, 1 / 16)
    pop!(regions)
    @test_throws "dielectric material region inventory changed" step!(st, species, 1 / 16)
end
