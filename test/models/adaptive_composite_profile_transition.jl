# Adaptive electrostatic particles while the voltages change between the steps.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/composite_profiles.jl")

const SERIES, VOLTAGE = :neumann_series, :electrode_transition

@testset "A voltage appears after a regrid and changes" begin
    changes = (; c = 0.5), :step, 18, (; c = -0.25), :step
    remeshed, _ = follow((;), :step, :split, 19, changes...)
    WITNESS, INVENTORY = :regrid_witness, (RECEIPT, :after_inventory)
    outside = put(raise, INVENTORY..., :background) ∘ put(lower, INVENTORY..., :free_conductor)
    refuse(
        remeshed,
        "checkpoint family/schema/phase" => put(1, :schema_version),
        "physical payload layout differs" => put(x -> x[1:1], :current, :species),
        "particle component sizes differ" => put(empty, :current, :species, 1, :weight),
        "refinement order is not canonical" => put(reverse, :current, :refinements),
        "saved potential is invalid" => put(NaN, :current, :phi, 1),
        "does not match original represented field" => put(phi -> 2phi, :current, :phi),
        "phase types or bounds differ" => put(-1, :regrid_count),
        "must retain positive duration" => put(0.0, :last_dt),
        "epoch origin is inconsistent" => put(0, :epoch_start_step),
        "remesh witness has an incompatible phase" => put(0, :regrid_count),
        "cumulative energy ledger differs" => put(raise, :initial_energy),
        "has stale prior history" => put(0, :epoch_start_step) ∘ put(0.0, :epoch_start_time),
        "retained history epoch/global clock differs" => put(1, :history, :epoch_start_step),
        "retained ending particles differ" => put(raise, :history, :state, :species, 1, :id, 1),
        "profiles differ from their static phase" => put(1, WITNESS, :transition_count),
        "witness differs from its receipt" => put(NaN, WITNESS, :after_phi, 1),
        "endpoint differs from the current state" => put(x -> 2x, WITNESS, :after_phi, 1),
        "regrid receipt chronology differs" => put(raise, RECEIPT, :regrid),
        "regrid receipt has the wrong epoch" => put(0, RECEIPT, :step),
        "regrid topology receipt differs" => put(raise, RECEIPT, :before_leaves),
        "mesh-work receipt differs" => put(raise, RECEIPT, :mesh_work),
        "inventory schema differs" => put(x -> x[1:8], INVENTORY..., :strata),
        "inventory identities differ" => put(raise, INVENTORY..., :inside),
        "inventory identities differ" => put(raise, RECEIPT, :before_inventory, :inside),
        "changed physical source inventory" => outside ∘ put(lower, INVENTORY..., :net_wall),
        "ending receipt differs" => WARMER,
        "differs from its signed mesh ledger" => REMESHED,
    )
    check_record(H._ace_regrid_witness_arrays, remeshed, WITNESS, ((:before,),))
    st, species = remeshed[2]
    st._history = nothing
    @test_throws "lost its preceding physical payload" step!(st, species, 0)
end

@testset "Voltages change between steps" begin
    # Two changes at the same time, once with a new mesh in between.
    follow((; c = 0.25), (; c = 0.5), :split, (; c = 0.125), :step)
    follow((; c = 0.25), :step, (; c = 0.5), (; c = 0.125), :step)
    changes = (; c = 0.5), 12, :step, 12, (; c = 0.125), :step
    isolated, _ = follow((; c = 0.25), :step, :step, changes...)
    before, last_work = (VOLTAGE, :before, :state), :last_electrode_work
    defect(name) = put(lower, before..., :last_step_report, name)
    refuse(
        isolated,
        "transition work must be finite" => put(INFINITE, VOLTAGE, :report, :neumann_work),
        "voltage profile is invalid" => put((0.0, 0.0, 0.0, 2.0), VOLTAGE, :before_corners),
        "transition clock layout differs" => put(1, VOLTAGE, :before, :epoch_start_step),
        "clock differs from fixed replay" => put(1 / 8, VOLTAGE, :before, :last_dt),
        # The rounded sum with the duration is still the time after the step.
        "step starts off clock" => put(prevfloat, before..., :last_step_report, :time_before),
        "ending potential is invalid" => put(NaN, VOLTAGE, :after_phi, 1),
        "does not match original represented field" =>
            put(raise, VOLTAGE, :after_solve_report, :max_residual),
        "transition work differs" => put(raise, VOLTAGE, :report, :residual_work),
        "changed the particle state" => put(raise, before..., :species, 1, :id, 1),
        "chronology differs" => put(0, :epoch_start_step) ∘ put(0.0, :epoch_start_time),
        "has mesh accounting/origin" => REMESHED,
        "saved electrode work must be finite" => put(INFINITE, :current, last_work),
        "electrode energy or last work differs" => put(raise, :current, last_work),
        "electrode work differs from the stored path" =>
            put(raise, before..., last_work) ∘ defect(:trajectory_defect) ∘ defect(:total_defect),
    )
    check_record(
        H._ace_electrode_transition_arrays,
        isolated,
        VOLTAGE,
        ((:before,), (:report,)),
        "voltage transition lacks corner profiles" => put(nothing, :before_corners),
        "voltage ending field layout differs" => put(nothing, :after_phi),
    )
end

@testset "A program changes the voltage after given steps" begin
    program = Dict(0 => 0.25, 1 => 0.5, 3 => -0.25)
    operations = :split, 22, :step, :step, :step, 22, :step
    _, programmed = follow((; c = 0.25), operations...; program)
    knot, later = (SERIES, :regrid), (0.0, 0.0, 0.0, 2.0)
    epoch, report = (:history, :epoch_start_time), (:history, :state, :last_step_report)
    refuse(
        programmed,
        "program checkpoint phase differs" => put(-1, :step),
        "transition differs from its program" => put(3, SERIES, :count),
        "drift uses the wrong electrode knot" => put(0, :history, :transition_count),
        "remesh uses the wrong electrode knot" =>
            put(1, knot..., :transition_count) ∘ put(later, knot..., :corners),
        "step start differs from the fixed clock" => put(prevfloat, report..., :time_before),
        "retained epoch start differs" =>
            put(nextfloat, epoch...) ∘ put(nextfloat, report..., :epoch_start_time),
        "first remesh differs from its seed energy" => SEEDED,
        "its original solve" => put(raise, SERIES, :latest, :after_solve_report, :iterations),
        "its original solve" =>
            put(raise, SERIES, :latest, :before, :last_solve_report, :iterations),
        "its original solve" => put(raise, knot..., :after_solve_report, :iterations),
        "its original solve" => put(raise, knot..., :before, :last_solve_report, :iterations),
    )
    st, species = programmed[2]
    operation = () -> set_electrode_corners!(st, species, later)
    check_rejected(operation, "program fixes its boundary and material", st, species)
end
