# Adaptive electrostatic particles while the mesh, the voltages and the flux through insulated
# walls change between the steps.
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
        "lost its preceding physical payload" => put(nothing, :history),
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
        "changed physical source inventory" => outside ∘ put(lower, INVENTORY..., :net_wall),
        "ending receipt differs" => WARMER,
        "differs from its signed mesh ledger" => REMESHED,
    )
end

@testset "Voltages change between steps on one mesh" begin
    isolated = only(follow((; c = 0.25), :step, :step, (; c = 0.5), 12, (; c = 0.125), :step))
    before, last_work = (VOLTAGE, :before, :state), :last_electrode_work
    defect(name) = put(lower, before..., :last_step_report, name)
    refuse(
        isolated,
        "voltage transition lacks corner profiles" => put(nothing, VOLTAGE, :before_corners),
        "voltage ending field layout differs" => put(nothing, VOLTAGE, :after_phi),
        "transition work must be finite" => put(INFINITE, VOLTAGE, :report, :neumann_work),
        "voltage profile is invalid" => put((0.0, 0.0, 0.0, 2.0), VOLTAGE, :before_corners),
        "transition clock layout differs" => put(1, VOLTAGE, :before, :epoch_start_step),
        "clock differs from fixed replay" => put(1 / 8, VOLTAGE, :before, :last_dt),
        # The rounded sum with the duration is still the time after the step.
        "step starts off clock" => put(prevfloat, before..., :last_step_report, :time_before),
        "ending potential is invalid" => put(NaN, VOLTAGE, :after_phi, 1),
        "transition work differs" => put(raise, VOLTAGE, :report, :residual_work),
        "changed the particle state" => put(raise, before..., :species, 1, :id, 1),
        "chronology differs" => put(0, :epoch_start_step) ∘ put(0.0, :epoch_start_time),
        "has mesh accounting/origin" => REMESHED,
        "saved electrode work must be finite" => put(INFINITE, :current, last_work),
        "electrode energy or last work differs" => put(raise, :current, last_work),
        "electrode work differs from the stored path" =>
            put(raise, before..., last_work) ∘ defect(:trajectory_defect) ∘ defect(:total_defect),
    )
end

@testset "A program changes the voltage after given steps" begin
    program = Dict(0 => 0.25, 1 => 0.5, 3 => -0.25)
    programmed = only(follow((; c = 0.25), :split, :step, :step, :step, 22, :step; program))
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
    )
    st, species = programmed[2]
    operation = () -> set_electrode_corners!(st, species, later)
    check_rejected(operation, "program fixes its boundary and material", st, species)
end

# An explicit profile without any flux. The model then holds no profile.
closed(flux) = map(pair -> map(face -> zero.(face), pair), flux)

@testset "Voltage and flux change together between two plates" begin
    changes = (; γ = -0.25, d = [0.0, 0.5]), :step, :split, 13, (; γ = 0.5, d = [0.0, -0.25]), :step
    joint = only(follow((; walls = PLATES, γ = 0.25, d = [0.0, 0.25]), :step, changes...))
    latest, regrid = (SERIES, :latest), (SERIES, :regrid)
    strata = (RECEIPT, :after_inventory, :strata)
    # The state before the change becomes the state after it.
    function unchanged(s)
        after = s.neumann_series.latest
        flux, voltages = put(after.after_flux, latest..., :before_flux), after.after_corners
        report = put(after.after_solve_report, latest..., :before, :last_solve_report)
        potential = put(copy(after.after_phi), latest..., :before, :phi)
        return (flux ∘ put(voltages, latest..., :before_corners) ∘ report ∘ potential)(s)
    end
    refuse(
        joint,
        "work prefix must be finite" => put(INFINITE, SERIES, :prefix, :residual_work),
        "count or work prefix differs" => put(0, SERIES, :count),
        "series work receipt differs" => put(INFINITE, latest..., :report, :residual_work),
        "regrid profile count differs" => put(9, regrid..., :transition_count),
        "Neumann profile type differs" => put(1, latest..., :before_flux),
        "field witness has an invalid layout" => put(nothing, latest..., :after_phi),
        "requires active corner voltages" => put(nothing, :history, :electrode_corners),
        "historical profile layout differs" => put(x -> x[keys(x)[1:6]], :history),
        "lost its regrid receipt" => put(0, :regrid_count),
        "an invalid profile count" => put(9, :history, :transition_count),
        "wrong active boundary profile" => put((0.0, 9.0, 0.0, 9.0), :history, :electrode_corners),
        "lost its Neumann series epoch" => put(0, regrid..., :transition_count),
        "noncanonical corners" => put((-0.0, 1.0, 0.0, 1.0), latest..., :before_corners),
        "Neumann profile is noncanonical" => put(closed, latest..., :before_flux),
        "has a step/time change" => put(3 / 32, :epoch_start_time),
        "series differs from the fixed clock" => put(1 / 32, latest..., :last_dt),
        "historical ending potential is invalid" => put(NaN, latest..., :after_phi, 1),
        "series work differs from replay" => trade(latest...),
        "replay changed particle state" => put(raise, regrid..., :before, :species, 1, :id, 1),
        "changed its ending field" => put(raise, regrid..., :after_solve_report, :iterations),
        "boundary witness has no profile change" => unchanged,
        "axis has wall-tail charge" => put(raise, strata..., 1) ∘ put(lower, strata..., 2),
    )
end

@testset "The flux through insulated walls changes" begin
    changes = (; b = 0.0), 11, :step, :join, (; d = [0.5, -0.25]), :step
    start = (; walls = INSULATED, b = 0.5, d = [0.25, 0.5])
    static, changed = follow(start, :step, :step, 7, :split, changes...)
    report = (:current, :last_step_report)
    refuse(
        static,
        "background density requires original Q" => put(0.0, :current, :background_density),
        "bound background density differs" => put(raise, :current, :background_density),
        "times differ from the fixed step count" =>
            put(prevfloat, :time) ∘ put(prevfloat, report..., :time_after) ∘
            put(t -> prevfloat(t, 2), report..., :time_before),
    )
    refuse(
        changed,
        "preceding boundary profile" => put(closed, :history, :neumann_flux),
        "replay changed particle state" =>
            put(raise, SERIES, :latest, :before, :species, 1, :id, 1),
        "inventory schema/closure differs" => put(raise, RECEIPT, :after_inventory, :particle),
        "legacy regrid evidence differs" => put(1, SERIES, :regrid, :transition_count),
        "old regrid endpoint differs" => WARMER,
    )
    # The total flux belongs to the charge in the box, which stays.
    st, species = static[2]
    more = ((1, 1), (0, 0))
    operation = () -> set_neumann_flux!(st, species, more)
    check_rejected(operation, "changed total outward displacement", st, species)
    both = () -> set_electrostatic_boundary_profiles!(st, species, more, nothing; permittivity = 2)
    check_rejected(both, "must preserve total outward displacement", st, species)
end
