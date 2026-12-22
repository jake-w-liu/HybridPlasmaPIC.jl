# Adaptive electrostatic particles while the flux through insulated walls changes between the
# steps, also together with voltages.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/composite_profiles.jl")

const SERIES = :neumann_series
# An explicit profile without any flux. The model then holds no profile.
closed(flux) = map(pair -> map(face -> zero.(face), pair), flux)

@testset "Voltage and flux change alone and together between two plates" begin
    changes = :split, (; d = [0.0, 0.5]), :step, (; γ = -0.25), :step, :join
    later = 13, (; γ = 0.5, d = [0.0, -0.25]), :step
    joint = only(follow((; walls = PLATES, γ = 0.25, d = [0.0, 0.25]), changes..., later...))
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
        "historical profile layout differs" => put(x -> x[keys(x)[1:6]], :history),
        "lost its regrid receipt" => put(0, :regrid_count) ∘ put(0, latest..., :regrid_count),
        "an invalid profile count" => put(9, :history, :transition_count),
        "wrong active boundary profile" => put((0.0, 9.0, 0.0, 9.0), :history, :electrode_corners),
        "lost its Neumann series epoch" => put(0, regrid..., :transition_count),
        "noncanonical corners" => put((-0.0, 1.0, 0.0, 1.0), latest..., :before_corners),
        "Neumann profile is noncanonical" => put(closed, latest..., :before_flux),
        "has a step/time change" => put(3 / 32, :epoch_start_time),
        "series differs from the fixed clock" => put(1 / 32, latest..., :last_dt),
        "historical ending potential is invalid" => put(NaN, latest..., :after_phi, 1),
        "does not match original represented field" =>
            put(raise, latest..., :after_solve_report, :max_residual),
        "series work differs from replay" => trade(latest...),
        "replay changed particle state" => put(raise, regrid..., :before, :species, 1, :id, 1),
        "changed its ending field" => put(raise, regrid..., :after_solve_report, :iterations),
        "boundary witness has no profile change" => unchanged,
        "axis has wall-tail charge" => put(raise, strata..., 1) ∘ put(lower, strata..., 2),
    )
    check_record(
        H._ace_series_arrays,
        joint,
        SERIES,
        ((:prefix,), (:latest,), (:latest, :report), (:regrid,)),
        "Neumann profile type differs" => put(1, :latest, :before_flux),
        "field witness has an invalid layout" => put(nothing, :latest, :after_phi),
        "requires active corner voltages" => put(nothing, :latest, :before_corners),
    )
end

@testset "The flux through insulated walls changes" begin
    start = (; walls = INSULATED, b = 0.5, d = [0.25, 0.5])
    static, changed = follow(start, :step, :step, 7, :split, (; b = 0.0), 11, :step, :join)
    report = (:current, :last_step_report)
    refuse(
        static,
        "bound background density differs" => put(raise, :current, :background_density),
        "times differ from the fixed step count" =>
            put(prevfloat, :time) ∘ put(prevfloat, report..., :time_after) ∘
            put(t -> prevfloat(t, 2), report..., :time_before),
    )
    rounded = "background density requires original Q" => put(0.0, :background_density)
    check_record(H._ace_payload_arrays, static, :current, (), rounded)
    refuse(
        changed,
        "preceding boundary profile" => put(closed, :history, :neumann_flux),
        "replay changed particle state" =>
            put(raise, SERIES, :latest, :before, :species, 1, :id, 1),
        "inventory schema/closure differs" => put(raise, RECEIPT, :after_inventory, :particle),
        "legacy regrid evidence differs" => put(1, SERIES, :regrid, :transition_count),
        "an invalid profile count" => put(1, :history, :transition_count),
        "old regrid endpoint differs" => WARMER,
    )
    check_record(H._ace_series_arrays, changed, SERIES, ((:latest,), (:latest, :report)))
    # In a file of version 13, this record would also hold voltages.
    series, st = changed[1].neumann_series, changed[2][1]
    @test_throws "differs from its schema" H._ace_series_arrays(series, st; composed = true)
    # The total flux belongs to the charge in the box, which stays.
    st, species = static[2]
    more = ((1, 1), (0, 0))
    operation = () -> set_neumann_flux!(st, species, more)
    check_rejected(operation, "changed total outward displacement", st, species)
    both = () -> set_electrostatic_boundary_profiles!(st, species, more, nothing; permittivity = 2)
    check_rejected(both, "must preserve total outward displacement", st, species)
end
