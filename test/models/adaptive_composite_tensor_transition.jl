# Adaptive electrostatic particles in a material with principal directions that changes between
# the steps.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/composite_profiles.jl")

const TRANSITION, PROFILE = :material_transition, :profile_series

@testset "A material with principal directions turns the field" begin
    start, turned = (; walls = INSULATED, d = [0.25, 0.5]), (; ε = [3.0 -1; -1 2])
    operations = 9, :step, turned, (; d = [0.5, -0.25]), :split, 16, :step
    _, joint = follow((; start..., ε = [2.0 1; 1 3]), operations...)
    latest = (PROFILE, :latest)
    refuse(
        joint,
        "vacuum history differs from its schema" => label(17),
        "historical material region layout" => put(empty, latest..., :before_material),
        "material regions are noncanonical" => put(reverse, latest..., :before_material),
        "and next regrid differ" => put(raise, PROFILE, :regrid, :before, :species, 1, :id, 1),
    )
    check_record(
        H._ace_material_series_arrays,
        joint,
        PROFILE,
        (),
        "inconsistent electrode ownership" => put((0.0, 0.0, 0.0, 1.0), :latest, :before_corners),
        "saved material region layout" => put(nothing, :latest, :before_material),
    )
    operations = 8, (; ε = [1.0 0; 0 3]), 14, :step, 14, (; ε = [2.0 0; 0 1]), :step
    _, initial = follow((; start..., ε = [2.0 0; 0 0.5]), operations...)
    vacuum(ε) = map(x -> one.(x), ε)
    refuse(
        initial,
        "transition work must be finite" => put(INFINITE, TRANSITION, :report, :cross),
        "requires one fixed hierarchy" => put(1, :regrid_count),
        "dielectric material is noncanonical" => put(vacuum, TRANSITION, :before_permittivity),
        "transition has physical history" => put(1.0, TRANSITION, :before, :last_dt),
        "transition seed energy differs" => put(raise, :initial_energy),
        "its original solve" =>
            put(raise, TRANSITION, :before, :state, :last_solve_report, :iterations),
        "ending dielectric field differs" => put(x -> 2x, TRANSITION, :after_phi, 1),
        "transition work differs" => put(raise, TRANSITION, :report, :cross),
        "differs from its transition" =>
            put(raise, TRANSITION, :before, :state, :species, 1, :id, 1),
        "clock must be zero" => put(1.0, :last_dt),
        "physical history is not empty" => REMESHED,
    )
    check_record(
        H._ace_material_transition_arrays,
        initial,
        TRANSITION,
        ((:before,), (:report,)),
        "material layout differs" => put(nothing, :after_phi),
    )
end
