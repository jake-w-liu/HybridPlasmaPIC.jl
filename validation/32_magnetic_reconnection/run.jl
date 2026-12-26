#!/usr/bin/env julia
#
# Magnetic reconnection: the tearing mode of a Harris current sheet, driven in the 2-D
# hybrid model. Its field lines break only through resistivity, hyperresistivity or electron
# inertia, and flux_law.jl compares the reconnected flux with all three. A periodic double-Harris
# equilibrium (B_x(y)=B0[tanh((y-y1)/λ)-tanh((y-y2)/λ)-1], pressure-balanced Harris
# density carried by per-particle weights, sheet current carried by the electron fluid)
# is perturbed with a divergence-free flux-function seed. The mode is followed by the
# coherent m=1 power of B_y (rfft along x), which isolates it from broadband particle noise
# but also contains the ideal deformation of the sheet. Tearing-unstable when kx·λ<1 (Furth-Killeen-Rosenbluth
# 1963); with sheet=false (uniform B_x) there is no free energy and the mode stays flat.

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_flux_law_rows)
    include("flux_law.jl")
end
if !isdefined(@__MODULE__, :_force_free_rows)
    include("force_free.jl")
end
using HybridPlasmaPIC

# reconnection_growth returns the valid prefix if the field becomes nonfinite.
function _flux_growth_check(name, result, steps)
    valid = all(isfinite, (result.m1_0, result.m1_max, result.growth)) && result.m1_0 > 0
    defect = valid ? abs(result.nsamples - steps) : Inf
    return ("$(name)_complete_history", result.nsamples, steps, "absolute", defect, 0.0)
end

function case_32_magnetic_reconnection(artifact_dir::AbstractString)
    id = "32_magnetic_reconnection"
    cfg = (
        Nx = 64,
        Ny = 128,
        Lx = 25.6,
        Ly = 25.6,
        nppc = 40,
        dt = 0.015,
        nsteps = 400,
        NB = 4,
        seed = 1,
        η = 0.005,
    )
    u = reconnection_growth(; sheet = true, cfg...)    # tearing-unstable Harris sheet
    s = reconnection_growth(; sheet = false, cfg...)   # uniform B_x (no free energy)

    unstable_grows = max(0.0, 3.0 - u.growth)          # sheet m=1 grows ≥3× (measured ~13×)
    stable_quiet = max(0.0, s.growth - 2.0)            # uniform m=1 stays ≤2× (measured ~1.1×)
    threshold_ok = (u.tearing_theory && !s.tearing_theory) ? 0.0 : 1.0
    separation = u.growth / max(s.growth, eps(Float64))
    separation_error = max(0.0, 5.0 - separation)

    artifact = joinpath(artifact_dir, "$(id).csv")
    rows = (
        _flux_growth_check("sheet", u, cfg.nsteps),
        _flux_growth_check("uniform", s, cfg.nsteps),
        ("reconnection_tearing_mode_grows", u.growth, 3.0, "margin", unstable_grows, 0.0),
        ("reconnection_no_sheet_stays_flat", s.growth, 2.0, "margin", stable_quiet, 0.0),
        (
            "reconnection_tearing_threshold_matches_theory",
            threshold_ok,
            0.0,
            "absolute",
            threshold_ok,
            0.0,
        ),
        (
            "reconnection_sheet_vs_uniform_m1_power_separation",
            separation,
            5.0,
            "margin",
            separation_error,
            0.0,
        ),
    )
    _write_metric_csv(artifact, rows)
    modes = _metric_rows_to_results(
        id = id,
        category = "kinetic_instability",
        reference_kind = "analytic",
        reference = "Harris-sheet tearing instability, unstable ⇔ kx·λ<1 (Furth-Killeen-Rosenbluth 1963)",
        rows = rows,
        artifact = artifact,
        notes = "The m=1 magnetic power must grow at least five times as much in the sheet as in the uniform control. Both runs use resistivity 0.005.",
    )

    decay_rows = _force_free_rows(artifact_dir, id)
    decay_artifact = joinpath(artifact_dir, "$(id)_force_free.csv")
    _write_metric_csv(decay_artifact, decay_rows)
    decay = _metric_rows_to_results(
        id = id,
        category = "reconnection",
        reference_kind = "analytic",
        reference = "Exponential decay of a force-free eigenmode of curl",
        rows = decay_rows,
        artifact = decay_artifact,
        notes = "The analytic mode predicts flux, electric field, magnetic energy and ion velocity at two step sizes.",
    )
    flux_rows = _flux_law_rows(artifact_dir, id)
    flux_artifact = joinpath(artifact_dir, "$(id)_flux.csv")
    _write_metric_csv(flux_artifact, flux_rows)
    flux = _metric_rows_to_results(
        id = id,
        category = "reconnection",
        reference_kind = "analytic_balance",
        reference = "Ohm's law at the X and O points, where the field in the plane vanishes",
        rows = flux_rows,
        artifact = flux_artifact,
        notes = "The same sheet supplies the magnetic flux, current and electric field. The checks separate the residuals of Faraday's law and Ohm's law.",
    )
    return vcat(modes, decay, flux)
end

VALIDATION_CASE = ValidationCase(
    id = "32_magnetic_reconnection",
    default = false,
    description = "Harris-sheet reconnection on the 2-D hybrid engine: tearing mode, and reconnected flux from resistivity, hyperresistivity and electron inertia.",
    runner = case_32_magnetic_reconnection,
)

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_case_main(
            VALIDATION_CASE,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
