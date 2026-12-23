#!/usr/bin/env julia
#
# Phase-1 kinetic instability: the electromagnetic ion-cyclotron (EMIC) anisotropy
# instability — the T_⊥ > T_∥ counterpart of the firehose (case 29), driven on the
# hybrid engine. Anisotropic bi-Maxwellian ions in a uniform B₀ = x̂. With
# A = T_⊥/T_∥ − 1 and β_∥ = 2 T_∥, the plasma is EMIC-unstable when A > 0.43/β_∥^0.43
# (Gary 1993). Above threshold the transverse δB_⊥ grows; below it stays at noise.

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_anisotropic_growth_rows)
    include(joinpath(@__DIR__, "..", "anisotropic_growth.jl"))
end
using HybridPlasmaPIC

function case_30_ion_cyclotron_instability(artifact_dir::AbstractString)
    id = "30_ion_cyclotron_instability"
    cfg = (N = 128, Lx = 25.6, nppc = 200, nsteps = 1600, dt = 0.02, seed = 1)
    u = ion_cyclotron_growth(; vth_par = 0.4, vth_perp = 1.3, cfg...)   # A=9.6 (unstable)
    s = ion_cyclotron_growth(; vth_par = 0.8, vth_perp = 0.9, cfg...)   # A=0.27 (sub-threshold)

    unstable_grows = max(0.0, 0.05 - u.ratio_max)
    stable_quiet = max(0.0, s.ratio_max - 0.02)
    threshold_ok = (u.unstable_theory && !s.unstable_theory) ? 0.0 : 1.0
    separation = u.ratio_max / max(s.ratio_max, eps(Float64))
    separation_error = max(0.0, 100.0 - separation)

    artifact = joinpath(artifact_dir, "$(id).csv")
    rows = (
        ("emic_unstable_transverse_growth", u.ratio_max, 0.05, "margin", unstable_grows, 0.0),
        ("emic_sub_threshold_stays_at_noise", s.ratio_max, 0.0, "margin", stable_quiet, 0.0),
        ("emic_threshold_matches_theory", threshold_ok, 0.0, "absolute", threshold_ok, 0.0),
        (
            "emic_unstable_vs_stable_energy_separation",
            separation,
            100.0,
            "margin",
            separation_error,
            0.0,
        ),
    )
    _write_metric_csv(artifact, rows)
    saturation = _metric_rows_to_results(
        id = id,
        category = "kinetic_instability",
        reference_kind = "analytic",
        reference = "EMIC threshold A > 0.43/β_∥^0.43 (Gary 1993, Theory of Space Plasma Microinstabilities)",
        rows = rows,
        artifact = artifact,
        notes = "The unstable EMIC case must grow well above noise, the sub-threshold control must stay quiet, and the measured energy separation must exceed 100x.",
    )

    # Growth of single waves, each run for about ten growth times: name, thermal speeds along and
    # across the field, wavenumber, duration.
    waves = (
        ("wave_k0.5", 0.4, 1.3, 0.5, 30.0),
        ("wave_k0.8", 0.4, 1.3, 0.8, 20.0),
        ("wave_k1.4", 0.4, 1.3, 1.4, 20.0),
        ("weaker_k0.8", 0.4, 0.9, 0.8, 46.0),
    )
    growth_rows = _anisotropic_growth_rows(artifact_dir, id, waves; refined = "wave_k0.8")
    growth_artifact = joinpath(artifact_dir, "$(id)_growth.csv")
    _write_metric_csv(growth_artifact, growth_rows)
    growth = _metric_rows_to_results(
        id = id,
        category = "kinetic_instability",
        reference_kind = "independent_linear_equations",
        reference = "Roots of the linear Vlasov equation for bi-Maxwellian ions and massless electrons",
        rows = growth_rows,
        artifact = growth_artifact,
        notes = "The rates come from fits to the complex history of one seeded wave.",
    )
    return vcat(saturation, growth)
end

VALIDATION_CASE = ValidationCase(
    id = "30_ion_cyclotron_instability",
    default = false,
    description = "EMIC (T_⊥>T_∥) ion-cyclotron instability on the hybrid engine (grows above Gary threshold, quiet below).",
    runner = case_30_ion_cyclotron_instability,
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
