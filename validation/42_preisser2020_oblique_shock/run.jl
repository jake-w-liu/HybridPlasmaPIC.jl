#!/usr/bin/env julia
#
# Case 42: the shocks of Preisser et al. (2020) with protons and He++, whose inflow field has 65
# degrees to the normal. The open Hall model repeats them on the published cells, and once each
# with a shorter step and a wider plane. The published profiles are the reference.

if !isdefined(@__MODULE__, :_oblique_campaign)
    include(joinpath(@__DIR__, "campaign.jl"))
end

case_42_preisser2020_oblique_shock(
    artifact_dir::AbstractString;
    runs = _OBLIQUE_RUNS[(:base, :steps, :width, :ten_percent)],
    options...,
) = _oblique_campaign(
    "42_preisser2020_oblique_shock",
    artifact_dir;
    runs,
    published = (base = 1, ten_percent = 10),
    options...,
)

VALIDATION_CASE = ValidationCase(
    id = "42_preisser2020_oblique_shock",
    default = false,
    description = "Oblique shock with protons and He++ against published simulation data.",
    runner = case_42_preisser2020_oblique_shock,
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
