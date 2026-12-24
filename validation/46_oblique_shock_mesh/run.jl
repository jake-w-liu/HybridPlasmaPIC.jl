#!/usr/bin/env julia
#
# Case 46: the shock of case 42 with 1% of He++ on cells of half the width, which takes too long
# beside the other runs. It is compared with the same shock on the published cells and with the
# published profiles.

if !isdefined(@__MODULE__, :_oblique_campaign)
    include(joinpath(@__DIR__, "..", "42_preisser2020_oblique_shock", "campaign.jl"))
end

case_46_oblique_shock_mesh(
    artifact_dir::AbstractString;
    runs = _OBLIQUE_RUNS[(:base, :mesh)],
    options...,
) = _oblique_campaign(
    "46_oblique_shock_mesh",
    artifact_dir;
    runs,
    published = (; mesh = 1),
    options...,
)

VALIDATION_CASE = ValidationCase(
    id = "46_oblique_shock_mesh",
    default = false,
    description = "Oblique shock of case 42 on a finer mesh.",
    runner = case_46_oblique_shock_mesh,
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
