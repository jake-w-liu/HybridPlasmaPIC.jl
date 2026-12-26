#!/usr/bin/env julia
#
# Case 41: a perpendicular shock between a reflecting wall and a reservoir of the open Hall model,
# with resistivity. Compare the profiles with PerpShock and check the jump conditions of mass,
# magnetic flux and momentum. Repeat the reference with the same exterior
# resistive flux while retaining its independent three-point Laplacian.

if !isdefined(@__MODULE__, :_open_shock_campaign)
    include(joinpath(@__DIR__, "campaign.jl"))
end

case_41_open_hall_shock(
    artifact_dir::AbstractString;
    settings = (; _OPEN_SHOCK_SETTINGS.resistive),
    seeds = (; resistive = 1:4),
) = _open_shock_campaign(
    "41_open_hall_shock",
    artifact_dir;
    settings,
    seeds,
    reference_kind = "separate_model",
    reference = "PerpShock with a different resistive boundary flux, and the jump conditions",
)

VALIDATION_CASE = ValidationCase(
    id = "41_open_hall_shock",
    default = false,
    description = "Resistive shock of the open Hall model between a wall and a reservoir.",
    runner = case_41_open_hall_shock,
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
