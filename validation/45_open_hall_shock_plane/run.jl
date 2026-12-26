#!/usr/bin/env julia
#
# Case 45: the shock of case 41 in a plane, with the field in the plane, the whole Hall term and no
# resistivity. It must obey the jump conditions of mass, magnetic flux and momentum.

if !isdefined(@__MODULE__, :_open_shock_campaign)
    include(joinpath(@__DIR__, "..", "41_open_hall_shock", "campaign.jl"))
end

const _PLANE_SHOCK_SEEDS = 1:3

case_45_open_hall_shock_plane(
    artifact_dir::AbstractString;
    settings = (; _OPEN_SHOCK_SETTINGS.hall),
    seeds = (; hall = _PLANE_SHOCK_SEEDS),
    measure = _open_shock_runs,
) = _open_shock_campaign(
    "45_open_hall_shock_plane",
    artifact_dir;
    settings,
    seeds,
    measure,
    reference_kind = "conservation_law",
    reference = "Jump conditions of mass, magnetic flux and momentum",
)

VALIDATION_CASE = ValidationCase(
    id = "45_open_hall_shock_plane",
    default = false,
    description = "Shock of the open Hall model in a plane with the whole Hall term.",
    runner = case_45_open_hall_shock_plane,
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
