#!/usr/bin/env julia
#
# Magnetic field of the shock in the frame of the front, from the means that run.jl writes: the
# open Hall model and the separate model with resistivity, and the plane with the whole Hall term.

if !isdefined(@__MODULE__, :_save_pdf)
    include(joinpath(@__DIR__, "..", "plot_common.jl"))
end

function plot_41_open_hall_shock(artifact_dir::AbstractString)
    rows = _read_csv(joinpath(artifact_dir, "41_open_hall_shock_profiles.csv"))
    filter!(r -> r["observable"] == "Bz", rows)
    labels = [
        "separate_model" => "PerpShock",
        "resistive_mesh" => "open Hall, resistive",
        "hall_mesh" => "open Hall, plane",
    ]
    curves = [filter(r -> r["code"] == code, rows) for (code, _) in labels]
    found = findall(!isempty, curves)
    isempty(found) && return nothing
    fig = PlotlySupply.plot_scatter(
        [_num(r["x_from_front_di"]) for r in curves[first(found)]],
        [[_num(r["mean"]) for r in curve] for curve in curves[found]];
        title = "Perpendicular shock between a wall and a reservoir",
        xlabel = "distance from the front / d_i",
        ylabel = "main magnetic field / B0",
        legend = last.(labels[found]),
        show = false,
    )
    return _save_pdf(joinpath(artifact_dir, "41_open_hall_shock.pdf"), fig)
end

VALIDATION_PLOT = plot_41_open_hall_shock

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_plot_main(
            VALIDATION_PLOT,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
