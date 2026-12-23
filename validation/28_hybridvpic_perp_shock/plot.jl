#!/usr/bin/env julia
#
# Magnetic field of the shock in both codes, in the frame of the front, from the means that
# run.jl writes.

if !isdefined(@__MODULE__, :_save_pdf)
    include(joinpath(@__DIR__, "..", "plot_common.jl"))
end

function plot_28_hybridvpic_perp_shock(artifact_dir::AbstractString)
    rows = _read_csv(joinpath(artifact_dir, "28_hybridvpic_perp_shock_profiles.csv"))
    rows = filter(r -> r["observable"] == "Bz", rows)
    isempty(rows) && return nothing
    finest = maximum(r -> _num(r["cells"]), rows)
    curve(code) = filter(r -> r["code"] == code && _num(r["cells"]) == finest, rows)
    ours, theirs = curve("local"), curve("hybridvpic")
    fig = PlotlySupply.plot_scatter(
        [_num(r["x_from_front_di"]) for r in ours],
        [[_num(r["mean"]) for r in ours], [_num(r["mean"]) for r in theirs]];
        title = "Perpendicular shock with the same equations in two codes",
        xlabel = "distance from the front / d_i",
        ylabel = "Bz / B0",
        legend = ["HybridPlasmaPIC", "Hybrid-VPIC"],
        show = false,
    )
    return _save_pdf(joinpath(artifact_dir, "28_hybridvpic_perp_shock.pdf"), fig)
end

VALIDATION_PLOT = plot_28_hybridvpic_perp_shock

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_plot_main(
            VALIDATION_PLOT,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
