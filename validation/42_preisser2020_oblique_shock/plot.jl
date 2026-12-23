#!/usr/bin/env julia
#
# The mean field in the frame of the front with 1% and 10% He++, here and in the published runs.

if !isdefined(@__MODULE__, :_save_pdf)
    include(joinpath(@__DIR__, "..", "plot_common.jl"))
end

function plot_42_preisser2020_oblique_shock(artifact_dir::AbstractString)
    rows = _read_csv(joinpath(artifact_dir, "42_preisser2020_oblique_shock_profiles.csv"))
    filter!(r -> r["quantity"] == "B", rows)
    labels = [
        "published_base" => "published, 1% He++",
        "base" => "open Hall, 1% He++",
        "published_ten_percent" => "published, 10% He++",
        "ten_percent" => "open Hall, 10% He++",
    ]
    curves = [filter(r -> r["run"] == run, rows) for (run, _) in labels]
    any(isempty, curves) && return nothing
    fig = PlotlySupply.plot_scatter(
        [_num(r["x_from_front_di"]) for r in first(curves)],
        [[_num(r["mean"]) for r in curve] for curve in curves];
        title = "Oblique shock with protons and He++",
        xlabel = "distance from the front / d_i",
        ylabel = "mean of |B| / B0",
        legend = last.(labels),
        show = false,
    )
    return _save_pdf(joinpath(artifact_dir, "42_preisser2020_oblique_shock.pdf"), fig)
end

VALIDATION_PLOT = plot_42_preisser2020_oblique_shock

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_plot_main(
            VALIDATION_PLOT,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
