#!/usr/bin/env julia
if !isdefined(@__MODULE__, :_save_pdf)
    include(joinpath(@__DIR__, "..", "plot_common.jl"))
end
if !isdefined(@__MODULE__, :_latest_validation_attempt)
    include(joinpath(@__DIR__, "..", "attempts.jl"))
end

function plot_38_production_thermal_weibel(artifact_dir::AbstractString)
    id = "38_production_thermal_weibel"
    attempt = _latest_validation_attempt(artifact_dir, id)
    fits = _read_csv(joinpath(attempt, "fits.csv"))
    isempty(fits) && throw(ArgumentError("Weibel fit artifact is empty"))
    indices = collect(eachindex(fits))
    _write_label_key(
        joinpath(artifact_dir, "$(id)_plot_labels.csv"),
        indices,
        [row["label"] for row in fits],
    )
    figure = PlotlySupply.plot_scatter(
        indices,
        [[_num(row["gamma"]) for row in fits], [_num(row["gamma_reference"]) for row in fits]];
        title = "Stationary bi-Maxwellian Weibel growth",
        xlabel = "Profile index",
        ylabel = "growth rate / omega_pe",
        legend = ["Measured", "Kinetic reference"],
        dash = ["", "dash"],
        show = false,
    )
    return _save_pdf(joinpath(artifact_dir, "$(id)_growth.pdf"), figure)
end

VALIDATION_PLOT = plot_38_production_thermal_weibel

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    exit(
        _run_single_plot_main(
            VALIDATION_PLOT,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
