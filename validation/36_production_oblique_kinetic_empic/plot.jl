#!/usr/bin/env julia
if !isdefined(@__MODULE__, :_save_pdf)
    include(joinpath(@__DIR__, "..", "plot_common.jl"))
end
if !isdefined(@__MODULE__, :_latest_validation_attempt)
    include(joinpath(@__DIR__, "..", "attempts.jl"))
end

function plot_36_production_oblique_kinetic_empic(artifact_dir::AbstractString)
    id = "36_production_oblique_kinetic_empic"
    attempt = _latest_validation_attempt(artifact_dir, id)
    path = joinpath(attempt, "fits.csv")
    # A completed scientific failure can have a summary and raw histories
    # without a successful fit to plot.
    isfile(path) || return String[]
    fits = _read_csv(path)
    isempty(fits) && return String[]
    indices = collect(eachindex(fits))
    _write_label_key(
        joinpath(artifact_dir, "$(id)_plot_labels.csv"),
        indices,
        [row["label"] for row in fits],
    )
    outputs = String[]
    for (metric, title, ylabel) in (
        ("omega", "Signed oblique electromagnetic frequency", "omega/omega_pe"),
        ("gamma", "Oblique electromagnetic damping rate", "gamma/omega_pe"),
    )
        measured = [_num(row[metric * "_over_omega_pe"]) for row in fits]
        expected = [_num(row[metric * "_reference"]) for row in fits]
        fig = PlotlySupply.plot_scatter(
            indices,
            [measured, expected];
            title,
            xlabel = "profile index (see plot-label CSV)",
            ylabel,
            legend = ["measured", "independent Vlasov–Maxwell reference"],
            dash = ["", "dash"],
            show = false,
        )
        push!(outputs, _save_pdf(joinpath(artifact_dir, "$(id)_$(metric).pdf"), fig))
    end
    return outputs
end

VALIDATION_PLOT = plot_36_production_oblique_kinetic_empic
if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_plot_main(
            VALIDATION_PLOT,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
