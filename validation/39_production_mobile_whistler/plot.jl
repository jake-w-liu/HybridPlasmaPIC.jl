#!/usr/bin/env julia
if !isdefined(@__MODULE__, :_save_pdf)
    include(joinpath(@__DIR__, "..", "plot_common.jl"))
end
if !isdefined(@__MODULE__, :_latest_validation_attempt)
    include(joinpath(@__DIR__, "..", "attempts.jl"))
end

function plot_39_production_mobile_whistler(artifact_dir::AbstractString)
    id = "39_production_mobile_whistler"
    attempt = _latest_validation_attempt(artifact_dir, id)
    path = joinpath(attempt, "fits.csv")
    isfile(path) || return nothing
    fits = _read_csv(path)
    isempty(fits) && return nothing
    indices = collect(eachindex(fits))
    _write_label_key(
        joinpath(artifact_dir, "$(id)_plot_labels.csv"),
        indices,
        [row["label"] for row in fits],
    )
    paths = String[]
    for (field, label) in (("omega", "Signed frequency"), ("gamma", "Damping rate"))
        plotted = [[_num(row[key]) for row in fits] for key in (field, field * "_reference")]
        figure = PlotlySupply.plot_scatter(
            indices,
            plotted;
            title = "Mobile-ion kinetic whistler",
            xlabel = "Profile index",
            ylabel = label * " / electron plasma frequency",
            legend = ["Production", "Continuum"],
            dash = ["", "dash"],
            show = false,
        )
        path = joinpath(artifact_dir, "$(id)_$field.pdf")
        _save_pdf(path, figure)
        push!(paths, path)
    end
    return paths
end

VALIDATION_PLOT = plot_39_production_mobile_whistler

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    exit(
        _run_single_plot_main(
            VALIDATION_PLOT,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
