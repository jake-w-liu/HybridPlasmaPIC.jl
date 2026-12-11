#!/usr/bin/env julia
if !isdefined(@__MODULE__, :_save_pdf)
    include(joinpath(@__DIR__, "..", "plot_common.jl"))
end
if !isdefined(@__MODULE__, :_latest_validation_attempt)
    include(joinpath(@__DIR__, "..", "attempts.jl"))
end

function plot_37_production_electrostatic_kinetic_damping(artifact_dir::AbstractString)
    id = "37_production_electrostatic_kinetic_damping"
    attempt = _latest_validation_attempt(artifact_dir, id)
    fits = _read_csv(joinpath(attempt, "$(id)_fits.csv"))
    isempty(fits) && throw(ArgumentError("kinetic damping fit artifact is missing or empty"))
    indices = collect(eachindex(fits))
    _write_label_key(
        joinpath(artifact_dir, "$(id)_plot_labels.csv"),
        indices,
        [r["label"] for r in fits],
    )
    outputs = String[]
    for (metric, title, ylabel) in (
        ("omega", "Signed electrostatic kinetic frequency", "omega/omega_pe"),
        ("gamma", "Electrostatic kinetic damping rate", "gamma/omega_pe"),
    )
        fig = PlotlySupply.plot_scatter(
            indices,
            [[_num(r[metric]) for r in fits], [_num(r[metric*"_reference"]) for r in fits]];
            title,
            xlabel = "profile index (see plot-label CSV)",
            ylabel,
            legend = ["measured", "independent Maxwellian reference"],
            dash = ["", "dash"],
            show = false,
        )
        push!(outputs, _save_pdf(joinpath(artifact_dir, "$(id)_$(metric).pdf"), fig))
    end
    return outputs
end

VALIDATION_PLOT = plot_37_production_electrostatic_kinetic_damping
if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_plot_main(
            VALIDATION_PLOT,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
