#!/usr/bin/env julia
# This *retrospective* measurement is not imported by the forecast generator.
include("common.jl")
function observe(inputs, out; fresh_seed = nothing)
    source = isnothing(fresh_seed) ? nothing : forecast_source("observations")
    data = forecasts_input(inputs, "observed"; fresh_seed)
    new_output(inputs, out) do tmp
        open(joinpath(tmp, "observed.csv"), "w") do io
            println(io, "seed,h,ion,time,P,phase,slope,current")
            for seed in data.seeds, h in E_WIDTHS, a in I_WIDTHS, t in OBS_TIMES
                s = make_forecast(data, seed, t, h, a).initial
                c = TPSForecast.snapshot_core(s, data.driver)
                csvrow(
                    io,
                    seed,
                    h,
                    ionlabel(a),
                    t,
                    val(c, :P),
                    val(c, :phase),
                    TPSForecast.slope(s.electron, 0.04),
                    TPSForecast.beam_moments(data.driver, t).current,
                )
            end
        end
        open(joinpath(tmp, "skewness.csv"), "w") do io
            println(io, "seed,time,skewness,kinetic,phase,gauss2,gc3")
            for seed in data.seeds, t in OBS_TIMES
                s = make_forecast(data, seed, t, 0.35, nothing).initial
                ob = data.snapshots[(seed, t)]
                edges = ob["e_edges"]
                w = ob["e_counts"]
                mu = ob["e_parallel_mean"]
                v = ob["e_parallel_variance"]
                skew =
                    sum(w[j] * ((edges[j] + edges[j+1]) / 2 - mu)^3 for j in eachindex(w)) /
                    (sum(w) * v^1.5)
                c = TPSForecast.snapshot_core(s, data.driver)
                g = TPSForecast.snapshot_core(s, data.driver; skew = 0.0)
                gc = TPSForecast.snapshot_core(s, data.driver; skew)
                csvrow(io, seed, t, skew, val(c, :P), val(c, :phase), val(g, :P), val(gc, :P))
            end
        end
        record_inputs(tmp, data, "observations", source)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    forecast_cli(observe, "observed.jl", ARGS)
end
