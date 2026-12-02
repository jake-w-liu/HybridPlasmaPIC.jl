#!/usr/bin/env julia
# Prospective data. No files from t>t0, reference curves, crossing rates or brackets.
include("common.jl")
function generate(inputs, out)
    primary = forecasts_input(inputs, "initial")
    refined = forecasts_input(inputs, "initial"; nenergy = 64, npitch = 32)
    t0 = first(OBS_TIMES)
    stop = primary.driver.beam.t
    new_output(inputs, out) do tmp
        open(joinpath(tmp, "forecast.csv"), "w") do io
            println(io, "seed,h,ion,time,phase,P,current,density,impulse,increment_residual")
            for seed in PRIMARY_SEEDS, h in E_WIDTHS, a in I_WIDTHS
                m = make_forecast(primary, seed, t0, h, a)
                r = TPSForecast.forecast_crossing(m, stop)
                if isnothing(r)
                    csvrow(io, seed, h, ionlabel(a), "", "", "", "", "", "", "")
                else
                    csvrow(
                        io,
                        seed,
                        h,
                        ionlabel(a),
                        r.time,
                        r.core.phase,
                        r.core.P,
                        r.state.current,
                        r.state.ne,
                        r.state.impulse,
                        r.moments.increment_error,
                    )
                end
            end
        end
        open(joinpath(tmp, "predicted_states.csv"), "w") do io
            println(io, "seed,h,ion,time,P,phase,slope,current,density,impulse,increment_residual")
            for seed in PRIMARY_SEEDS, h in E_WIDTHS, a in I_WIDTHS
                m = make_forecast(primary, seed, t0, h, a)
                for t in OBS_TIMES
                    p = TPSForecast.forecast_state(m, t)
                    c = TPSForecast.core_minimum(p)
                    csvrow(
                        io,
                        seed,
                        h,
                        ionlabel(a),
                        t,
                        val(c, :P),
                        val(c, :phase),
                        TPSForecast.electron_slope(p, 0.04),
                        p.current,
                        p.ne,
                        p.impulse,
                        TPSForecast.forecast_moments(p).increment_error,
                    )
                end
            end
        end
        open(joinpath(tmp, "refinement.csv"), "w") do io
            println(io, "seed,time,phase,current,increment_residual")
            for seed in PRIMARY_SEEDS
                m = make_forecast(refined, seed, t0, 0.35, nothing; steps_per_tenth = 1000)
                r = TPSForecast.forecast_crossing(m, stop; points = 601)
                isnothing(r) && error("no primary crossing on refined grid for seed $seed")
                csvrow(io, seed, r.time, r.core.phase, r.state.current, r.moments.increment_error)
            end
        end
        open(joinpath(tmp, "shape.csv"), "w") do sm
            open(joinpath(tmp, "boundary.csv"), "w") do bd
                println(
                    sm,
                    "time,shape,current,P,phase,e_mean,e_variance,i_mean,i_variance,increment_residual",
                )
                println(bd, "seed,time,current,shape")
                for seed in PRIMARY_SEEDS
                    m = make_forecast(primary, seed, t0, 0.35, nothing)
                    for t in range(t0, stop; length = 41)
                        p = TPSForecast.forecast_state(m, t)
                        at(shape) = TPSForecast.core_minimum(p; shape)
                        if seed == first(PRIMARY_SEEDS)
                            for shape in range(0.0, 1.0; length = 41)
                                c = at(shape)
                                mom = TPSForecast.forecast_moments(p; shape)
                                csvrow(
                                    sm,
                                    t,
                                    shape,
                                    p.current,
                                    val(c, :P),
                                    val(c, :phase),
                                    mom.electron_mean,
                                    mom.electron_variance,
                                    mom.ion_mean,
                                    mom.ion_variance,
                                    mom.increment_error,
                                )
                            end
                        end
                        l = at(0.0)
                        r = at(1.0)
                        critical = if isnothing(l) || isnothing(r) || l.P * r.P > 0
                            ""
                        else
                            f(x) = begin
                                c = at(x)
                                isnothing(c) && error("missing minimum within shape bracket")
                                c.P
                            end
                            TPSForecast.bisect(f, 0.0, 1.0; xtol = 1e-11)
                        end
                        csvrow(bd, seed, t, p.current, critical)
                    end
                end
            end
        end
        open(
            io -> TOML.print(
                io,
                Dict(
                    "julia" => string(VERSION),
                    "arch" => string(Sys.ARCH),
                    "threads" => Threads.nthreads(),
                    "inputs" => primary.hashes,
                ),
            ),
            joinpath(tmp, "inputs.toml"),
            "w",
        )
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: generate.jl INITIAL_INPUTS NEW_OUTPUT_DIR")
    generate(ARGS...)
end
