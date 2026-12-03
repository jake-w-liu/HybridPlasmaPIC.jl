using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves
include("io.jl")

function generate_pulse(out)
    W = TPSSurfaceWaves
    publish(out) do stage
        fits = NamedTuple[]
        # Extra q-halving isolates normal quadrature from temporal error; all
        # 3 published dt data sets use the same 320-point Gauss tangent rule.
        for (dt, nq, tag) in
            ((0.1, 320, "slow"), (0.05, 320, "base"), (0.025, 320, "fine"), (0.05, 160, "qcheck"))
            records = NamedTuple[]
            for alpha in (1, 0, -1), sign in (1, -1)
                f = TPSSurface.MatchedFamily(; alpha)
                k = 0.1sign
                pulse = W.causal_pulse(f, k; dt, nq)
                pole = TPSSurface.surface_pole(f, k).omega
                for (t, signal, drive) in zip(pulse.t, pulse.signal, pulse.drive)
                    push!(
                        records,
                        (;
                            alpha,
                            sign,
                            t,
                            signal_r = real(signal),
                            signal_i = imag(signal),
                            drive_r = real(drive),
                            drive_i = imag(drive),
                        ),
                    )
                end
                for (start, stop) in ((80, 140), (90, 170), (100, 200))
                    fit = W.decay_fit(pulse.t, pulse.signal, start, stop)
                    push!(
                        fits,
                        (;
                            dt,
                            nq,
                            alpha,
                            sign,
                            start,
                            stop,
                            fit...,
                            pole_r = real(pole),
                            pole_gamma = imag(pole),
                        ),
                    )
                end
            end
            table(joinpath(stage, tag * ".csv"), records)
            println("pulse dt=$dt nq=$nq complete")
            flush(stdout)
        end
        table(joinpath(stage, "fits.csv"), fits)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_pulse(only(ARGS))
end
