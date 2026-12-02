# No pole inputs. Freeze extracted modes, profiles, exponents and ranks before comparison.
include("histories.jl")
function extract(dir, out)
    md, t, x = history(dir)
    n = md["n"]
    d = md["maxwell_degree"] + 1
    dt = md["dt"]
    mkdir(out)
    rows = NamedTuple[]
    open(joinpath(out, "modes.csv"), "w") do io
        println(
            io,
            "parity,t0,t1,requested,rank,rank_sv,trend,order,gamma,omega,observed_gamma,observed_omega,rel_amplitude,residual,profile",
        )
        for p in (-1, 1), w in (150.0, 200.0, 250.0, 300.0)
            a = P.pulse_dmd(t, x, n, d, dt, p; window = w, ranks = (20, 30, 40, 60, 80))
            for f in a.fits
                for j = 1:min(8, length(f.mapped))
                    filename = "p$(p)_w$(Int(w))_r$(f.requested)_$(j).c128"
                    open(data -> write(data, f.modes[:, j]), joinpath(out, filename), "w")
                    println(
                        io,
                        join(
                            (
                                p,
                                a.times...,
                                f.requested,
                                f.rank,
                                f.relative_singular,
                                a.trend,
                                j,
                                real(f.mapped[j]),
                                imag(f.mapped[j]),
                                real(f.observed[j]),
                                imag(f.observed[j]),
                                f.amplitude[j],
                                f.residual[j],
                                filename,
                            ),
                            ',',
                        ),
                    )
                end
            end
        end
    end
    open(joinpath(out, "norms.csv"), "w") do io
        println(io, "parity,time,electric_over_B0,magnetic_over_B0")
        for p in (-1, 1)
            F = P.fold(x, n, d, p)
            h = size(F, 1) ÷ 2
            b = norm(F[h+1:end, 1])
            for j in eachindex(t)
                println(io, join((p, t[j], norm(F[1:h, j]) / b, norm(F[h+1:end, j]) / b), ','))
            end
        end
    end
    open(joinpath(out, "band.csv"), "w") do io
        println(io, "parity,center,normalized_band_amplitude,initial_magnetic_norm")
        for p in (-1, 1)
            b = P.band_amplitudes(t, x, n, d, dt, p)
            for (t, a) in zip(b.centers, b.amplitudes)
                println(io, join((p, t, a, b.normb), ','))
            end
        end
    end
    open(
        io -> TOML.print(
            io,
            Dict(
                "snapshot_sha256" => md["field_sha256"],
                "n" => n,
                "d" => d,
                "dt" => dt,
                "ky" => md["ky"],
                "energetic" => md["energetic"],
                "grid" => md["grid"],
                "tmax" => last(t),
                "selection" => "first eight positive-frequency modes in final-amplitude order; no pole input",
            ),
        ),
        joinpath(out, "extraction.toml"),
        "w",
    )
    println("EXTRACT ", dir, " => ", out)
end
if abspath(PROGRAM_FILE) == @__FILE__
    extract(ARGS...)
end
