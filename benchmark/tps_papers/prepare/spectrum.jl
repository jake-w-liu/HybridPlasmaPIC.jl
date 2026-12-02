#!/usr/bin/env julia
# Continue the actual fresh acoustic root, not roots from the pinned four-input
# onset benchmark. This path is useful to downstream wave/response calculations.
include("io.jl")
include("response.jl")
function fresh_spectrum(root, case, out)
    newdir(out, root)
    grid = (2:136) ./ 400
    path = joinpath(out, "poles.csv")
    inputs = Dict{String,String}()
    maxerr = 0.0
    open(path, "w") do io
        println(io, "branch,beam,K,phase_real,phase_imag,omega_real,growth,dielectric_residual")
        for mode in ("history", "reset")
            dir = joinpath(case, mode)
            meta = TOML.parsefile(joinpath(dir, "run.toml"))
            done = TOML.parsefile(joinpath(dir, "complete.toml"))
            _, d = driver(root, string(meta["physical"]["fall"]))
            d["physical"] == meta["physical"] || error("physical metadata mismatch")
            phys = d["physical"]
            f = histname(phys["cutoff"] + phys["fall"])
            file = joinpath(dir, "histograms", f)
            inputs[mode] = filehash(file)
            inputs[mode] == done["histogram_sha256"][f] || error("changed observation")
            h = TOML.parsefile(file)
            h["schema"] == "tps_prepare_observer_v1" || error("not a fresh observation")
            model = make_response(h, phys)
            fine = make_response(h, phys; fine = true)
            for b in (true, false)
                rows = O.pole_grid(model, grid; perturbed_beam = b)
                for p in rows
                    if p.K in (first(grid), 0.14, last(grid))
                        q = O.pole(fine, p.K; perturbed_beam = b)
                        err = abs(q.phase - p.phase)
                        maxerr = max(maxerr, err)
                        err < 1e-10 || error("unconverged frozen response")
                    end
                    println(
                        io,
                        join(
                            (
                                mode,
                                b,
                                p.K,
                                real(p.phase),
                                imag(p.phase),
                                p.omega_real,
                                p.growth,
                                p.dielectric_residual,
                            ),
                            ',',
                        ),
                    )
                end
            end
        end
    end
    puttoml(
        joinpath(out, "complete.toml"),
        Dict(
            "schema" => "tps_prepare_spectrum_v1",
            "rows" => 4length(grid),
            "poles_sha256" => filehash(path),
            "input_histograms" => inputs,
            "max_refined_phase_difference" => maxerr,
            "julia" => string(VERSION),
            "source_sha256" => filehash(@__FILE__),
        ),
    )
    println("$(4length(grid)) fresh signed pole rows; max refinement change $maxerr")
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("usage: spectrum.jl PRIORITY3_COMPLETE CASE NEW_DIRECTORY")
    fresh_spectrum(ARGS...)
end
