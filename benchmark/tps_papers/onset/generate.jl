#!/usr/bin/env julia
# Reference-free generation. Reference verification is a different executable.
using HybridPlasmaPIC: TPSOnset
using SHA: sha256
using TOML
include("load_inputs.jl")

function write_poles(io, name, rows)
    for p in rows
        println(
            io,
            join(
                (
                    name,
                    p.K,
                    real(p.phase),
                    imag(p.phase),
                    p.omega_real,
                    p.growth,
                    p.residual,
                    p.dielectric_residual,
                    p.iterations,
                ),
                ',',
            ),
        )
    end
end

function generate_onset(inputs, output)
    # Never open an artifact in the input tree for writing, nor clobber a past run.
    src = realpath(inputs)
    parent = realpath(dirname(abspath(output)))
    dest = joinpath(parent, basename(abspath(output)))
    (ispath(dest) || islink(dest)) && error("new output directory required: $dest")
    rel = splitpath(relpath(dest, src))
    first(rel) == ".." || error("output must lie outside compact_inputs")

    primary = load_onset_inputs(src)
    coarse = onset_beam(primary.driver, 8)
    fine = onset_beam(primary.driver, 64)
    ks = (2:136) ./ 400               # exactly the published K grid, K=.14 at index 55
    probes = [0.005, 0.04, 0.14, 0.24, 0.32, 0.34]
    header = "case,K,phase_real,phase_imag,omega_real,growth,residual,dielectric_residual,iterations"
    diagnostics = Dict{String,Any}()
    mktempdir(parent) do temp
        fullpath = joinpath(temp, "full_poles.csv")
        controlpath = joinpath(temp, "no_beam_poles.csv")
        checkpath = joinpath(temp, "refinement.csv")
        open(fullpath, "w") do full
            open(controlpath, "w") do control
                open(checkpath, "w") do checks
                    println(full, header)
                    println(control, header)
                    println(
                        checks,
                        "case,perturbed_beam,K,abs_phase_coarse_primary,abs_phase_primary_fine",
                    )
                    for name in sort!(collect(keys(primary.states)))
                        s = primary.states[name]
                        m = TPSOnset.prepare_response(s, primary.beam)
                        low = TPSOnset.prepare_response(s, coarse; ngauss = 6, nvelocity = 6)
                        high = TPSOnset.prepare_response(s, fine; ngauss = 24, nvelocity = 32)
                        diagnostics[name] = Dict{String,Any}(
                            "t" => s.t,
                            "ne" => s.ne,
                            "ni" => s.ni,
                            "mass_ratio_mi_me" => s.mass_ratio,
                            "electron_components" => length(s.electron.weights),
                            "electron_sigma" => s.electron.sigma,
                            "ion_sigma" => s.ion.sigma,
                            "ion_mean" => only(s.ion.centers),
                        )
                        for (perturbed_beam, table, label) in
                            ((true, full, "full"), (false, control, "no_beam"))
                            rows = TPSOnset.pole_grid(m, ks; perturbed_beam)
                            # Track again from the *other end*, initialized without forward roots.
                            prev = TPSOnset.pole(m, last(ks); perturbed_beam)
                            reverse_error = 0.0
                            for p in Iterators.reverse(rows)
                                prev = TPSOnset.pole(m, p.K; perturbed_beam, start = prev.phase)
                                reverse_error = max(reverse_error, abs(prev.phase - p.phase))
                            end
                            reverse_error <= 1e-10 || error("$name: branch tracking not reversible")
                            for p in rows
                                p.K in probes || continue
                                lo = TPSOnset.pole(low, p.K; perturbed_beam)
                                hi = TPSOnset.pole(high, p.K; perturbed_beam)
                                a, b = abs(lo.phase - p.phase), abs(p.phase - hi.phase)
                                b <= 1e-10 && b <= max(2e-13, 0.1a) ||
                                    error("$name: unconverged phase at K=$(p.K): ($a, $b)")
                                println(checks, join((name, perturbed_beam, p.K, a, b), ','))
                            end
                            write_poles(table, name, rows)
                            diagnostics[name][label] = Dict(
                                "max_reverse_phase_error" => reverse_error,
                                "max_dielectric_residual" =>
                                    maximum(p -> p.dielectric_residual, rows),
                            )
                            p = only(p for p in rows if p.K == 0.14)
                            println(
                                "$name $label K=$(p.K) omega=$(p.omega_real) growth=$(p.growth)",
                            )
                        end
                    end
                end
            end
        end
        sources = (
            joinpath(@__DIR__, "../../../src/verification/tps_onset.jl"),
            @__FILE__,
            joinpath(@__DIR__, "load_inputs.jl"),
            joinpath(@__DIR__, "primary_inputs.py"),
        )
        metadata = Dict(
            "schema" => "tps_onset_v1",
            "julia" => string(VERSION),
            "scope" => "Frozen positive-phase poles; same observed ambient states for both controls. No preparation or wave evolution.",
            "input_sha256" => primary.input_sha256,
            "physical_driver" => primary.driver,
            "source_sha256" => Dict(basename(f) => bytes2hex(open(sha256, f)) for f in sources),
            "output_sha256" => Dict(
                basename(f) => bytes2hex(open(sha256, f)) for
                f in (fullpath, controlpath, checkpath)
            ),
            "orders_energy_gaussian_velocity" =>
                Dict("coarse" => [8, 6, 6], "primary" => [32, 16, 16], "fine" => [64, 24, 32]),
            "beam_breakpoints" => TPSOnset.beam_breakpoints(primary.beam),
            "cases" => diagnostics,
        )
        open(joinpath(temp, "metadata.toml"), "w") do io
            TOML.print(io, metadata; sorted = true)
        end
        mv(temp, dest)
    end
    println("wrote $dest")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: generate.jl COMPACT_INPUTS NEW_OUTPUT_DIRECTORY")
    generate_onset(ARGS...)
end
