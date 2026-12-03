# Full dense native argument-principle contour. Pilot is deliberately not a count.
include("native.jl")

function census_evaluator(K, input)
    bases = network_input(input)
    n, d, nx = 24, 5, 32
    g = K.orbit_model(;
        n,
        degree = d,
        orbit_degree = d,
        energy_order = 10,
        energy_panel_width = 5.0,
    )
    sectors = [
        (; p, P = M.current_projection(n, d, p), c = K.cold_core(; n, degree = d, nx, parity = p)) for p in (-1, 1)
    ]
    exts = map(es -> K.half_range_exterior(; electrostatic = es), (false, true))
    function evaluate(z)
        orbit = K.orbit_matrix(g, z)
        logs = Dict{String,Any}()
        for ext in exts
            es = ext.electrostatic
            raw = native_maps(K, ext, g, z, n, d)
            for (label, τ) in
                (es ? (("es", 0.0),) : (("em", 0.0), ("mirror", 0.0), ("delayed", 1.78)))
                nets =
                    label in ("em", "es") ? (nothing, nothing) :
                    map(u -> M.XReturn(u, -0.9, τ), bases)
                entries = Dict{String,Any}()
                for (p, P, c) in sectors
                    b = terminate(z, raw, P, nets)
                    f = b.bm.field
                    physical = orbit * f + K.cold_action(c, z, f)
                    full = M.closure(P, f, b.bm.incoming, physical, b.contact, b.Q)
                    projected = P' * full
                    leak = norm(full - P * projected) / norm(full)
                    leak < 1e-9 || error("census parity leakage: $leak")
                    # Independent action audit on a deterministic off-column direction.
                    v = normalize(cis.(0.29 .* axes(P, 2)))
                    fv = f * v
                    j = K.orbit_action(g, z, fv) + K.cold_action(c, z, fv)
                    a = P' * M.closure(P * v, fv, b.bm.incoming * v, j, b.contact, b.Q)
                    err = norm(projected * v - a) / norm(a)
                    err < 1e-9 || error("census matrix/action disagreement: $err")
                    logabs, sgn = logabsdet(projected)
                    isfinite(logabs) && abs(abs(sgn) - 1) < 1e-10 ||
                        error("singular/nonfinite contour determinant")
                    entries[string(p)] = Dict(
                        "phase" => angle(sgn),
                        "logabs" => logabs,
                        "action_error" => err,
                        "parity_leak" => leak,
                    )
                    entries["boundary"] =
                        Dict("phase" => angle(b.bm.logdet[2]), "logabs" => b.bm.logdet[1])
                end
                logs[label] = entries
            end
        end
        return logs
    end
    return evaluate
end

# Counterclockwise rectangle in γ+iω, as prescribed in the P2 bounded census.
# Strip duplicate corners. Canonical dyadic coordinates allow exact cache keys
# across refinements within one run.
function contour_nodes(k)
    xmin, xmax, ymin, ymax = 0.024, 0.075, 0.8, 1.05
    a, b, c, d = complex(xmin, ymin), complex(xmax, ymin), complex(xmax, ymax), complex(xmin, ymax)
    return [
        start + (stop - start) * (j / count) for
        (start, stop, count) in ((a, b, 6k), (b, c, 24k), (c, d, 6k), (d, a, 24k)) for j = 0:count-1
    ]
end

function count_contour(observe, output; maxlevel = 4)
    isempty(readdir(output)) || error("refusing to overwrite an existing census")
    witness = joinpath(output, "node-sha256.tsv")
    write(witness, "")
    cache = Dict{ComplexF64,Any}()
    previous = Dict{String,Int}()
    for level = 0:maxlevel
        nodes = contour_nodes(2^level)
        for z in nodes
            haskey(cache, z) && continue
            row = observe(z)
            cache[z] = row
            # Preserve every raw point, including on a failed convergence gate.
            bytes = sprint(
                io ->
                    TOML.print(io, Dict("lambda" => [real(z), imag(z)], "determinants" => row)),
            )
            digest = bytes2hex(sha256(bytes)) # bind original producer bytes, not a post-hoc rehash
            write(joinpath(output, "node_$(length(cache)).toml"), bytes)
            open(io -> println(io, length(cache), '\t', digest), witness, "a")
        end
        integers = Dict{String,Int}()
        step = 0.0
        for label in ("em", "es", "mirror", "delayed"), sec in ("boundary", "-1", "1")
            sig = [cis(cache[z][label][sec]["phase"]) for z in nodes]
            arc = angle.(circshift(sig, -1) .* conj.(sig))
            turns = sum(arc) / (2π)
            abs(turns - round(turns)) < 1e-9 || error("noninteger determinant winding")
            integers[label*":"*sec] = round(Int, turns)
            step = max(step, maximum(abs, arc))
        end
        pass =
            level >= 2 &&
            integers == previous &&
            step < π / 3 &&
            all(integers[k*":boundary"] == 0 for k in ("em", "es", "mirror", "delayed"))
        report = Dict(
            "integers" => integers,
            "complete" => pass,
            "samples" => length(nodes),
            "maximum_phase_increment" => step,
        )
        open(io -> TOML.print(io, report), joinpath(output, "level_$level.toml"), "w")
        pass && return report
        previous = integers
    end
    error("census did not meet nested grid and phase-resolution requirements")
end

function census_main(K, args)
    length(args) == 3 || error("usage: census.jl FROZEN_INPUT NEW_DIR corner|full")
    input, folder, kind = args
    kind in ("corner", "full") || error("expected corner pilot or full census")
    BLAS.set_num_threads(1)
    mkdir(folder)
    observe = census_evaluator(K, input)
    if kind == "corner"
        z = first(contour_nodes(1))
        data = observe(z)
        open(
            io -> TOML.print(
                io,
                Dict(
                    "lambda" => [real(z), imag(z)],
                    "scope" => "single fresh physical point, not a count",
                    "determinants" => data,
                ),
            ),
            joinpath(folder, "corner.toml"),
            "w",
        )
    else
        report = count_contour(observe, folder)
        open(io -> TOML.print(io, report), joinpath(folder, "complete.toml"), "w")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    using HybridPlasmaPIC: TPSOpenKinetics
    census_main(TPSOpenKinetics, ARGS)
end
