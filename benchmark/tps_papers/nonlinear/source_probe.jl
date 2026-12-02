# Emit selected operators for an independent check, never consumed by the solve.
include("load.jl")
function source_probe(input, out, case)
    ispath(out) && error("choose a new probe path")
    c = load_case(input, case)
    v = c.m.vb
    response = Dict[]
    for j = 1:length(c.bt)-1
        t = (c.bt[j] + c.bt[j+1]) / 2
        coeff = (c.table[:, j] + c.table[:, j+1]) / 2
        for z in (0.038 + 0.0001im, 0.04 + 0.001im, 0.06 + 0.001im)
            q = sum(coeff ./ (v .- z))
            push!(
                response,
                Dict("time" => t, "z" => [real(z), imag(z)], "value" => [real(q), imag(q)]),
            )
        end
    end
    open(out, "w") do io
        TOML.print(
            io,
            Dict(
                "case" => case,
                "D" => c.D,
                "theta" => c.θ,
                "response" => response,
                "source_time" => c.ts,
                "current" => c.current,
                "density_change" => c.density .- c.density[1],
                "initial_gauss" => maximum(abs, NL.gauss(c.m)),
                "initial_bounds" => c.initial_bounds,
            ),
        )
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("source_probe.jl INPUT_DIR NEW_PROBE_TOML CASE")
    source_probe(ARGS...)
end
