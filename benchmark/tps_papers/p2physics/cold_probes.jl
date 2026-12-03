#!/usr/bin/env julia
using HybridPlasmaPIC: TPSOpenKinetics as K
using LinearAlgebra

# All entries are normalized source parameters or fresh prescribed DG fields;
# no mode, reference response, or eigensolver trajectory is read by this script.
function generate_cold(dest)
    (ispath(dest) || islink(dest)) && error("new output directory required")
    n = 32
    p = 7
    m = n * (p + 1)
    field = [sin(i * (0.013 * j)) + im * cos(i * (0.021 * j)) for i = 1:5m, j = 1:2]
    mktempdir(dirname(dest)) do stage
        write(joinpath(stage, "field.c128"), field)
        open(joinpath(stage, "budgets.csv"), "w") do io
            println(
                io,
                "case,lambda_re,lambda_im,sector,nx,absorber,column,work,storage,upwind,closure,balance_error",
            )
            for (name, s, sector, nx, a) in (
                ("reference_minus", 0.031 + 0.807im, -1, 48, 2.0),
                ("reference_plus", 0.047 + 0.936im, 1, 48, 2.0),
                ("refined_minus", 0.031 + 0.807im, -1, 64, 2.0),
                ("undamped_minus", 0.031 + 0.807im, -1, 48, 0.0),
            )
                c = K.cold_core(; n = n, degree = p, nx, parity = sector, closure_strength = a)
                j, b = K.cold_action(c, s, field; diagnostics = true)
                for k in axes(j, 2)
                    all(
                        isfinite,
                        (b.work[k], b.storage[k], b.upwind[k], b.closure[k], b.residual[k]),
                    ) && abs(b.residual[k]) < 2e-11 * b.work[k] ||
                        error("cold work mismatch $name RHS $k: $b")
                    println(
                        io,
                        join(
                            (
                                name,
                                real(s),
                                imag(s),
                                sector,
                                nx,
                                a,
                                k,
                                b.work[k],
                                b.storage[k],
                                b.upwind[k],
                                b.closure[k],
                                b.residual[k],
                            ),
                            ',',
                        ),
                    )
                end
                write(joinpath(stage, "$name.c128"), j)
                println(name, " |J|=", norm(j), " max |balance error|=", maximum(abs, b.residual))
            end
        end
        mv(stage, dest)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: cold_probes.jl NEW_DIRECTORY")
    generate_cold(abspath(only(ARGS)))
end
