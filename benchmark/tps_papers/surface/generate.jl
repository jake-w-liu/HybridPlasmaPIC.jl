#!/usr/bin/env julia
# Fresh specular nonretarded data. No paper checkout, external data or initial roots.
using HybridPlasmaPIC: TPSSurface

function write_rows(path, rows)
    open(path, "w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            # All fields are numbers or locally defined comma-free identifiers.
            println(io, join(values(row), ','))
        end
    end
end

function generate(output)
    out = abspath(output)
    (ispath(out) || islink(out)) && error("output must be a NEW directory: $out")
    isdir(dirname(out)) || error("parent directory does not exist: $(dirname(out))")
    nq, nt = 32, 64
    roots, contrasts = NamedTuple[], NamedTuple[]
    function pair!(series, variant, model, abs_k)
        params = (
            series = series,
            case = variant,
            p = model.p,
            U = model.U,
            d = model.d,
            alpha = model.alpha,
        )
        result = map((abs_k, -abs_k)) do k
            r = TPSSurface.surface_pole(model, k; nq, nt)
            push!(
                roots,
                (;
                    params...,
                    k,
                    nq,
                    nt,
                    fine_nq = 2nq,
                    fine_nt = 2nt,
                    omega_r = real(r.omega),
                    gamma = imag(r.omega),
                    residual = r.residual,
                    coarse_omega_r = real(r.coarse_omega),
                    coarse_gamma = imag(r.coarse_omega),
                    coarse_residual = r.coarse_residual,
                    refinement = r.refinement,
                ),
            )
            return r.omega
        end
        c = TPSSurface.damping_contrast(result...)
        push!(
            contrasts,
            (;
                params...,
                abs_k,
                delta_gamma = c.signed,
                abs_delta_gamma = c.magnitude,
                ratio_plus_over_minus = c.ratio,
                percent_vs_minus = c.percent,
            ),
        )
    end
    for (name, alpha) in (("correlated", 1), ("reversed", -1), ("factorized", 0))
        pair!("main", name, TPSSurface.MatchedFamily(; alpha), 0.1)
    end
    correlated = TPSSurface.MatchedFamily()
    for abs_k in logrange(0.001, 0.15; length = 60)
        pair!("curve", "correlated", correlated, abs_k)
    end
    # Publish no directory until all roots have passed and both files have closed.
    mktempdir(dirname(out)) do staging
        write_rows(joinpath(staging, "poles.csv"), roots)
        write_rows(joinpath(staging, "contrast.csv"), contrasts)
        mv(staging, out)
    end
    println("generated $(length(roots)) signed poles and $(length(contrasts)) contrasts in $out")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. generate.jl NEW_OUTPUT_DIR")
    generate(only(ARGS))
end
