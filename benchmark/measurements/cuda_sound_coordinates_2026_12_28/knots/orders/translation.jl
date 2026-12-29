# Compare two independent interpretations of a plane. The discrete force
# always uses exactly the same plane, computed with the archived direct
# odd Fourier inverse. A passive population also advects every absolute
# cell translate, with the same Float64 drift and half-open wrap as
# the physical markers. Neither population reads the CUDA coordinates.
using LinearAlgebra, Test
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
const S = joinpath(@__DIR__, "..", "..", "..", "cuda_cic_crossings_2026_12_28", "sheets")
include(joinpath(S, "sheet.jl"))
function replay(m)
    spec = sheet(2, :classical, m)
    G = gausslaw(2, m)
    W = zeros(5, m)
    base = zeros(Int, m)
    rho = zeros(m)
    E = zeros(m)
    a = zeros(m)
    x = zeros(2, m)
    v = copy(spec.q)
    signs = fill(-1, m)
    origins = ((0:m-1) .+ 0.5) .* (8 / m)
    X = repeat(origins, 1, m)
    for t = 1:128
        x .+= transpose(v) ./ 128
        @inbounds for j = 1:m, i = 1:m
            y = X[i, j] + v[j] / 128
            X[i, j] = y >= 8 ? y - 8 : y < 0 ? y + 8 : y
        end
        force_density!(a, x, spec, Val(2), W, base, rho, E, G, signs)
        v .+= a ./ 256
        t < 128 && (v .+= a ./ 256)
    end
    plane = particles(2, :classical, m, :TSC)
    @test plane.x == x
    @test plane.v[1, :] == v
    target = exact(2, :classical, m)
    residual = rem.(X .- origins .- transpose(target.x[1, :]), 8, RoundNearest)
    discrepancy = rem.(X .- origins .- transpose(x[1, :]), 8, RoundNearest)
    nominal = maximum(abs, x - target.x) / AMP
    translated = maximum(abs, residual) / AMP
    phasegap = maximum(abs, discrepancy) / AMP
    @test phasegap < 1e-9
    println((; m, nominal, translated, phasegap))
    return (; nominal, translated)
end
@testset "Absolute-coordinate rounding at the original D2 meshes and strict 1e-9 bound" begin
    a = replay(128)
    b = replay(256)
    p = log2(a.nominal / b.nominal)
    p_abs = log2(a.translated / b.translated)
    for runtime in ("641", "6")
        text = only(
            filter(
                startswith(
                    "(D = 2, T = Float64, case = :classical, eta = 0.5, meshes = (128, 256)",
                ),
                readlines(joinpath(S, "r369tail" * runtime * ".txt")),
            ),
        )
        logged = parse(Float64, only(match(r"p = \(([^,]+),", text).captures))
        println((;
            runtime,
            p,
            p_abs,
            logged,
            nominal_gap = abs(p - logged),
            translated_gap = abs(p_abs - logged),
        ))
        @test abs(p_abs - logged) < 1e-9
    end
end
