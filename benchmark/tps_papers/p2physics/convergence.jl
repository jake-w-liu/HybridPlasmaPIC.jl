#!/usr/bin/env julia
include("native_orbit_probes.jl")
using HybridPlasmaPIC: TPSTrapped as T, TPSOnset

# Fixed smooth prescribed fields in LAB coordinates; not functions of a DG
# coefficient index. Opposite reflection sectors, including axial By,Bz signs.
function prescribed(x, sector)
    envelope = exp(-(x / 6)^2)
    s(k, sign) = sign * sector == 1 ? cos(k * x) : sin(k * x)
    return envelope .* ComplexF64[
        (1+0.2im)*s(0.47, -1),
        (0.2-0.7im)*s(0.73, 1),
        (0.7+0.1im)*s(0.39, 1),
        (0.2+0.4im)*s(0.61, -1),
        (-0.3+0.1im)*s(0.55, -1),
    ]
end

function project(f, g, components, order)
    q = TPSOnset.LegendreRule(order)
    d = g.ds
    dx = 32 / g.n
    V = K._legendre(q.x, d) .* transpose(sqrt.((2 .* (0:d-1) .+ 1) ./ dx))
    values = zeros(ComplexF64, d, g.n, components)
    for c = 1:g.n
        x = -16 .+ ((c - 0.5) .+ q.x ./ 2) .* dx
        sampled = reduce(hcat, f.(x))
        size(sampled) == (components, order) || error("wrong profile shape")
        values[:, c, :] = V' * ((q.w .* (dx / 2)) .* transpose(sampled))
    end
    return vec(values)
end

function densities(x, src)
    phi = T.potential(src, x)[1]
    w = sqrt(2phi)
    nc = src.core_density * exp(phi - T.PHI0)
    # Independent positive-velocity integral at fixed x in physical velocity,
    # split at v/vt=sqrt(2Φ), not an orbit-period/energy quadrature.
    pass = 2T.NINF / sqrt(2π) * T._integrate(v -> exp(-(v - w) * (v + w) / 2), w, w + 12, 2e-13)
    beam = src.beam_amplitude * T._bump_area(phi, src.atol)
    all = T.densities(src, x).electron - nc
    return [beam, all - beam - pass, pass]
end

function sampled(g, coef, x)
    d = g.ds
    dx = 32 / g.n
    m = d * g.n
    ncomp = length(coef) ÷ m
    c = clamp.(floor.(Int, (x .+ 16) ./ dx) .+ 1, 1, g.n)
    V =
        K._legendre((x .- (-16 .+ (c .- 0.5) .* dx)) .* (2 / dx), d) .*
        transpose(sqrt.((2 .* (0:d-1) .+ 1) ./ dx))
    return [
        sum(V[i, l] * coef[(j-1)*m+(c[i]-1)*d+l] for l = 1:d) for i in eachindex(x), j = 1:ncomp
    ]
end

function convergence(dest)
    (ispath(dest) || islink(dest)) && error("new output directory required")
    mktempdir(dirname(dest)) do stage
        # 96 common cells resolve both nested partitions (N=24 and 32).
        nc = lcm(24, 32)
        q = TPSOnset.LegendreRule(16)
        x = vec([-16 + ((c - 0.5) + z / 2) * (32 / nc) for z in q.x, c = 1:nc])
        w = repeat(q.w .* (16 / nc), nc)
        weighted(a) = sqrt(sum(w .* abs2.(a)))
        comparisons = Dict{Tuple{Int,Symbol},Matrix{ComplexF64}}()
        io = open(joinpath(stage, "controls.csv"), "w")
        println(io, "grid,sector,population,work,J_norm,rel_delta_on_common_x")
        try
            for grid in ("coarse", "reference")
                g = native_orbits(grid)
                m = g.n * g.ds
                src = g.src
                rho = hcat(
                    [
                        K.orbit_density(g; population = pop) for pop in (:beam, :plateau, :passing)
                    ]...,
                )
                exact = reshape(project(x -> densities(x, src), g, 3, 48), m, 3)
                finer = reshape(project(x -> densities(x, src), g, 3, 80), m, 3)
                write(joinpath(stage, "$(grid)_orbit_density.f64"), rho)
                write(joinpath(stage, "$(grid)_projected_density.f64"), real.(finer))
                for (j, pop) in enumerate((:beam, :plateau, :passing))
                    referr = norm(finer[:, j] - exact[:, j]) / norm(finer[:, j])
                    err = norm(rho[:, j] - finer[:, j]) / norm(finer[:, j])
                    println(
                        grid,
                        " ",
                        pop,
                        " stationary velocity integral refinement=",
                        referr,
                        " orbit measure difference=",
                        err,
                    )
                    isfinite(err) && isfinite(referr) || error("nonfinite density control")
                end
                for (sector, s) in ((-1, 0.031 + 0.807im), (1, 0.047 + 0.936im))
                    f = project(x -> prescribed(x, sector), g, 5, 48)
                    f2 = project(x -> prescribed(x, sector), g, 5, 64)
                    norm(f - f2) < 1e-11 * norm(f2) ||
                        error("prescribed field projection unresolved")
                    for pop in (:beam, :plateau, :passing, :cold)
                        j = if pop == :cold
                            core = K.cold_core(;
                                n = g.n,
                                degree = g.ds - 1,
                                nx = grid == "coarse" ? 32 : 48,
                                parity = sector,
                            )
                            K.cold_action(core, s, f)
                        else
                            K.orbit_action(g, s, f; population = pop)
                        end
                        key = (sector, pop)
                        curve = sampled(g, j, x)
                        change = ""
                        if grid == "reference"
                            δ = weighted(curve - comparisons[key]) / weighted(curve)
                            isfinite(δ) || error("nonfinite refinement")
                            change = string(δ)
                        else
                            comparisons[key] = curve
                        end
                        println(
                            io,
                            join(
                                (grid, sector, pop, real(dot(view(f, 1:3m), j)), norm(j), change),
                                ',',
                            ),
                        )
                        flush(io)
                    end
                end
            end
        finally
            close(io)
        end
        mv(stage, dest)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: convergence.jl NEW_DIRECTORY")
    convergence(abspath(only(ARGS)))
end
