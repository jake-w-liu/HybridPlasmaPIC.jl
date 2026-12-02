using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves
include("io.jl")
include("branch_mesh.jl")

function branch!(curves, special, angle, seed, f)
    W = TPSSurfaceWaves
    theta = deg2rad(angle)
    function root_at(K, v, nt = 64)
        eq = W._mode_evaluator(f, K, theta, 400.0, 1 / 73440.0, 1 / 3, nt)
        p = W._analytic_root(z -> last(eq(K * z)), v; tol = 2e-13)
        return (; v = p.omega, p.residual)
    end
    grid = branch_mesh(angle)
    branch = NamedTuple[]
    for K in grid
        p = root_at(K, seed)
        step = abs(p.v - seed)
        step < 0.1 || error("phase jump at $angle $K")
        push!(branch, (; K, v = p.v, p.residual, step))
        seed = p.v
        imag(seed) < 0 && break
    end
    length(branch) >= 3 &&
        all(imag(row.v) > 0 for row in branch[1:end-1]) &&
        imag(branch[end].v) < 0 || error("no growing-to-damped bracket")
    rev = seed
    for row in reverse(branch)
        r = root_at(row.K, rev, 128)
        rev = r.v
        z = row.K * row.v
        shift = abs(z - row.K * rev)
        shift < 1e-10 || error("unresolved forward/backward roots")
        push!(
            curves,
            (;
                angle,
                row.K,
                omega_r = real(z),
                growth = imag(z),
                row.residual,
                reverse_r = real(row.K * rev),
                reverse_i = imag(row.K * rev),
                reverse_residual = r.residual,
                reverse_shift = shift,
            ),
        )
    end
    a, b = branch[end-1:end]
    solve_marg(K) = K * root_at(K, a.v + (b.v - a.v) * (K - a.K) / (b.K - a.K), 128).v
    cut = W._zero_between(K -> imag(solve_marg(K)), a.K, b.K; xtol = 2e-16)
    zm = solve_marg(cut)
    imax = argmax([row.K * imag(row.v) for row in branch])
    1 < imax < length(branch) || error("unbracketed peak")
    solve_peak(K) = K * root_at(K, branch[imax].v, 128).v
    Kp = W._maximum_at(K -> imag(solve_peak(K)), branch[imax-1].K, branch[imax+1].K; xtol = 1e-14)
    zp = solve_peak(Kp)
    push!(
        special,
        (;
            angle,
            left = a.K,
            right = b.K,
            left_growth = a.K * imag(a.v),
            right_growth = b.K * imag(b.v),
            cut,
            cut_r = real(zm),
            cut_i = imag(zm),
            peak_K = Kp,
            peak_r = real(zp),
            peak_growth = imag(zp),
        ),
    )
    return Kp, zp
end

function generate_stability(out)
    W = TPSSurfaceWaves
    f = TPSSurface.MatchedFamily()
    c = 400.0
    publish(out) do stage
        broad, roots, branches, special, ny, penrose, nmins = [NamedTuple[] for _ = 1:7]
        for angle in range(0, 90; length = 13), K in logrange(0.01 / c, 3 / c; length = 29)
            r = W.detected_branch(f, K, deg2rad(angle))
            m = r.count
            push!(
                broad,
                (;
                    angle,
                    K,
                    m.ordinary,
                    m.hybrid,
                    m.maxstep,
                    m.samples,
                    m.min_ordinary,
                    m.min_hybrid,
                ),
            )
            for v in r.roots
                push!(
                    roots,
                    (;
                        angle,
                        K,
                        v.mode,
                        omega_r = real(v.omega),
                        growth = imag(v.omega),
                        v.residual,
                    ),
                )
            end
        end
        println("broad bounded count: $(length(roots)) roots at $(length(broad)) K-angle pairs")
        flush(stdout)
        table(joinpath(stage, "broad.csv"), broad)
        table(joinpath(stage, "detected.csv"), roots)
        for angle in (60, 75, 90)
            i = findfirst(r -> r.mode == 2 && r.angle == angle, roots)
            isnothing(i) && error("no detected branch seed at $angle")
            r = roots[i]
            branch!(branches, special, angle, complex(r.omega_r, r.growth) / r.K, f)
        end
        sort!(branches; by = r -> (r.angle, r.K))
        table(joinpath(stage, "branches.csv"), branches)
        table(joinpath(stage, "extrema.csv"), special)
        static = W.perpendicular_cutoff(f)
        abs(static.K - last(special).cut) < 1e-11 || error("independent static cutoff discrepancy")
        table(joinpath(stage, "static.csv"), [static])
        peak = argmax(r -> r.peak_growth, special)
        for dense in (false, true)
            grid =
                dense ? [(0.03, a) for a in (0.0, 45.0, 90.0)] :
                [(K, a) for K in (0.03, 0.06, 0.1, 0.3, 1.0) for a in range(0.0, 90.0; length = 13)]
            pushfirst!(grid, (peak.peak_K, Float64(peak.angle)))
            eta = dense ? 2e-7 : 1e-6
            for (K, angle) in grid
                d = W.bulk_contour(f, K, deg2rad(angle); eta, dense)
                push!(
                    ny,
                    (;
                        dense = Int(dense),
                        K,
                        angle,
                        eta,
                        d.R,
                        d.ordinary,
                        d.hybrid,
                        d.min_ordinary,
                        d.min_hybrid,
                        d.maxstep,
                        d.samples,
                    ),
                )
            end
        end
        table(joinpath(stage, "nyquist.csv"), ny)
        println("continued $(length(branches)) roots; $(length(ny)) upper-half-plane contours")
        flush(stdout)
        for tr in (1 / 3, 0.5, 1.0), angle in range(0, 90; length = 201)
            p = W.penrose_minima(f, deg2rad(angle); Ti_Te = tr)
            push!(nmins, (; tr, angle, n = length(p)))
            for r in p
                push!(penrose, (; tr, angle, r...))
            end
        end
        table(joinpath(stage, "minima_counts.csv"), nmins)
        table(joinpath(stage, "penrose.csv"), penrose)
        # Final time-scale panel: rates from fresh eigenvalues, not a pulse fit.
        plus, minus = [imag(TPSSurface.surface_pole(f, k).omega) for k in (0.1, -0.1)]
        table(
            joinpath(stage, "timescales.csv"),
            [
                (;
                    t,
                    plus = exp(-plus * t),
                    minus = exp(-minus * t),
                    bulk = exp(peak.peak_growth * t),
                ) for t in range(0, 220; length = 401)
            ],
        )
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_stability(only(ARGS))
end
