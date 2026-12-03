using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves
using LinearAlgebra: eigen, norm, opnorm
include("io.jl")
include("branch_mesh.jl")

# This is a standalone consumer. Do not select a maximum from a truncated
# catalog, or use a duplicate/missing broad coordinate to bracket the peak.
function check_screen(broad, roots, peaks)
    mesh = broad_mesh()
    length(broad) == length(mesh.angles) * length(mesh.K) &&
        !isempty(roots) &&
        sort([r.angle for r in peaks]) == [60, 75, 90] || error("incomplete root screen")
    counted = Set{Tuple{Float64,Float64,Int}}()
    for a in mesh.angles
        band = sort(filter(r -> r.angle == a, broad); by = r -> r.K)
        length(band) == length(mesh.K) &&
            all(isapprox(r.K, k; rtol = 16eps()) for (r, k) in zip(band, mesh.K)) ||
            error("wrong or missing broad coordinate at angle $a")
        for r in band
            0 <= r.maxstep <= 0.11 && r.samples > 2 && min(r.min_hybrid, r.min_ordinary) > 0 ||
                error("unresolved broad contour at angle $a, K=$(r.K)")
            for (mode, w) in enumerate((r.ordinary, r.hybrid))
                n = round(Int, w)
                n in (0, 1) && abs(w - n) < 1e-8 || error("unresolved winding: $w")
                n == 1 && push!(counted, (a, r.K, mode))
            end
        end
    end
    for r in roots
        key = (r.angle, r.K, r.mode)
        key in counted || error("uncounted or duplicate root: $key")
        abs(r.omega_r) < 2r.K && 1e-8 < r.growth < 1.5r.K && 0 <= r.residual < 3.1e-13 ||
            error("unresolved growing root: $key")
        delete!(counted, key)
    end
    isempty(counted) || error("missing counted roots: $counted")
    return nothing
end

# Local K-angle refinement, initialized at the fastest *computed* broad root.
# This independently checks whether refining only the three plotted branches
# missed a faster neighboring angle. It is not a global growth bound.
function refine_local_peak(f, broad, roots)
    S, W = TPSSurface, TPSSurfaceWaves
    best = argmax(r -> r.growth, roots)
    grid = sort!(unique(r.K for r in broad if r.angle == best.angle))
    j = only(findall(==(best.K), grid))
    1 < j < length(grid) || error("growth peak is not bracketed on the broad K grid")
    angles = sort!(unique(r.angle for r in broad))
    i = only(findall(==(best.angle), angles))
    left, right = angles[max(1, i - 1)], angles[min(end, i + 1)]
    v0 = complex(best.omega_r, best.growth) / best.K
    trule = S._rule(96)
    function at_angle(degrees)
        g = W._geometry(f, sincos(deg2rad(degrees))...)
        function at_K(K)
            function equation(v)
                b = W._blocks(g, K, K * v, 400.0, 1 / 73440.0, 1 / 3, trule)
                return best.mode == 1 ? b.O : b.hybrid
            end
            r = W._analytic_root(equation, v0; tol = 2e-13)
            imag(r.omega) > 0 || error("left the counted growing branch")
            return (; z = K * r.omega, r.residual)
        end
        K = W._maximum_at(k -> imag(at_K(k).z), grid[j-1], grid[j+1]; xtol = 1e-13)
        r = at_K(K)
        return (; angle = degrees, K, r.z, r.residual)
    end
    angle = W._maximum_at(a -> imag(at_angle(a).z), left, right; xtol = 1e-7)
    p = argmax(r -> imag(r.z), (at_angle(left), at_angle(angle), at_angle(right)))
    return (;
        sampled_K = best.K,
        sampled_angle = best.angle,
        sampled_growth = best.growth,
        left_K = grid[j-1],
        right_K = grid[j+1],
        left_angle = left,
        right_angle = right,
        p.angle,
        peak_K = p.K,
        peak_r = real(p.z),
        peak_growth = imag(p.z),
        p.residual,
    )
end

function check_local_peak(root, out)
    broad = numeric_rows(joinpath(root, "broad.csv"))
    roots = numeric_rows(joinpath(root, "detected.csv"))
    peaks = numeric_rows(joinpath(root, "extrema.csv"))
    check_screen(broad, roots, peaks)
    p = refine_local_peak(TPSSurface.MatchedFamily(), broad, roots)
    plotted = argmax(r -> r.peak_growth, peaks)
    p.peak_growth >= p.sampled_growth &&
        abs(p.peak_growth - plotted.peak_growth) < 1e-12 &&
        abs(p.peak_K - plotted.peak_K) < 2e-10 &&
        abs(p.angle - plotted.angle) < 1e-4 ||
        error("plotted marker differs from refined fastest detected mode: $p")
    # Independently diagonalize the actual 3×3 wave matrix at the nonlinear
    # eigenfrequency. The null eigenvector must have in-plane components; a
    # zero of the scalar ordinary mode is not a hybrid Weibel root.
    matrix = TPSSurfaceWaves.maxwell_tensor(
        TPSSurface.MatchedFamily(),
        p.peak_K,
        deg2rad(p.angle),
        complex(p.peak_r, p.peak_growth);
        nt = 128,
    )
    eig = eigen(matrix)
    j = argmin(abs.(eig.values))
    v = eig.vectors[:, j]
    v ./= norm(v)
    check = (
        lambda_r = real(eig.values[j]),
        lambda_i = imag(eig.values[j]),
        relative_null_residual = norm(matrix * v) / opnorm(matrix),
        longitudinal_power = abs2(v[1]),
        transverse_power = abs2(v[2]),
        ordinary_power = abs2(v[3]),
    )
    check.relative_null_residual < 1e-10 &&
        min(check.longitudinal_power, check.transverse_power) > 0 &&
        check.ordinary_power < 1e-12 || error("fastest-mode null eigenvector unresolved: $check")
    publish(out) do stage
        table(joinpath(stage, "local_peak.csv"), [p])
        table(joinpath(stage, "null_eigenmode.csv"), [check])
    end
    println(p)
    println(check)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: verify_peak.jl FRESH_STABILITY_DIR NEW_CHECK_DIR")
    check_local_peak(ARGS...)
end
