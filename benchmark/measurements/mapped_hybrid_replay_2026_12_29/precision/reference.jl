using HybridPlasmaPIC, LinearAlgebra, Random, Test
const H = HybridPlasmaPIC
@show VERSION Threads.nthreads() BLAS.get_num_threads()
B(x) = BigFloat(x)
function diff_poly(xs, ys, target)
    # Lagrange interpolation derivative independent of production coefficients.
    sum(eachindex(xs)) do p
        y = ys[p]
        denom = prod((xs[p] - xs[q] for q in eachindex(xs) if q != p); init = one(BigFloat))
        weight = sum(
            (
                prod(
                    (target - xs[d] for d in eachindex(xs) if d != p && d != q);
                    init = one(BigFloat),
                ) for q in eachindex(xs) if p != q
            );
            init = zero(BigFloat),
        )
        y * weight / denom
    end
end
function divref(g, ar, at, ap, i, j, k)
    n, m, l = gridsize(g)
    r(q) = B(g.r[q])
    c(q) = B(cos(g.θ[q]))
    R(p, q) = B(g.R0) + r(p) * c(q)
    J(p, q) = r(p) * R(p, q)
    range =
        i == 1 || (n == 3 && i == 2) ? (1:3) :
        i == n ? (n-2:n) : i == 2 ? (1:4) : i == n - 1 ? (n-3:n) : (i-2:i+2)
    nodes = [B(p) - B(0.5) for p in range]
    vals = [J(p, j) * B(ar[p, j, k]) for p in range]
    if i == 1 || (n == 3 && i == 2)
        pushfirst!(nodes, zero(BigFloat))
        pushfirst!(vals, zero(BigFloat))
    end
    radial = diff_poly(nodes, vals, B(i) - B(0.5)) / B(g.dr)
    jp, jm, kp, km = mod1(j + 1, m), mod1(j - 1, m), mod1(k + 1, l), mod1(k - 1, l)
    polar = (R(i, jp) * B(at[i, jp, k]) - R(i, jm) * B(at[i, jm, k])) / (2 * B(g.dθ))
    az = r(i) * (B(ap[i, j, kp]) - B(ap[i, j, km])) / (2 * B(g.dφ))
    return typeof(g.R0)((radial + polar + az) / J(i, j))
end
