# Rotational diffusion on S².  Generate the inverse CDF here, not from recorded
# particles.  Coordinates/discretization follow the finite_mass heat_kernel.py
# recipe. At fixed relative speed the l-th moment is exp(-l(l+1)s/2).
struct HeatTable
    cosine::Matrix{Float64} # first index is polar-angle quantile, second log(s)
    logs0::Float64
    logscale::Float64
    function HeatTable(; ns::Int = 384, nq::Int = 2049, ntheta::Int = 2049)
        ns >= 16 && nq >= 129 && ntheta >= 129 || throw(ArgumentError("unresolved heat grid"))
        logs0 = log(0.002)
        logscale = (ns - 1) / log(20 / 0.002)
        q = [inv(1 + exp(-x)) for x in range(-24.0, 24.0; length = nq)]
        table = Matrix{Float64}(undef, nq, ns)
        for k = 1:ns
            s = exp(logs0 + (k - 1) / logscale)
            theta = range(0.0, min(pi, 10sqrt(s)); length = ntheta)
            mu = cos.(theta)
            p0, p1 = ones(ntheta), copy(mu)
            series = 1 .+ (3exp(-s)) .* p1
            for l = 2:(ceil(Int, sqrt(70 / s))+3)
                factor = (2l + 1) * exp(-l * (l + 1) * s / 2)
                @inbounds @simd for j in eachindex(mu)
                    next = ((2l - 1) * mu[j] * p1[j] - (l - 1) * p0[j]) / l
                    p0[j] = next
                    series[j] += factor * next
                end
                p0, p1 = p1, p0
            end
            pdf = 0.5 .* sin.(theta) .* series
            minimum(pdf) >= -1e-7 || error("negative heat kernel density")
            pdf .= max.(0, pdf)
            cdf = vcat(0.0, cumsum((step(theta) / 2) .* (pdf[2:end] .+ pdf[1:end-1])))
            abs(cdf[end] - 1) < 0.001 || error("unresolved heat kernel normalization")
            cdf ./= cdf[end]
            j = 1
            for h in eachindex(q)
                while cdf[j+1] < q[h]
                    j += 1
                end
                f = (q[h] - cdf[j]) / (cdf[j+1] - cdf[j])
                table[h, k] = cos(theta[j] + f * step(theta))
            end
        end
        return new(table, logs0, logscale)
    end
end

# Inputs from pair sampler: s >= 0, 0 <= u < 1. Clamps only out-of-table tails.
@inline function heat_cosine(h::HeatTable, s, u)
    iszero(s) && return 1.0
    s > 20 && return 2u - 1
    if s < 0.002
        invA = -expm1(-s)
        return clamp(1 + invA * log(u + (1 - u) * exp(-2 / invA)), -1.0, 1.0)
    end
    nq, ns = size(h.cosine)
    x = clamp((log(s) - h.logs0) * h.logscale, 0.0, Float64(ns - 1))
    y = clamp((log(u / (1 - u)) + 24) * ((nq - 1) / 48), 0.0, Float64(nq - 1))
    i, j = min(trunc(Int, x), ns - 2), min(trunc(Int, y), nq - 2)
    a, b = x - i, y - j
    @inbounds return (1 - a) * ((1 - b) * h.cosine[j+1, i+1] + b * h.cosine[j+2, i+1]) +
                     a * ((1 - b) * h.cosine[j+1, i+2] + b * h.cosine[j+2, i+2])
end

# Rotate a relative velocity by the angular heat law. Same center-of-mass split
# for equal and unequal masses. Degenerate relative velocities stay unchanged.
@inline function pair!(v, w, j, k, strength, a, beta, table, rng)
    @inbounds begin
        x, y, z = v[1, j] - w[1, k], v[2, j] - w[2, k], v[3, j] - w[3, k]
        h2 = x * x + y * y
        r2 = h2 + z * z
        r = sqrt(r2)
        c = heat_cosine(table, strength / max(r * r2, 1e-300), rand(rng))
        sp, cp = sincos(2pi * rand(rng))
        sa = sqrt(max(0.0, 1 - c * c))
        g = sqrt(h2)
        if g < 1e-140
            dx, dy, dz = r * sa * cp - x, r * sa * sp - y, (c - 1) * z
        else
            f = sa / g
            dx = (c - 1) * x + f * (r * cp * y + sp * z * x)
            dy = (c - 1) * y + f * (-r * cp * x + sp * z * y)
            dz = (c - 1) * z - sa * sp * g
        end
        v[1, j] += a * dx
        w[1, k] -= beta * dx
        v[2, j] += a * dy
        w[2, k] -= beta * dy
        v[3, j] += a * dz
        w[3, k] -= beta * dz
    end
    return nothing
end

function self_pairs!(v, n, strength, perm, table, rng)
    randperm!(rng, resize!(perm, n))
    interval = isodd(n) ? strength * n / (n - 1) : strength
    @inbounds for j = 1:2:(n-1)
        pair!(v, v, perm[j], perm[j+1], interval, 0.5, 0.5, table, rng)
    end
    return nothing
end

"""One ee, pp, then ep pairing sweep of equal-weight 3V markers (one column per marker)."""
function collide!(e, i, ne::Int, nref::Int, mass, dt, table::HeatTable, rng, perm::Vector{Int})
    ni = size(i, 2)
    size(e, 1) == size(i, 1) == 3 &&
        4 <= ne <= min(size(e, 2), ni) &&
        nref > 0 &&
        !Base.mightalias(e, i) || throw(ArgumentError("invalid or aliased species arrays"))
    isfinite(mass) && mass > 0 && isfinite(dt) && dt >= 0 ||
        throw(ArgumentError("invalid collision parameters"))
    dt == 0 && return nothing
    self_pairs!(e, ne, 4dt * (ne / nref), perm, table, rng)
    self_pairs!(i, ni, 4dt * (ni / nref) / mass^2, perm, table, rng)
    # Each electron gets one distinct proton. Unlike strength uses *proton*
    # density, not electron density, and the reduced-mass factor is squared.
    randperm!(rng, perm)
    beta = inv(1 + mass)
    strength = dt * (ni / nref) * (1 + inv(mass))^2
    @inbounds for j = 1:ne
        pair!(e, i, j, perm[j], strength, mass * beta, beta, table, rng)
    end
    return nothing
end
