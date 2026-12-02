# Driver columns at knots: t, b, ne, ni, Az_e, Dparallel_e, Dperp_e, Az_i.
struct Driver
    knots::Matrix{Float64}
    zero_times::Vector{Float64}
    function Driver(rows)
        k = Matrix{Float64}(rows)
        size(k, 1) == 8 && size(k, 2) >= 2 && all(isfinite, k) ||
            throw(ArgumentError("invalid physical driver"))
        t, b, ne, ni, _, dp, dx, _ = eachrow(k)
        all(>(0), diff(t)) &&
            all(>(0), ne) &&
            all(ne .<= ni) &&
            all(==(ni[1]), ni) &&
            all(>=(0), dp) &&
            all(>=(0), dx) || throw(ArgumentError("invalid times, densities or bath diffusion"))
        zero = [
            t[j] - b[j] * (t[j+1] - t[j]) / (b[j+1] - b[j]) for
            j = 1:length(b)-1 if b[j] > 0 >= b[j+1]
        ]
        return new(k, zero)
    end
end

function at(d::Driver, t::Real)
    ts = view(d.knots, 1, :)
    first(ts) <= t <= last(ts) || throw(ArgumentError("outside driver support"))
    j = min(searchsortedlast(ts, t), length(ts) - 1)
    f = (t - ts[j]) / (ts[j+1] - ts[j])
    value(i) = (1 - f) * d.knots[i, j] + f * d.knots[i, j+1]
    return (
        b = value(2),
        ne = value(3),
        ni = d.knots[4, 1],
        az = value(5),
        dpar = value(6),
        dperp = value(7),
        iaz = value(8),
    )
end

# Checkpoint continuation may use a different fall, but never a different past.
function prefix_sha(d::Driver, t)
    v = at(d, t)
    k = searchsortedlast(view(d.knots, 1, :), t)
    a = d.knots[:, 1:k]
    if a[1, end] != t
        a = hcat(a, [t, v.b, v.ne, v.ni, v.az, v.dpar, v.dperp, v.iaz])
    end
    return bytes2hex(sha256(reinterpret(UInt8, vec(a))))
end

struct Parameters
    nref::Int
    mass::Float64
    theta_i::Float64
    escape::Float64
    bath::Bool
    function Parameters(nref::Int; mass = 1836.15267, theta_i = 0.5, escape = 150.0, bath = true)
        nref >= 10 &&
            all(isfinite, (mass, theta_i, escape)) &&
            mass > 0 &&
            theta_i > 0 &&
            escape >= 0 || throw(ArgumentError("invalid open-box physical parameters"))
        return new(nref, mass, theta_i, escape, bath)
    end
end

function moments(v, n, mass)
    x = y = z = q = 0.0
    @inbounds @simd for j = 1:n
        a, b, c = v[1, j], v[2, j], v[3, j]
        x += a
        y += b
        z += c
        q += a * a + b * b + c * c
    end
    u = (x / n, y / n, z / n)
    return (; u, theta = mass * (q / n - sum(abs2, u)) / 1.5, energy = 0.5 * mass * q / n)
end

function maxwellian!(v, n, theta, mass, rng)
    a = view(v, :, 1:n)
    randn!(rng, a)
    m = moments(a, n, mass)
    f = sqrt(theta / m.theta)
    @inbounds for j = 1:n, d = 1:3
        a[d, j] = (a[d, j] - m.u[d]) * f
    end
    return nothing
end

# Each budget is ambient (px,py,pz,energy) per fixed reference count. Separate
# source terms prevent cancellation from concealing an unaccounted operation.
const Budget = NTuple{4,Float64}
const ZERO_BUDGET = (0.0, 0.0, 0.0, 0.0)
mutable struct Ledger
    initial::Budget
    density::Budget
    bath_e::Budget
    bath_i::Budget
    residence::Budget
    field::Budget
    added::Int
    removed::Int
    replaced::Int
end
mutable struct Box
    t::Float64
    e::Matrix{Float64} # protons set capacity; only columns 1:n are active
    i::Matrix{Float64}
    n::Int
    p::Parameters
    seed::Int
    rng::Xoshiro
    ledger::Ledger
    theta::Float64
end
function budget(me, mi, ne, ni, m)
    return (Tuple(ne * me.u[j] + ni * m * mi.u[j] for j = 1:3)..., ne * me.energy + ni * mi.energy)
end

function initialize(d::Driver, p::Parameters, seed::Int)
    t = d.knots[1, 1]
    v = at(d, t)
    abs(v.b) < 1e-12 || throw(ArgumentError("fresh preparation must start at zero current"))
    rng = Xoshiro(seed)
    n, ni = round(Int, v.ne * p.nref), round(Int, v.ni * p.nref)
    4 <= n <= ni || throw(ArgumentError("unresolved marker counts"))
    e, i = zeros(3, ni), zeros(3, ni)
    maxwellian!(e, n, 1.0, 1.0, rng)
    maxwellian!(i, ni, p.theta_i, p.mass, rng)
    me, mi = moments(e, n, 1.0), moments(i, ni, p.mass)
    l = Ledger(
        budget(me, mi, n / p.nref, ni / p.nref, p.mass),
        ntuple(_ -> ZERO_BUDGET, 5)...,
        0,
        0,
        0,
    )
    return Box(t, e, i, n, p, seed, rng, l, me.theta)
end

# Full laboratory-frame 3V mean and population covariance (not the covariance
# of binned centers). No observer consumes the preparation stream.
function mean_cov(v, n)
    a = view(v, :, 1:n)
    mu = vec(sum(a; dims = 2)) ./ n
    centered = a .- mu
    return mu, (centered * centered') ./ n
end
function reset_electrons!(s::Box, d::Driver, seed::Int)
    any(t -> abs(t - s.t) < 1e-10, d.zero_times) && abs(at(d, s.t).b) < 1e-10 ||
        throw(ArgumentError("shape reset requires the falling zero-current event"))
    e = view(s.e, :, 1:s.n)
    mu, C = mean_cov(e, s.n)
    z = randn(Xoshiro(seed), 3, s.n)
    mz, Cz = mean_cov(z, s.n)
    z .-= mz
    e .= cholesky(Symmetric(C)).L * (cholesky(Symmetric(Cz)).L \ z) .+ mu
    m1, C1 = mean_cov(e, s.n)
    em, ec = maximum(abs, m1 - mu), maximum(abs, C1 - C)
    em < 1e-11 && ec < 1e-11 || error("tensor reset changed protected moments")
    s.theta = moments(e, s.n, 1.0).theta
    return (mean_error = em, covariance_error = ec, seed = seed)
end

function marginal(v, n, ion::Bool)
    mu, C = mean_cov(v, n)
    z = view(v, 3, 1:n)
    lo, hi = extrema(z)
    C[3, 3] > 0 && isfinite(lo + hi) || error("degenerate marginal")
    h = ion ? 0.025 * sqrt(C[3, 3]) : 0.02
    low, high = floor(Int, lo / h) - 1, ceil(Int, hi / h) + 1
    edges = (low:high) .* h
    counts = zeros(Int, length(edges) - 1)
    for x in z
        counts[searchsortedlast(edges, x)] += 1
    end
    sum(counts) == n || error("incomplete marginal")
    return (
        counts = counts,
        edges = edges,
        count = n,
        mean = mu[3],
        variance = C[3, 3],
        mean3 = mu,
        covariance = C,
        skewness = sum(x -> (x - mu[3])^3, z) / (n * C[3, 3]^1.5),
        extrema = (lo, hi),
    )
end
function observe(s::Box, d::Driver)
    ni = size(s.i, 2)
    return (
        t = s.t,
        ne = s.n / s.p.nref,
        ni = ni / s.p.nref,
        nref = s.p.nref,
        beam_current = at(d, s.t).b,
        e = marginal(s.e, s.n, false),
        i = marginal(s.i, ni, true),
    )
end
