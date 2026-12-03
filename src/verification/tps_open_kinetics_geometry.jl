"""Poisson compatibility check for the symmetric open source on [-16,16].
Refines all resolved ion-density minima on the Table I spatial-feature grid;
this numerical gate does not assert a continuum positivity theorem.
"""
function audit_open_source(src::TPSTrapped.Source = TPSTrapped.reference_source())
    # 401 points resolve the narrowest profile scale (wc/8) by at least eight
    # samples and the corrugation wavelength by at least sixteen samples.
    grid = range(-16.0, 16.0; length = 401)
    state = TPSTrapped.densities.(Ref(src), grid)
    all(p -> isfinite(p.ion) && p.electron > 0 && p.phi >= 0, state) ||
        throw(ArgumentError("invalid open-source density or passing potential"))
    face = max(abs(first(state).phi), abs(last(state).phi))
    face <= 1e-10 || throw(ArgumentError("matching faces are not in the uniform exterior"))
    ni = getproperty.(state, :ion)
    best, idx = findmin(ni)
    xmin = grid[idx]
    golden = (sqrt(5) - 1) / 2
    for i = 2:length(ni)-1
        ni[i] <= min(ni[i-1], ni[i+1]) || continue
        a = grid[i-1]
        b = grid[i+1]
        c = b - golden * (b - a)
        d = a + golden * (b - a)
        f(x) = TPSTrapped.densities(src, x).ion
        fc, fd = f(c), f(d)
        for _ = 1:40
            if fc < fd
                b, d, fd = d, c, fc
                c = b - golden * (b - a)
                fc = f(c)
            else
                a, c, fc = c, d, fd
                d = a + golden * (b - a)
                fd = f(d)
            end
        end
        candidate, x = fc < fd ? (fc, c) : (fd, d)
        if candidate < best
            best, xmin = candidate, x
        end
    end
    tighter =
        TPSTrapped.Source(src.corrugation, src.core_density, src.beam_amplitude, src.atol / 100)
    refined = TPSTrapped.densities(tighter, xmin).ion
    uncertainty = abs(best - refined)
    refined > uncertainty ||
        throw(ArgumentError("nonpositive or unresolved ion density $refined at x=$xmin"))
    return (;
        minimum_ion_density = refined,
        position = xmin,
        quadrature_change = uncertainty,
        face_potential = face,
    )
end

# Only the geometry needs more than Float64. Direct differences at h≈-Φ₀
# can be < 10^-21. Carry h, turning points, and the sine-squared change of
# coordinate in BigFloat, converting *after* evaluating the positive margin.
# The constants below use the same Table I profile as TPSTrapped.potential.
function _orbit_phi(src, x::BigFloat)
    g(x, w, k) = exp(-((x / w)^k) / 2)
    return (TPSTrapped.PHI0 - src.corrugation) * g(x, 8, 6) +
           0.2 * (g(x - 4, 2 / 3, 2) + g(x + 4, 2 / 3, 2)) +
           src.corrugation * g(x, 16 / 3, 8) * cos(3.2x)
end

function _bracket(f, a, b, steps)
    fa, fb = f(a), f(b)
    iszero(fa) && return a
    iszero(fb) && return b
    signbit(fa) != signbit(fb) || error("unbracketed turning point")
    for _ = 1:steps
        c = (a + b) / 2
        (a == c || b == c) && return c
        fc = f(c)
        iszero(fc) && return c
        if signbit(fc) == signbit(fa)
            a = c
        else
            b = c
        end
    end
    return (a + b) / 2
end

function _mesh(src::TPSTrapped.Source, n::Int, sub::Int)
    edges = collect(range(-16.0, 16.0; length = n * sub + 1))
    # The Table I even profile has both the broad well and narrow, oscillatory
    # internal extrema. Split support and energy at every critical point.
    sample = range(-16.0, 16.0; length = max(1001, 20n + 1))
    slope(x) = TPSTrapped.potential(src, x)[2]
    y = slope.(sample)
    critical = Float64[]
    for i = 1:length(y)-1
        if i > 1 && y[i] == 0 && signbit(y[i-1]) != signbit(y[i+1])
            push!(critical, sample[i])
        end
        if y[i] * y[i+1] < 0
            push!(critical, round(_bracket(slope, sample[i], sample[i+1], 64); digits = 12))
        end
    end
    sort!(unique!(critical))
    return sort!(unique!(vcat(edges, critical))), critical
end

function _antiderivative(g)
    n = length(g.x)
    V = _legendre(g.x, n + 1)
    A = zeros(n, n)
    A[:, 1] = g.x .+ 1
    for k = 1:n-1
        A[:, k+1] = (V[:, k+2] - V[:, k]) / (2k + 1)
    end
    return A * Diagonal((2 .* (0:n-1) .+ 1) ./ 2) * (transpose(view(V, :, 1:n)) .* g.w')
end

# Local spatial observation matrices for an oriented monotone leg; cell=0
# retains the time-of-flight of excursions beyond a face, not their forcing.
function _project_leg!(u0, ux, cell, j, width, a, b, x, dxdu, speed, n, q, iq, span = 32.0)
    t = dxdu ./ speed
    τ = dot(q.w, t)
    width[j] = τ
    isfinite(τ) && τ > 0 || error("invalid orbit transit time")
    mid = Float64((a + b) / 2)
    -span / 2 < mid < span / 2 || return
    ds = size(u0, 2)
    dt = size(u0, 1)
    dx = span / n
    c = floor(Int, (mid + span / 2) / dx) + 1
    1 <= c <= n || error("field cell not resolved")
    cell[j] = c
    basis = _legendre((x .- (-span / 2 + (c - 0.5) * dx)) .* (2 / dx), ds)
    basis .*= transpose(sqrt.((2 .* (0:ds-1) .+ 1) ./ dx))
    P = _legendre((2 / τ) .* (iq * t) .- 1, dt)
    weighted = transpose(P) .* ((2 .* (0:dt-1) .+ 1) ./ τ)
    u0[:, :, j] = weighted * ((q.w .* t) .* basis)
    ux[:, :, j] = weighted * ((q.w .* dxdu) .* basis)
end

function _trapped_legs(
    src::TPSTrapped.Source,
    n::Int,
    ds::Int,
    dt::Int,
    edges::Vector{BigFloat},
    left::BigFloat,
    right::BigFloat,
    h::BigFloat,
    weight::BigFloat,
    q::LegendreRule,
    zbig::Vector{BigFloat},
    iq::Matrix{Float64},
)
    bounds = vcat(left, filter(x -> left + 1e-12 < x < right - 1e-12, edges), right)
    ns = length(bounds) - 1
    width = zeros(2ns)
    cells = zeros(Int, 2ns)
    u0 = zeros(dt, ds, 2ns)
    ux = zero(u0)
    phasesign = (-1.0) .^ (0:dt-1)
    arc = right - left
    angle = [asin(sqrt((x - left) / arc)) for x in bounds]
    for j = 1:ns
        da = (angle[j+1] - angle[j]) / 2
        center = (angle[j] + angle[j+1]) / 2
        θ = center .+ da .* zbig
        x = left .+ arc .* sin.(θ) .^ 2
        jac = Float64.(arc .* da .* sin.(2 .* θ))
        margins = [h + _orbit_phi(src, t) for t in x]
        all(>(0), margins) ||
            error("nonpositive trapped interior energy margin, h=$h interval $(bounds[j:j+1])")
        speed = TPSTrapped.VT .* sqrt.(2 .* Float64.(margins))
        _project_leg!(
            u0,
            ux,
            cells,
            j,
            width,
            bounds[j],
            bounds[j+1],
            Float64.(x),
            jac,
            speed,
            n,
            q,
            iq,
        )
        r = 2ns + 1 - j
        width[r] = width[j]
        cells[r] = cells[j]
        u0[:, :, r] .= phasesign .* view(u0, :, :, j)
        ux[:, :, r] .= (-phasesign) .* view(ux, :, :, j)
    end
    return OrbitLegs(true, Float64(h), Float64(weight), width, cells, u0, ux)
end

function _trapped_mesh(src, n, ds, dt, edges, critical, order, panel, q, iq)
    bedges = BigFloat.(edges)
    zbig = BigFloat.(q.x)
    cv = BigFloat.(critical)
    # Support-change energies, extrema, nonanalytic joins of f and f', and
    # the exact separatrix. Retain its tiny final panel, including outer legs.
    cuts = [-_orbit_phi(src, x) for x in bedges]
    filter!(x -> x < -1e-14, cuts)
    append!(
        cuts,
        [
            -TPSTrapped.JOIN,
            TPSTrapped.HB - TPSTrapped.DH,
            TPSTrapped.HB,
            TPSTrapped.HB + TPSTrapped.DH,
        ],
    )
    sort!(cuts)
    energy = [first(cuts)]
    for h in cuts[2:end]
        h - last(energy) > 1e-12 && push!(energy, h)
    end
    push!(energy, zero(BigFloat))
    g = LegendreRule(order)
    θ = (BigFloat.(g.x) .+ 1) .* (big(π) / 4)
    shift = sin.(θ) .^ 2
    measure = (big(π) / 4) .* sin.(2 .* θ) .* g.w
    tr = OrbitLegs[]
    φc = [_orbit_phi(src, c) for c in cv]
    for k = 1:length(energy)-1
        span = energy[k+1] - energy[k]
        pieces = ceil(Int, span / panel)
        step = span / pieces
        for part = 0:pieces-1, j in eachindex(shift)
            h = energy[k] + step * (part + shift[j])
            weight = TPSTrapped.VT^2 * step * measure[j]
            edge = BigFloat(16)
            margin(x) = _orbit_phi(src, x) + h
            for _ = 1:80
                margin(edge) < 0 && break
                edge *= 1.35
            end
            fe = margin(edge)
            fe < 0 || error("unbounded trapped orbit")
            pts = [-edge; cv; edge]
            fpts = [fe; φc .+ h; fe]
            roots = BigFloat[]
            for i = 1:length(pts)-1
                if signbit(fpts[i]) != signbit(fpts[i+1])
                    push!(roots, _bracket(margin, pts[i], pts[i+1], 108))
                end
            end
            !isempty(roots) && iseven(length(roots)) ||
                error("unresolved trapped turning points h=$h")
            for i = 1:2:length(roots)
                left, right = roots[i], roots[i+1]
                margin((left + right) / 2) > 0 || error("invalid trapped interval")
                push!(
                    tr,
                    _trapped_legs(src, n, ds, dt, bedges, left, right, h, weight, q, zbig, iq),
                )
            end
        end
    end
    return tr
end

function _passing_mesh(src, n, ds, dt, edges, nodes, q, iq; span = 32.0)
    pa = OrbitLegs[]
    ns = length(edges) - 1
    signs = (-1.0) .^ (0:dt-1)
    for v in nodes
        width = zeros(ns)
        cell = zeros(Int, ns)
        u0 = zeros(dt, ds, ns)
        ux = zero(u0)
        for j = 1:ns
            a, b = edges[j], edges[j+1]
            dx = (b - a) / 2
            x = (a + b) / 2 .+ dx .* q.x
            speed = sqrt.(v^2 .+ (2TPSTrapped.VT^2) .* first.(TPSTrapped.potential.(Ref(src), x)))
            _project_leg!(u0, ux, cell, j, width, a, b, x, dx, speed, n, q, iq, span)
        end
        if v < 0
            reverse!(width)
            reverse!(cell)
            u0 = reverse(u0; dims = 3) .* signs
            ux = reverse(ux; dims = 3) .* (-signs)
        end
        push!(pa, OrbitLegs(false, 0.5 * (v / TPSTrapped.VT)^2, 1.0, width, cell, u0, ux))
    end
    return pa
end

"""Initialize the Table I trapped and passing response entirely in Julia from a
stationary source and explicit discretization. BigFloat (≥128-bit precision)
protects negative-energy quadrature and near-separatrix turning points. Negative
or unresolved energy margins are errors, never floored speeds. Orbit-time maps
and subsequent frequency-dependent solves use Float64/ComplexF64.
"""
function orbit_model(;
    n::Int = 32,
    degree::Int = 7,
    orbit_degree::Int = 7,
    energy_order::Int = 12,
    energy_panel_width::Real = 3.0,
    orbit_subcells::Int = 2,
    geometry_order::Int = 32,
    exterior_nx::Int = 24,
    perpendicular_degree::Int = 2,
    source::TPSTrapped.Source = TPSTrapped.reference_source(),
)
    n >= 1 &&
        degree >= 0 &&
        0 <= orbit_degree <= 9 &&
        4 <= energy_order <= 256 &&
        max(4, 2max(degree, orbit_degree) + 2) <= geometry_order <= 256 &&
        orbit_subcells >= 1 &&
        isfinite(energy_panel_width) &&
        energy_panel_width > 0 || throw(ArgumentError("invalid orbit discretization"))
    precision(BigFloat) >= 128 || throw(ArgumentError("BigFloat precision ≥128 bits required"))
    audit_open_source(source)
    q = LegendreRule(geometry_order)
    iq = _antiderivative(q)
    edges, critical = _mesh(source, n, orbit_subcells)
    v, w = _half_gauss(exterior_nx, 192)
    v .*= TPSTrapped.VT
    tr = _trapped_mesh(
        source,
        n,
        degree + 1,
        orbit_degree + 1,
        edges,
        critical,
        energy_order,
        energy_panel_width,
        q,
        iq,
    )
    pa = _passing_mesh(source, n, degree + 1, orbit_degree + 1, edges, v, q, iq)
    return _orbit_model(n, degree + 1, orbit_degree + 1, source, tr, pa, v, w, perpendicular_degree)
end
