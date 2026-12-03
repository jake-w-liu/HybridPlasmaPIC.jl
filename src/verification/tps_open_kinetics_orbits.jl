# Within a time cell of duration τ, the exact (projected) causal Green kernel
# is exp(-s(t-u)) on u≤t. Integrating first *along a line of constant lag*
# gives one polynomial correlation C_ab(x) in x=(t-u)/τ, degree a+b+1.
# Thus all d² entries use the same 2d exponential Legendre moments.
function _legendre(z, n)
    V = ones(length(z), n)
    n > 1 && (V[:, 2] = z)
    for k = 2:n-1
        V[:, k+1] = ((2k - 1) .* z .* view(V, :, k) .- (k - 1) .* view(V, :, k - 1)) ./ k
    end
    return V
end

struct PhaseRule
    d::Int
    x::Vector{Float64}
    weighted::Matrix{Float64}
    correlation::Matrix{Float64}
    sign::Vector{Float64}
end

function PhaseRule(d::Int)
    1 <= d <= 10 || throw(ArgumentError("supported orbit-time degrees are 0 through 9"))
    n = 2d
    q = LegendreRule(max(n, 4))
    x = (q.x .+ 1) ./ 2
    w = q.w ./ 2
    lag = _legendre(q.x, n)
    C = zeros(d * d, length(x))
    for (i, a) in enumerate(x)
        y = (1 - a) .* x
        test = _legendre(2 .* (y .+ a) .- 1, d)
        trial = _legendre(2 .* y .- 1, d)
        C[:, i] = vec(test' * (((1 - a) .* w) .* trial))
    end
    corr = (C .* w') * lag * Diagonal(2 .* (0:n-1) .+ 1)
    q2 = LegendreRule(max(40, 3n))
    W = transpose(_legendre(q2.x, n)) .* (q2.w ./ 2)'
    return PhaseRule(d, (q2.x .+ 1) ./ 2, W, corr, (-1.0) .^ (0:d-1))
end

# Bounded oscillatory argument: Gaussian quadrature directly resolves the
# exponential. At large |sτ| use integration by parts rather than quadrature
# across unresolvable oscillations or an unresolved causal boundary layer.
function _lag!(mom, p, z, decay)
    n = length(mom)
    if abs(z) <= max(32, n^2 / 5)
        fill!(mom, 0im)
        @inbounds for j in eachindex(p.x)
            e = exp(-z * p.x[j])
            for k = 1:n
                mom[k] += p.weighted[k, j] * e
            end
        end
    else
        mom[1] = -expm1(-z) / z
        mom[2] = (2mom[1] - 1 - decay) / z
        @inbounds for k = 2:n-1
            mom[k+1] = mom[k-1] + 2(2k - 1) * mom[k] / z
        end
    end
end

# Moment of incoming and ending characteristic and same-cell forced response
# in each leg. Polynomials are unnormalized ordinary Legendre in t/τ∈[0,1].
function _phase(p::PhaseRule, s, widths; local_block = true, damping = nothing)
    d = p.d
    ns = length(widths)
    ee = Vector{ComplexF64}(undef, ns)
    lm = Matrix{ComplexF64}(undef, d, ns)
    lp = similar(lm)
    dd = Array{ComplexF64}(undef, local_block ? d * d : 0, ns)
    moments = zeros(ComplexF64, 2d, ns)
    for j = 1:ns
        τ = widths[j]
        z = isnothing(damping) ? s * τ : (s + damping[j]) * τ
        ee[j] = exp(-z)
        v = view(moments, :, j)
        _lag!(v, p, z, ee[j])
        for a = 1:d
            lm[a, j] = τ * v[a]
            lp[a, j] = p.sign[a] * lm[a, j]
        end
        local_block && (v .*= τ^2)
    end
    local_block && mul!(dd, p.correlation, moments)
    return ee, lm, lp, reshape(dd, local_block ? d : 0, d, ns)
end

# A cell's two observation matrices are (orbit-time degree, DG degree), acting
# on the single spatial support indexed by `cell`. Outside the field support
# the orbit still accrues its full time delay, but its basis is identically zero.
struct OrbitLegs
    periodic::Bool
    h::Float64
    weight::Float64
    width::Vector{Float64}
    cell::Vector{Int}
    u0::Array{Float64,3}
    ux::Array{Float64,3}
end

struct OrbitModel
    n::Int
    ds::Int
    phase::PhaseRule
    src::TPSTrapped.Source
    trapped::Vector{OrbitLegs}
    passing::Vector{OrbitLegs}
    velocities::Vector{Float64}
    weights::Vector{Float64}
    beta::Vector{Float64}
    vectors::Matrix{ComplexF64}
    vertices::Matrix{ComplexF64}

    function OrbitModel(
        n,
        ds,
        phase::PhaseRule,
        src::TPSTrapped.Source,
        trapped::Vector{OrbitLegs},
        passing::Vector{OrbitLegs},
        velocities,
        weights,
        beta,
        vectors,
        vertices,
    )
        return new(
            n,
            ds,
            phase,
            src,
            trapped,
            passing,
            velocities,
            weights,
            beta,
            vectors,
            vertices,
        )
    end
end

function _orbit_model(n, ds, dt, source, tr, pa, v, w, perp)
    all(isfinite, v) &&
        all(isfinite, w) &&
        all(>(0), w) &&
        all(>(0), diff(v)) &&
        abs(dot(w, (v ./ TPSTrapped.VT) .^ 2) - 1) < 1e-11 &&
        abs(dot(w, abs.(v)) / TPSTrapped.VT - sqrt(2 / π)) < 1e-11 &&
        abs(sum(w) - 1) < 1e-12 &&
        isapprox(v, -reverse(v); rtol = 1e-13) &&
        isapprox(w, reverse(w); rtol = 1e-13) || error("invalid half-range measure")
    gyro = _gyro(perp, TPSTrapped.VT, 1.5, 0.35)
    vertices = gyro.vertices .* [1.0, TPSTrapped.VT, TPSTrapped.VT]
    return OrbitModel(
        n,
        ds,
        PhaseRule(dt),
        source,
        tr,
        pa,
        v,
        w,
        gyro.modes.values,
        gyro.modes.vectors,
        vertices,
    )
end

"""Load freshly prepared, frequency-independent reference/coarse geometry from the
versioned `prepare_orbits.py` bridge. Checks the attached digest, dimensions,
positive quadrature, signed real basis and file exhaustion before any solve.
No frequencies, eigenvectors, distribution fits or current maps are accepted.
"""
function read_orbit_geometry(dir)
    path = joinpath(dir, "geometry.bin")
    digest = split(strip(read(joinpath(dir, "geometry.sha256"), String)))
    length(digest) == 2 &&
        digest[2] == "geometry.bin" &&
        digest[1] == open(io -> bytes2hex(sha256(io)), path) || error("bad orbit geometry digest")
    ENDIAN_BOM == 0x04030201 || error("little-endian geometry reader required")
    return open(path) do io
        String(read(io, 8)) == "TPSORB01" || error("wrong orbit geometry schema")
        n, ds, dt, nt, nx, perp = [Int(read(io, Int32)) for _ = 1:6]
        amp = read(io, Float64)
        (n, ds, dt, nx, perp) in ((24, 6, 6, 24, 2), (32, 8, 8, 24, 2)) &&
            0 < nt <= filesize(path) ÷ 48 || error("wrong orbit geometry resolution")
        src = TPSTrapped.reference_source(; corrugation = amp)
        audit_open_source(src)
        v = read!(io, zeros(nx))
        w = read!(io, zeros(nx))
        tr = OrbitLegs[]
        pa = OrbitLegs[]
        for i = 1:nt+nx
            closed = read(io, Int32)
            h = read(io, Float64)
            weight = read(io, Float64)
            q = Int(read(io, Int32))
            closed == Int(i <= nt) &&
                isfinite(h) &&
                isfinite(weight) &&
                weight > 0 &&
                q > 0 &&
                q <= (filesize(path) - position(io)) ÷ (12 + 16dt * ds) ||
                error("invalid geometry for orbit $i")
            width = read!(io, zeros(q))
            cell = Int.(read!(io, zeros(Int32, q)))
            u0 = read!(io, zeros(dt, ds, q))
            ux = read!(io, similar(u0))
            all(x -> isfinite(x) && x > 0, width) &&
                all(x -> 0 <= x <= n, cell) &&
                all(isfinite, u0) &&
                all(isfinite, ux) || error("invalid orbit-time basis $i")
            for b in eachindex(cell)
                if cell[b] == 0 && (!iszero(view(u0, :, :, b)) || !iszero(view(ux, :, :, b)))
                    error("unsupported segment has nonzero basis")
                end
            end
            if i <= nt
                h < 0 && iseven(q) && width == reverse(width) || error("invalid closed real orbit")
            else
                weight == 1 &&
                    h > 0 &&
                    isapprox(h, 0.5 * (v[i-nt] / TPSTrapped.VT)^2; rtol = 4eps()) ||
                    error("wrong passing velocity/energy")
            end
            push!(i <= nt ? tr : pa, OrbitLegs(i <= nt, h, weight, width, cell, u0, ux))
        end
        eof(io) || error("extra data after geometry")
        _orbit_model(n, ds, dt, src, tr, pa, v, w, perp)
    end
end

# Project current vertices [vx,vy,vz] against one perpendicular eigenchannel.
# For trapped orbits `weight` is vt² dh; the passing measure already includes
# the incident flux n_inf w_j |v_inf|, with F'=-F/vt² exactly.
function _trapped_coeff(src, h, pop)
    vt = TPSTrapped.VT
    join = TPSTrapped.JOIN
    plateau = pop == :beam ? 0.0 : TPSTrapped.NINF / sqrt(2π) * exp(-TPSTrapped._exponent(h))
    dplateau = -plateau * clamp(1 + h / join, 0.0, 1.0)
    z = (h - TPSTrapped.HB) / TPSTrapped.DH
    b = pop == :plateau ? 0.0 : src.beam_amplitude
    f = plateau + b * TPSTrapped._bump(h)
    dh = dplateau - 8b * z * max(0.0, 1 - z^2)^3 / TPSTrapped.DH
    return (f / vt, dh / vt^3)
end

function _each_orbit(action, g, pop)
    pop in (:all, :trapped, :passing, :plateau, :beam) ||
        throw(ArgumentError("unknown orbit population"))
    if pop != :passing
        for o in g.trapped
            action(o, _trapped_coeff(g.src, o.h, pop)...)
        end
    end
    if pop in (:all, :passing)
        for (j, o) in enumerate(g.passing)
            f = TPSTrapped.NINF * g.weights[j] * abs(g.velocities[j])
            action(o, f, -f / TPSTrapped.VT^2)
        end
    end
end

function _force_vertices(v, f, df)
    fT = f / TPSTrapped.VT^2
    return (
        -df * conj(v[1]),
        fT * conj(v[2]),
        fT * conj(v[3]),
        (df + fT) * conj(v[3]),
        -(df + fT) * conj(v[2]),
    )
end

# Separate triangular sweep for zero-inflow forced response; the periodic
# initial trace is the exactly summed geometric return, not a bounce cutoff.
function _propagate(p, s, o, drive)
    d, nr, ns = size(drive)
    ee, lm, lp, dd = _phase(p, s, o.width)
    Y = similar(drive)
    incoming = zeros(ComplexF64, nr)
    enddrive = similar(incoming)
    for j = 1:ns
        X = view(drive, :, :, j)
        dest = view(Y, :, :, j)
        mul!(dest, view(dd, :, :, j), X)
        for r = 1:nr, a = 1:d
            dest[a, r] += lm[a, j] * incoming[r]
        end
        mul!(enddrive, transpose(X), view(lp, :, j))
        incoming .= ee[j] .* incoming .+ enddrive
    end
    if o.periodic
        denom = -expm1(-s * sum(o.width))
        iszero(denom) && error("singular closed-orbit resolvent")
        incoming ./= denom
        for j = 1:ns
            for r = 1:nr, a = 1:d
                Y[a, r, j] += lm[a, j] * incoming[r]
            end
            incoming .*= ee[j]
        end
    end
    return Y
end

function _accumulate_orbit!(J, g, o, s, F, f, df)
    ds = g.ds
    m = ds * g.n
    dt = g.phase.d
    nr = size(F, 2)
    ns = length(o.width)
    iszero(f) && iszero(df) && return
    # One scalar drive per gyro eigenchannel, not five separate orbit solves:
    # all electric/magnetic correlations are an outer product of current vertices.
    for (k, β) in enumerate(g.beta)
        v = view(g.vertices, :, k)
        iszero(v) && continue
        a, b, c, by, bz = _force_vertices(v, f, df)
        fx = a .* view(F, 1:m, :) .+ by .* view(F, 3m+1:4m, :) .+ bz .* view(F, 4m+1:5m, :)
        f0 = b .* view(F, m+1:2m, :) .+ c .* view(F, 2m+1:3m, :)
        drive = zeros(ComplexF64, dt, nr, ns)
        for (j, cell) in enumerate(o.cell)
            iszero(cell) && continue
            ix = (cell-1)*ds+1:cell*ds
            x = view(drive, :, :, j)
            mul!(x, view(o.u0, :, :, j), view(f0, ix, :))
            mul!(x, view(o.ux, :, :, j), view(fx, ix, :), 1.0, 1.0)
        end
        Y = _propagate(g.phase, s + im * β, o, drive)
        for (j, cell) in enumerate(o.cell)
            iszero(cell) && continue
            ix = (cell-1)*ds+1:cell*ds
            r = view(Y, :, :, j)
            # Integrate over dt and positive energy/incident flux measure.
            u = transpose(view(o.u0, :, :, j)) * r
            x = transpose(view(o.ux, :, :, j)) * r
            view(J, ix, :) .+= (o.weight * v[1]) .* x
            view(J, m .+ ix, :) .+= (o.weight * v[2]) .* u
            view(J, 2m .+ ix, :) .+= (o.weight * v[3]) .* u
        end
    end
end

"""Orbit contribution to (Jx,Jy,Jz) for a five-component field, half-range matched
passing particles having zero inflow. `:beam` and `:plateau` sum to `:trapped`;
`:all` adds `:passing` but **never** includes the separately solved localized cold core.
"""
function orbit_action(g::OrbitModel, λ, field::AbstractVecOrMat; population = :all)
    s = _causal(λ)
    m = g.ds * g.n
    size(field, 1) == 5m && size(field, 2) > 0 && all(isfinite, field) ||
        throw(ArgumentError("expected finite five-component DG field"))
    F = reshape(field, 5m, :)
    J = zeros(ComplexF64, 3m, size(F, 2))
    _each_orbit(g, population) do o, f, df
        _accumulate_orbit!(J, g, o, s, F, f, df)
    end
    all(isfinite, J) || error("nonfinite orbit current")
    return field isa AbstractVector ? vec(J) : J
end

"""Matched passing ports: `J_pass=K*F+Q*incoming`, `outgoing=T*incoming+H*F`.
Incoming is left-positive then right-negative; outgoing is left-negative then
right-positive. Within each face: increasing velocity, then perpendicular basis.
"""
function passing_traces(g::OrbitModel, λ)
    s = _causal(λ)
    np = length(g.beta)
    nx = length(g.velocities)
    m = g.n * g.ds
    nt = nx * np
    Q = zeros(ComplexF64, 3m, nt)
    T = zeros(ComplexF64, nt, nt)
    H = zeros(ComplexF64, nt, 5m)
    for (iv, o) in enumerate(g.passing)
        v = g.velocities[iv]
        amp = sqrt(TPSTrapped.NINF * g.weights[iv])
        invel = mod1(iv + nx ÷ 2, nx)
        ins = (invel-1)*np+1:invel*np
        outs = (iv-1)*np+1:iv*np
        starts = cumsum([0.0; o.width[1:end-1]])
        remaining = reverse(cumsum([0.0; reverse(o.width[2:end])]))
        for (k, β) in enumerate(g.beta)
            z = s + im * β
            _, lm, lp, _ = _phase(g.phase, z, o.width; local_block = false)
            lm .*= transpose(exp.(-z .* starts))
            lp .*= transpose(exp.(-z .* remaining))
            u = view(g.vectors, :, k)
            vert = view(g.vertices, :, k)
            T[outs, ins] .+= exp(-z * sum(o.width)) .* (u * u')
            for (j, cell) in enumerate(o.cell)
                iszero(cell) && continue
                for c = 1:3
                    M = c == 1 ? view(o.ux, :, :, j) : view(o.u0, :, :, j)
                    rows = (c-1)*m+(cell-1)*g.ds+1:(c-1)*m+cell*g.ds
                    obs = transpose(M) * view(lm, :, j)
                    force = transpose(M) * view(lp, :, j)
                    Q[rows, ins] .-= (amp * abs(v) * vert[c]) .* (obs * u')
                    H[outs, rows] .-=
                        (amp / TPSTrapped.VT^2 * conj(vert[c])) .* (u * transpose(force))
                end
            end
        end
    end
    all(isfinite, Q) && all(isfinite, T) && all(isfinite, H) ||
        error("nonfinite passing trace maps")
    return (; Q, T, H)
end

"""DG coefficients of the separately integrated trapped/incident orbit density.
The first orbit-time Legendre moment gives the full time integral of the basis.
"""
function orbit_density(g; population = :all)
    result = zeros(g.n * g.ds)
    _each_orbit(g, population) do o, f, df
        amplitude = o.weight * f
        for (i, c) in enumerate(o.cell)
            c == 0 && continue
            view(result, (c-1)*g.ds+1:c*g.ds) .+= (amplitude * o.width[i]) .* view(o.u0, 1, :, i)
        end
    end
    return result
end
