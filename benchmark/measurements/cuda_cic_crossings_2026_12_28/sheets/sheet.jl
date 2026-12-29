# Independent diagonal-sheet controls. No device or package stencil code.
using LinearAlgebra, Test
BLAS.set_num_threads(1)
const AMP = 1 / 16
const SIDE = 8.0
const WAVE = 2pi / SIDE
const ORIG = (8, 16, 32)
const OTHERS = (8, 16, 32, 64)
const CASES = (:classical, :parallel, :transverse)
const CENTER = (0.5,)
const NODE = (0.0,)
const QUARTER = (0.25,)
const ANTI = (0.25, 0.75)
const SHAPES = (:CIC, :TSC, :PCS)
function stream(D, case)
    U = zeros(3)
    if case === :parallel
        U[1:D] .= 0.5 / sqrt(D)
    elseif case === :transverse
        if D == 3
            U[1:2] .= (1, -1) .* (0.5 / sqrt(2))
        else
            U[D+1] = 0.5
        end
    else
        @assert case === :classical
    end
    return U
end
coord(η::Real, d) = η
coord(η::Tuple, d) = η[d]
function sheet(D, case, m, shifts = CENTER; A = AMP)
    U = stream(D, case)
    phase = vec([2 * (j + sum(coord(η, d) for d = 1:D)) / m for j = 0:m-1, η in shifts])
    q = A * cospi.(phase)
    return (; D, m, shifts, U, q, rel = case !== :classical)
end

# Power series in t², evaluating t=1 directly. Momentum perturbation f,
# gamma g and physical velocity components V are even in time. For each
# sheet, f'' = mean(P) - P with P the mean active physical velocity.
# g² = 1 + sum((U_d + f)^2) + sum(U_inactive²).
function continuum(spec; degree = 14)
    (; D, U, q, rel) = spec
    if !rel
        v = Float64[d <= D ? qi * cos(1) : 0 for d = 1:3, qi in q]
        x = Float64[qi * sin(1) for d = 1:D, qi in q]
        return (; x, v, u = copy(v))
    end
    m = length(q)
    f = zeros(m, degree + 2)
    f[:, 1] .= q
    g = similar(f)
    V = zeros(m, degree + 1, 3)
    P = zeros(m)
    for r = 0:degree
        for i = 1:m
            g2 = 0.0
            for d = 1:3, k = 0:r
                a = (k == 0 ? U[d] : 0) + (d <= D ? f[i, k+1] : 0)
                b = (r == k ? U[d] : 0) + (d <= D ? f[i, r-k+1] : 0)
                g2 += a * b
            end
            for k = 1:r-1
                g2 -= g[i, k+1] * g[i, r-k+1]
            end
            g[i, r+1] = r == 0 ? sqrt(1 + g2) : g2 / (2 * g[i, 1])
            P[i] = 0.0
            for d = 1:3
                val = (r == 0 ? U[d] : 0) + (d <= D ? f[i, r+1] : 0)
                for k = 1:r
                    val -= g[i, k+1] * V[i, r-k+1, d]
                end
                V[i, r+1, d] = val / g[i, 1]
                d <= D && (P[i] += V[i, r+1, d] / D)
            end
        end
        avg = sum(P) / m
        for i = 1:m
            f[i, r+2] = (avg - P[i]) / ((2r + 1) * (2r + 2))
        end
    end
    v = [sum(V[i, r+1, d] for r = 0:degree) for d = 1:3, i = 1:m]
    u = [U[d] + (d <= D ? sum(f[i, :]) : 0.0) for d = 1:3, i = 1:m]
    x = [sum(V[i, r+1, d] / (2r + 1) for r = 0:degree) for d = 1:D, i = 1:m]
    return (; x, v, u)
end
# Double phase and series resolution. For dyadic offsets the sub-grid
# phase is sampled exactly by doubling each offset on the finer lattice.
function exact(D, case, m, shifts = CENTER; A = AMP)
    ref = continuum(sheet(D, case, 2m, Tuple(2 .* shifts); A); degree = 17)
    idx = [1 + 2 * j + 2 * m * (l - 1) for j = 0:m-1, l in eachindex(shifts)]
    return (; x = ref.x[:, vec(idx)], v = ref.v[:, vec(idx)], u = ref.u[:, vec(idx)])
end

# Central cardinal B-spline via Cox-de Boor recursion.
@inline spline(::Val{1}, x) = max(0.0, 1 - abs(x))
@inline function spline(::Val{p}, x) where {p}
    a = (p + 1) / 2
    return ((a + x) * spline(Val(p - 1), x + 0.5) + (a - x) * spline(Val(p - 1), x - 0.5)) / p
end
function project!(W, base, x, spec, ::Val{p}) where {p}
    (; D, m, shifts) = spec
    fill!(W, 0)
    for i in axes(x, 2)
        W[1, i] = 1
        cell = mod(i - 1, m)
        offset = shifts[cld(i, m)]
        for d = 1:D
            y = coord(offset, d) + x[d, i] * (m / SIDE)
            low = floor(Int, y - (p + 1) / 2) + 1
            cell += low
            parts = ntuple(k -> spline(Val(p), y - (low + k - 1)), Val(p + 1))
            # In-place generating function product, from high degree to low.
            for l = (d-1)*p+1:-1:1
                z = W[l, i]
                W[l, i] = 0
                for j = 0:p
                    W[l+j, i] += z * parts[j+1]
                end
            end
        end
        base[i] = mod(cell, m) + 1
    end
end

# Odd real periodic inverse of d/dx on the diagonal. The Nyquist
# derivative is zero. Store G(j) once, only for j>0, and form each
# pair as equal/opposite contributions to the two grid sites.
function gausslaw(D, m)
    G = zeros(m)
    for j = 1:m÷2
        G[j+1] = 2sum(sinpi(2 * r * j / m) / r for r = 1:((m-1)÷2)) / (WAVE * D * m)
        G[m+1-j] = -G[j+1]
    end
    return G
end
function field!(E, G, rho)
    fill!(E, 0)
    for j in eachindex(rho), i = j+1:length(rho)
        E[i] += G[1+i-j] * rho[j]
        E[j] -= G[1+i-j] * rho[i]
    end
end
# A uniform background only contributes to the null mode. The stored
# reference rho includes mobile charge alone. Each mobile species has
# unit mass and |q|=1. Equal-weight pair cases divide by both populations.
function electrostatic!(e, W, base, rho, E, G, sample, signs)
    m = length(rho)
    fill!(rho, 0)
    for i in axes(W, 2), l in axes(W, 1)
        rho[mod1(base[i] + l - 1, m)] += signs[i] * W[l, i] / sample
    end
    field!(E, G, rho)
    fill!(e, 0)
    for i in axes(W, 2), l in axes(W, 1)
        e[i] += signs[i] * W[l, i] * E[mod1(base[i] + l - 1, m)]
    end
end
function force_density!(a, x, spec, degree, W, base, rho, E, G, signs)
    project!(W, base, x, spec, degree)
    electrostatic!(a, W, base, rho, E, G, length(spec.shifts), signs)
end
function physical!(v, u, rel, ::Type{T} = Float64) where {T}
    for i in axes(u, 2)
        gamma = rel ? sqrt(1 + u[1, i]^2 + u[2, i]^2 + u[3, i]^2) : 1.0
        for d = 1:3
            v[d, i] = T(u[d, i] / gamma)
        end
    end
end
# The exact opening force vanishes for these uniform translated lattices.
# Two stored half-kicks between drifts reproduce synchronized Verlet.
function particles(
    D,
    case,
    m,
    shape,
    shifts = CENTER;
    N = 128,
    A = AMP,
    pair = false,
    T = Float64,
    G = gausslaw(D, m),
    charge = -1,
)
    spec = sheet(D, case, m, shifts; A)
    signs = fill(charge, length(spec.q))
    if pair
        signs = vcat(signs, -signs)
        spec = merge(spec, (; q = vcat(spec.q, -spec.q), shifts = (shifts..., shifts...)))
    end
    (; q, U, rel) = spec
    p = findfirst(==(shape), SHAPES)
    u = [U[d] + (d <= D ? q[i] : 0) for d = 1:3, i in eachindex(q)]
    v = similar(u)
    if T === Float32
        physical!(v, u, rel, T)
        for i in axes(v, 2)
            gamma = rel ? 1 / sqrt(1 - v[1, i]^2 - v[2, i]^2 - v[3, i]^2) : 1.0
            for d = 1:3
                u[d, i] = T(v[d, i] * gamma)
            end
        end
    else
        @assert T === Float64
    end
    x = zeros(D, length(q))
    # The reduced precision check samples one representative coordinate
    # per plane. The on-device comparison visits every grid translate.
    y = similar(x)
    x0 = [
        (coord(spec.shifts[cld(i, m)], d) + (d == D ? mod(i - 1, m) : 0)) * SIDE / m for
        d = 1:D, i in eachindex(q)
    ]
    a = zeros(length(q))
    W = zeros(D * p + 1, length(q))
    base = zeros(Int, length(q))
    rho = zeros(m)
    E = similar(rho)
    for step = 1:N
        physical!(v, u, rel, T)
        for i in axes(x, 2), d = 1:D
            x[d, i] += v[d, i] / N
            if T === Float32
                raw = Float64(T(mod(x0[d, i] + x[d, i], SIDE))) - x0[d, i]
                y[d, i] = raw - SIDE * round(raw / SIDE)
            else
                y[d, i] = x[d, i]
            end
        end
        force_density!(a, y, spec, Val(p), W, base, rho, E, G, signs)
        for i in axes(x, 2), d = 1:D
            kick = T(T(a[i]) / (2N))
            u[d, i] = T(u[d, i] + kick)
            step < N && (u[d, i] = T(u[d, i] + kick))
        end
    end
    physical!(v, u, rel, T)
    return (; x = y, u, v, E, rho)
end
function err(approx, ref)
    diff(k) = maximum(abs, getproperty(approx, k) - getproperty(ref, k))
    return (diff(:x), diff(:v), diff(:u)) ./ AMP
end
order(a, b) = log2.(a ./ b)
within(p) = all(1.7 .< p .< 2.2)
