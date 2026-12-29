# Two equal-density moving species with opposite unit charge and unit mass.
# In the complex transverse plane, curl = -k, v cross B0 = -i B0 v.
# Uniform translations on each axial plane leave the density unchanged.
function mode(T, D, shape, sgn; transverse = 3)
    a = D
    b = mod1(a + 1, 3)
    d = mod1(a + 2, 3)
    n = ntuple(j -> j == a ? 5 : transverse, D)
    dx = ntuple(j -> j == a ? 1.0 : 0.5, D)
    L = T.(n .* dx)
    δ = 0.25
    c = 1.5
    B0 = 0.75
    amplitude = 1 / 16
    k = 2pi / L[a]
    function w(r)
        if shape isa CIC
            return max(0.0, 1 - r)
        elseif shape isa TSC
            return r <= 0.5 ? 3 / 4 - r^2 : max(0.0, 1.5 - r)^2 / 2
        end
        return r <= 1 ? (4 - 6r^2 + 3r^3) / 6 : max(0.0, 2 - r)^3 / 6
    end
    G = sum(j -> w(abs(δ - j)) * cis(k * dx[a] * j), -2:2)
    y = (c * k)^2 + B0^2 + abs2(G)
    ω = sqrt((y + sgn * sqrt(y^2 - 4 * (c * k * B0)^2)) / 2)
    λ = ntuple(s -> im * (2s - 3) * G / (ω - (2s - 3) * B0), 2)
    μ = im * k / ω
    χ = sum((2s - 3) * conj(G) * λ[s] / 2 for s = 1:2)
    @assert abs(-im * ω + c^2 * k * μ + χ) < 1e-12
    wave(I, t) = amplitude * cis(k * dx[a] * (I[a] - 1) + pi / 7 - t)
    E = ntuple(j -> zeros(T, n), 3)
    B = ntuple(j -> zeros(T, n), 3)
    for I in CartesianIndices(n)
        e = wave(I, 0.0)
        z = μ * e
        E[b][I], E[d][I] = real(e), imag(e)
        B[b][I], B[d][I] = real(z), imag(z)
        B[a][I] = B0
    end
    return (;
        T,
        D,
        a,
        b,
        d,
        n,
        dx,
        L,
        δ,
        c,
        B0,
        amplitude,
        k,
        G,
        ω,
        λ,
        μ,
        χ,
        wave,
        E,
        B,
        shape,
        volume = prod(dx),
    )
end
function populations(m, ids)
    (; D, T, n, dx, a, b, d, δ, λ, wave, volume) = m
    rows = [ParticleSet{D,T}(length(ids); q = 2s - 3, m = 1) for s = 1:2]
    for (s, ps) in enumerate(rows), (j, id) in enumerate(ids)
        I = CartesianIndices(n)[id]
        v = λ[s] * wave(I, 0.0)
        ps.v[b][j], ps.v[d][j] = real(v), imag(v)
        ps.id[j] = id + (s - 1) * prod(n)
        ps.tag[j] = s
        ps.weight[j] = volume / 2
        for l = 1:D
            ps.x[l][j] = dx[l] * (I[l] - 1 + (l == a ? δ : 0))
        end
    end
    rows
end
function errors(m, E, B, J, R, ρ, rows, θ, θ0)
    (; a, b, d, n, dx, L, δ, λ, μ, χ, B0, wave, ω, volume, c) = m
    errE = errB = errJ = errR = errV = errX = charge = energy = 0.0
    for I in CartesianIndices(E[a])
        e = wave(I, θ)
        j = χ * (e + wave(I, θ0)) / 2
        errE = max(errE, abs(E[a][I]), abs(complex(E[b][I], E[d][I]) - e))
        errB = max(errB, abs(B[a][I] - B0), abs(complex(B[b][I], B[d][I]) - μ * e))
        errJ = max(errJ, abs(J[a][I]), abs(complex(J[b][I], J[d][I]) - j))
        errR = max(errR, abs(R[a][I]), abs(complex(R[b][I], R[d][I]) - j))
        charge = max(charge, abs(ρ[I]))
        energy += volume / 2 * sum(Float64(E[j][I])^2 + c^2 * Float64(B[j][I])^2 for j = 1:3)
    end
    for (s, p) in enumerate(rows), i in eachindex(p.id)
        id = Int(p.id[i]) - (s - 1) * prod(n)
        @assert p.tag[i] == s && p.weight[i] == volume / 2
        I = CartesianIndices(n)[id]
        v = λ[s] * wave(I, θ)
        errV = max(errV, abs(p.v[a][i]), abs(complex(p.v[b][i], p.v[d][i]) - v))
        shift = im * (v - λ[s] * wave(I, 0.0)) / ω
        for l in eachindex(n)
            x = (I[l] - 1) * dx[l] + (l == a ? δ * dx[a] : l == b ? real(shift) : imag(shift))
            errX = max(errX, abs(rem(p.x[l][i] - x, L[l], RoundNearest)))
        end
        energy += volume / 4 * sum(Float64(vl[i])^2 for vl in p.v)
    end
    (; errE, errB, errJ, errR, errV, errX, charge, energy)
end
function energy0(m)
    prod(m.L) / 2 * (m.amplitude^2 * (1 + m.c^2 * abs2(m.μ) + sum(abs2, m.λ) / 2) + m.c^2 * m.B0^2)
end
function phase(m, h, nsub, θ)
    point = 2atan(m.ω * Float64(h) / 2)
    return θ + nsub * point, θ + (nsub - 1) * point
end
