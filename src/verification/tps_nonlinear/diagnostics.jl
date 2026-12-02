# Realizability of the truncated Fourier polynomial on every velocity node,
# without clipping. Only sample the phases if the cheap triangle bound fails;
# the interpolation gap is bounded by max |f″| Δφ² / 8.
function positivity(f, g; tolerance = 2e-12)
    n, H = size(g)
    length(f) == n && H >= 1 && n > 0 && isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("invalid positivity test"))
    worst = Inf
    for i = 1:n
        u = f[i]
        B = 0.0
        @inbounds for j = 1:H
            mod = 2abs(g[i, j])
            u -= mod
            B += j^2 * mod
        end
        if u < -tolerance
            phases = max(64, 8H)
            while phases <= 1024
                sampled = Inf
                for k = 0:phases-1
                    z = cispi(2k / phases)
                    y = z
                    val = f[i]
                    for j = 1:H
                        val += 2real(g[i, j] * y)
                        y *= z
                    end
                    sampled = min(sampled, val)
                end
                u = sampled - (2pi / phases)^2 / 8 * B
                (sampled < -tolerance || u >= -tolerance) && break
                phases *= 2
            end
        end
        worst = min(worst, u)
    end
    return worst
end

function finish!(m, w, fact, E0, Eref, Jref, addition, bder, iterations, err)
    h = fact.h
    J = zeros(2)
    beam = zeros(2)
    bforce = zeros(2)
    modes = zeros(length(m.ss))
    collision = source = loss = 0.0
    for j in eachindex(m.E)
        E1 = w.fields[j, 1]
        E2 = w.fields[j, 2]
        z = h * λ * (τ * E1 + υ * E2)
        v = h * conj(λ) * (conj(τ) * E1 + conj(υ) * E2)
        b1 = b2 = r1 = r2 = 0.0im
        @inbounds @simd for i in eachindex(m.vb)
            p = w.bp[i, j, 1] + fact.beam[i, j, 1] * bder[i] * z
            q = w.bp[i, j, 2] + fact.beam[i, j, 2] * bder[i] * v
            a = p + q
            b = η * p + conj(η) * q
            m.gb[i, j] = b
            b1 -= m.vb[i] * a
            b2 -= m.vb[i] * b
            r1 -= a
            r2 -= b
        end
        # Lab-frame work, not work on the peculiar current used for Ampère.
        beam[1] += 2real(conj(E1) * b1)
        beam[2] += 2real(conj(E2) * b2)
        bforce[1] += 2real(conj(E1) * r1)
        bforce[2] += 2real(conj(E2) * r2)
        # h(k1-k2)= (6Y1-2Y2-4y0) for A⁻¹=[[1.5,.5],[-4.5,2.5]].
        loss += abs2(6 * E1 - 2 * E2 - 4m.E[j]) / 16
        m.E[j] = E2
    end
    refend = 0.0
    for (i, (s, sw)) in enumerate(zip(m.ss, w.ss))
        for a = 1:2
            wt = a == 1 ? 3h / 4 : h / 4
            J[a] += current(s, @view(sw.f[:, a]))
            modes[i] += wt * current(s, @view(sw.corr[:, a]))
            @views @. sw.tmpf = sw.f[:, a] - sw.ref[:, a]
            lap!(@view(sw.rhs[:, a]), sw.tmpf, s.dv)
            collision += wt * s.D * kinetic(s, @view(sw.rhs[:, a]))
        end
        s.g .= view(sw.g, :, :, 2)
        s.ref .= view(sw.ref, :, 2)
        s.f .= view(sw.f, :, 2)
        refend += current(s, s.ref)
        if i == 1
            s.f .+= addition
            s.ref .+= addition
            source = 2kinetic(s, addition)
        end
    end
    work = h * (3 * E0[1] * J[1] + E0[2] * J[2]) / 4
    refwork = h * Eref * (Jref + refend) / 2
    extra = h * (3(E0[1] - Eref) * J[1] + (E0[2] - Eref) * J[2]) / 4
    return (;
        field = (3 * E0[1] + E0[2]) / 4,
        reference_field = Eref,
        work,
        refwork,
        extra,
        beam_work = h * (3beam[1] + beam[2]) / 4,
        beam_impulse = h * (3bforce[1] + bforce[2]) / 4,
        mode_work = modes,
        loss,
        collision,
        source,
        iterations,
        err,
    )
end

function species_diagnostics(s)
    n = s.dv * sum(s.f)
    nr = s.dv * sum(s.ref)
    u = s.dv * dot(s.v, s.f) / n
    ur = s.dv * dot(s.v, s.ref) / nr
    dn = vec(s.dv .* sum(s.g, dims = 1))
    du = s.dv .* (transpose(s.v) * s.g)
    H = length(dn)
    Np = max(64, 8H)
    flow = 0.0
    for k = 0:Np-1
        d = n
        p = n * u
        z = cispi(2k / Np)
        y = z
        for j in eachindex(dn)
            d += 2real(y * dn[j])
            p += 2real(y * du[j])
            y *= z
        end
        d > 0 || error("nonpositive resolved density")
        flow += p^2 / d
    end
    gain = kinetic(s, s.f .- s.ref)
    flow = s.mass / 2 * (flow / Np - nr * ur^2)
    return (; gain, flow, internal = gain - flow, drift = u - ur)
end
