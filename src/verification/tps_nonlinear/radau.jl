# Two-stage, stiffly accurate, L-stable Radau IIA. Eliminate streaming and
# diffusion exactly in stage-eigen coordinates. A *transpose* resolvent applied
# to the moving-current quadrature gives the 2x2 field Schur complement without
# solving two extra velocity systems per harmonic and Picard iterate.
const λ = 1 / 3 + im * sqrt(2) / 6
const η = 1 - 2sqrt(2) * im
const τ = 0.5 - im / (4sqrt(2))
const υ = im / (4sqrt(2))

struct Population
    v::Vector{Float64}
    dv::Float64
    q::Float64
    mass::Float64
    D::Float64
    f::Vector{Float64}        # density-weighted mean
    ref::Vector{Float64}      # simultaneous wave-free continuation
    g::Matrix{ComplexF64}     # velocity × positive harmonic
    function Population(v, q, mass, D, f, g)
        n = length(v)
        n >= 3 && length(f) == n && size(g, 1) == n && size(g, 2) >= 1 ||
            throw(ArgumentError("invalid population shape"))
        dv = (last(v) - first(v)) / (n - 1)
        isfinite(dv) &&
            dv > 0 &&
            maximum(abs.(diff(v) .- dv)) <= 64eps(maximum(abs, v)) &&
            all(isfinite, g) &&
            all(x -> isfinite(x) && x >= 0, f) &&
            sum(f) > 0 &&
            all(isfinite, (q, mass, D)) &&
            mass > 0 &&
            D >= 0 || throw(ArgumentError("invalid species/grid"))
        return new(copy(v), dv, q, mass, D, copy(f), copy(f), copy(g))
    end
end
struct WaveState
    ss::Vector{Population}
    k0::Float64
    frame::Float64
    E::Vector{ComplexF64}
    vb::Vector{Float64}
    gb::Matrix{ComplexF64}    # weighted beam modes; no extra velocity spacing
    function WaveState(populations::AbstractVector{Population}, k0, frame, E, vb, gb)
        ss = if populations isa Vector{Population}
            populations
        else
            indices = axes(populations, 1)
            selected = Vector{Population}(undef, Int(length(indices)))
            for (j, i) in enumerate(indices)
                selected[j] = populations[i]
            end
            selected
        end
        harmonics = Int(length(E))
        for s in ss
            size(s.g, 2) == harmonics || throw(ArgumentError("inconsistent population harmonics"))
        end
        !isempty(ss) &&
            !isempty(E) &&
            size(gb) == (length(vb), harmonics) &&
            isfinite(k0) &&
            k0 > 0 &&
            isfinite(frame) &&
            all(isfinite, E) &&
            all(isfinite, vb) &&
            all(isfinite, gb) || throw(ArgumentError("invalid modes/beam"))
        return new(ss::Vector{Population}, k0, frame, copy(E), copy(vb), copy(gb))
    end
end

current(s::Population, f = s.f) = s.q * s.dv * dot(s.v, f)
response(s::Population, f = s.f) = s.q^2 / s.mass * s.dv * sum(f)
kinetic(s::Population, f = s.f) = s.mass / 2 * s.dv * sum(i -> s.v[i]^2 * f[i], eachindex(f))
energy(m) = sum(kinetic, m.ss) + sum(abs2, m.E)
function gauss(m)
    charge = -vec(sum(m.gb, dims = 1))
    for s in m.ss
        charge .+= s.q * s.dv .* vec(sum(s.g, dims = 1))
    end
    return charge .- im * m.k0 .* eachindex(m.E) .* m.E
end

# Zero exterior ghosts; the first/last *nodes* remain degrees of freedom.
function derivative!(out, f, dv)
    z = inv(2dv)
    @inbounds begin
        out[1] = z * f[2]
        @simd for i = 2:length(f)-1
            out[i] = z * (f[i+1] - f[i-1])
        end
        out[end] = -z * f[end-1]
    end
    return out
end
function lap!(out, f, dv)
    z = inv(dv^2)
    @inbounds begin
        out[1] = z * (f[2] - 2f[1])
        @simd for i = 2:length(f)-1
            out[i] = z * ((f[i+1] - f[i]) + (f[i-1] - f[i]))
        end
        out[end] = z * (f[end-1] - 2f[end])
    end
    return out
end

# Symmetric complex tridiagonal: positive real shift of -D Δ + ik(v-wf)
# after scaling by 1/(h λ), so elimination has nonzero pivots.
struct Resolvent
    pivot::Vector{ComplexF64}
    upper::Vector{ComplexF64} # upper = off * inverse pivot
    moment::Vector{ComplexF64}
end
function backsolve!(x, r::Resolvent)
    @inbounds begin
        for i = 2:length(x)
            x[i] -= r.upper[i-1] * x[i-1]
        end
        x[end] *= r.pivot[end]
        for i = length(x)-1:-1:1
            x[i] = r.pivot[i] * x[i] - r.upper[i] * x[i+1]
        end
    end
    return x
end
function resolvent(s, k, wf, z)
    p = Vector{ComplexF64}(undef, length(s.v))
    u = similar(p)
    off = -z * s.D / s.dv^2
    lastu = zero(off)
    for i in eachindex(p)
        p[i] = inv(1 - 2off + im * z * k * (s.v[i] - wf) - off * lastu)
        lastu = u[i] = off * p[i]
    end
    r = Resolvent(p, u, ComplexF64.(s.q * s.dv .* (s.v .- wf)))
    backsolve!(r.moment, r)  # no conjugation: symmetric, not Hermitian
    return r
end

# Workspace per population. Stage means and wave-free comparison are real;
# complex temporaries for the first mean eigenstage suffice by conjugacy.
function species_work(s, H)
    n = length(s.v)
    cols() = zeros(n, 2)
    modes() = zeros(ComplexF64, n, H, 2)
    return (;
        f = cols(),
        g = modes(),
        base = modes(),
        flux = modes(),
        corr = cols(),
        df = cols(),
        ref = cols(),
        dref = cols(),
        rhs = cols(),
        tmp = zeros(ComplexF64, n),
        tmpf = zeros(n),
        half = zeros(n),
    )
end
function workspace(m)
    H = length(m.E)
    return (;
        owner = m,
        ss = [species_work(s, H) for s in m.ss],
        fields = zeros(ComplexF64, H, 2),
        basej = zeros(ComplexF64, H, 2),
        qj = zeros(ComplexF64, H, 2, 2),
        beamj = zeros(ComplexF64, H, 2),
        beamq = zeros(ComplexF64, H, 2),
        bp = zeros(ComplexF64, length(m.vb), H, 2),
    )
end
function factors(m, h)
    h > 0 && isfinite(h) || throw(ArgumentError("step must be finite and positive"))
    H = length(m.E)
    return (;
        owner = m,
        h,
        ambient = [
            [resolvent(s, j * m.k0, m.frame, h * l) for j = 0:H, l in (λ, conj(λ))] for s in m.ss
        ],
        beam = [
            inv(1 + im * h * l * j * m.k0 * (v - m.frame)) for v in m.vb, j = 1:H, l in (λ, conj(λ))
        ],
    )
end

# Crank–Nicolson wave-free reference at each Radau node, starting from the
# same half-injected f. This is advection at constant Eref, not a fitted mean.
function reference!(out, f, dv, shift, tmp)
    c = shift / (4dv)
    derivative!(out, f, dv)
    @. out = f - shift / 2 * out
    tmp[1] = c
    @inbounds for i = 2:length(f)
        p = inv(1 + c * tmp[i-1])
        tmp[i] = c * p
        out[i] = p * (out[i] + c * out[i-1])
    end
    @inbounds for i = length(f)-1:-1:1
        out[i] -= tmp[i] * out[i+1]
    end
    return out
end

# Sum_{p != 0, m-p != 0} E_p g_{m-p}; add the mean-field advection
# but NOT E_m*f (it appears linearly in the field Schur solve). Form a
# product before differentiating: E is independent of velocity. No aliasing.
function fluxes!(flux, g, E, E0)
    n, H = size(g)
    @inbounds for j = 1:H
        @simd for i = 1:n
            flux[i, j] = E0 * g[i, j]
        end
        for p = 1:H
            l = j - p
            ep = E[p]
            if l > 0
                @simd for i = 1:n
                    flux[i, j] += ep * g[i, l]
                end
            elseif l < 0
                @simd for i = 1:n
                    flux[i, j] += ep * conj(g[i, -l])
                end
            end
            if j + p <= H
                @simd for i = 1:n
                    flux[i, j] += conj(ep) * g[i, j+p]
                end
            end
        end
    end
end

function prepare_beam!(m, w, fact, bder)
    # Passive beam is driven only by E. Compute its known and response currents
    # once per step. gb is quadrature weighted, with electron charge -1.
    for a = 1:2, j in eachindex(m.E)
        jp = jq = 0.0im
        @inbounds @simd for i in eachindex(m.vb)
            r = fact.beam[i, j, a]
            p = r * m.gb[i, j] / 2
            w.bp[i, j, a] = p
            weight = m.frame - m.vb[i]
            jp += p * weight
            jq += r * bder[i] * weight
        end
        w.beamj[j, a] = jp
        w.beamq[j, a] = jq
    end
end

function ambient_rhs!(s, w, r, E, E0, h, jp, jq)
    α = s.q / s.mass
    for a = 1:2
        fluxes!(@view(w.flux[:, :, a]), @view(w.g[:, :, a]), @view(E[:, a]), E0[a])
        derivative!(@view(w.df[:, a]), @view(w.f[:, a]), s.dv)
    end
    for j in axes(s.g, 2)
        for a = 1:2
            derivative!(@view(w.base[:, j, a]), @view(w.flux[:, j, a]), s.dv)
        end
        bp1 = bp2 = b11 = b12 = b21 = b22 = 0.0im
        p1 = r[j+1, 1].moment
        p2 = r[j+1, 2].moment
        @inbounds @simd for i in eachindex(s.v)
            l = w.base[i, j, 1]
            v = w.base[i, j, 2]
            z1 = w.base[i, j, 1] = s.g[i, j] / 2 - h * λ * α * (τ * l + υ * v)
            z2 = w.base[i, j, 2] = s.g[i, j] / 2 - h * conj(λ) * α * (conj(τ) * l + conj(υ) * v)
            bp1 += p1[i] * z1
            bp2 += p2[i] * z2
            b11 += p1[i] * w.df[i, 1]
            b12 += p1[i] * w.df[i, 2]
            b21 += p2[i] * w.df[i, 1]
            b22 += p2[i] * w.df[i, 2]
        end
        jp[j, 1] += bp1
        jp[j, 2] += bp2
        jq[j, 1, 1] -= α * b11
        jq[j, 1, 2] -= α * b12
        jq[j, 2, 1] -= α * b21
        jq[j, 2, 2] -= α * b22
    end
end

function field_solve!(E, Eold, h, jp, jq)
    change = 0.0
    for j in eachindex(Eold)
        z = h * λ
        v = conj(z)
        a = τ * (1 + z^2 * jq[j, 1, 1])
        b = υ * (1 + z^2 * jq[j, 1, 2])
        c = conj(τ) * (1 + v^2 * jq[j, 2, 1])
        d = conj(υ) * (1 + v^2 * jq[j, 2, 2])
        x = Eold[j] / 2 - z * jp[j, 1]
        y = Eold[j] / 2 - v * jp[j, 2]
        det = a * d - b * c
        u = (d * x - b * y) / det
        t = (a * y - c * x) / det
        change = max(change, abs2(u - E[j, 1]), abs2(t - E[j, 2]))
        E[j, 1] = u
        E[j, 2] = t
    end
    return change
end

function recover_modes!(s, w, r, E, h)
    α = s.q / s.mass
    change = 0.0
    fill!(w.corr, 0.0)
    for j in axes(s.g, 2)
        e1 = E[j, 1]
        e2 = E[j, 2]
        a = -h * α * λ * τ * e1
        b = -h * α * λ * υ * e2
        c = -h * α * conj(λ * τ) * e1
        d = -h * α * conj(λ * υ) * e2
        @inbounds @simd for i in eachindex(s.v)
            w.base[i, j, 1] += a * w.df[i, 1] + b * w.df[i, 2]
            w.base[i, j, 2] += c * w.df[i, 1] + d * w.df[i, 2]
        end
        for l = 1:2
            backsolve!(@view(w.base[:, j, l]), r[j+1, l])
        end
        @inbounds @simd for i in eachindex(s.v)
            p = w.base[i, j, 1]
            q = w.base[i, j, 2]
            u = p + q
            v = η * p + conj(η) * q
            change = max(change, abs2(w.g[i, j, 1] - u), abs2(w.g[i, j, 2] - v))
            w.g[i, j, 1] = u
            w.g[i, j, 2] = v
            w.corr[i, 1] += 2real(conj(e1) * u)
            w.corr[i, 2] += 2real(conj(e2) * v)
        end
    end
    return change
end

function recover_mean!(s, w, r, E0, h)
    α = s.q / s.mass
    for a = 1:2
        derivative!(@view(w.rhs[:, a]), @view(w.corr[:, a]), s.dv)
        @inbounds @simd for i in eachindex(s.v)
            w.rhs[i, a] = -α * (w.rhs[i, a] + E0[a] * w.df[i, a]) - s.D * w.dref[i, a]
        end
    end
    @inbounds @simd for i in eachindex(s.v)
        w.tmp[i] = w.half[i] / 2 + h * λ * (τ * w.rhs[i, 1] + υ * w.rhs[i, 2])
    end
    backsolve!(w.tmp, r[1, 1])
    change = 0.0
    @inbounds @simd for i in eachindex(s.v)
        u = 2real(w.tmp[i])
        v = 2real(η * w.tmp[i])
        change = max(change, (u - w.f[i, 1])^2, (v - w.f[i, 2])^2)
        w.f[i, 1] = u
        w.f[i, 2] = v
    end
    return change
end

struct StepRejected <: Exception
    message::String
end
Base.showerror(io::IO, e::StepRejected) = print(io, e.message)

"""Advance the constrained ambient/beam system by one step with a symmetric
zero-momentum density source in species 1. `bder` is H′ times beam quadrature
weights at the midpoint. On Picard/mean-positivity failure, no state is committed."""
function step!(m, w, fact, target, addition, bder; tol = 2e-12, maxiter = 20)
    m === fact.owner === w.owner || throw(ArgumentError("workspace/factor owner mismatch"))
    h = fact.h
    length(addition) == length(m.ss[1].v) &&
        length(bder) == length(m.vb) &&
        isfinite(target) &&
        all(isfinite, bder) &&
        all(x -> isfinite(x) && x >= 0, addition) &&
        isfinite(tol) &&
        tol > 0 &&
        maxiter >= 1 || throw(ArgumentError("invalid step source/tolerance"))
    # The constrained-current identity assumes *zero lab momentum* inflow.
    # Do not accept an asymmetric source and then silently force its current.
    inflow = m.ss[1]
    abs(dot(inflow.v, addition)) <=
    128eps(Float64) * sum(i -> abs(inflow.v[i]) * addition[i], eachindex(addition)) ||
        throw(ArgumentError("inflow must have zero laboratory momentum"))
    # Both the old mean and reference stages carry the first density half-step.
    Jold = Jref = R = Rref = 0.0
    for (j, (s, sw)) in enumerate(zip(m.ss, w.ss))
        sw.half .= s.f
        sw.tmpf .= s.ref
        if j == 1
            sw.half .+= addition
            sw.tmpf .+= addition
        end
        Jold += current(s, sw.half)
        Jref += current(s, sw.tmpf)
        R += response(s, sw.half)
        Rref += response(s, sw.tmpf)
    end
    R > 0 && Rref > 0 || throw(ArgumentError("current response must be positive"))
    rate = (target - Jold) / h
    Eref = (target - Jref) / (h * Rref)
    E0 = (rate / R, rate / R)
    for (s, sw) in zip(m.ss, w.ss), a = 1:2
        # `tmpf` is the half-injected reference until both node solves finish.
        reference!(
            @view(sw.ref[:, a]),
            sw.tmpf,
            s.dv,
            (a == 1 ? h / 3 : h) * s.q / s.mass * Eref,
            @view(sw.df[:, a])
        )
        lap!(@view(sw.dref[:, a]), @view(sw.ref[:, a]), s.dv)
        sw.g[:, :, a] .= s.g
        sw.f[:, a] .= sw.half
    end
    w.fields[:, 1] .= m.E
    w.fields[:, 2] .= m.E
    prepare_beam!(m, w, fact, bder)
    iterations = 0
    err = Inf
    while iterations < maxiter
        iterations += 1
        w.basej .= w.beamj
        for a = 1:2
            w.qj[:, :, a] .= w.beamq
        end
        for (s, sw, r) in zip(m.ss, w.ss, fact.ambient)
            ambient_rhs!(s, sw, r, w.fields, E0, h, w.basej, w.qj)
        end
        err = field_solve!(w.fields, m.E, h, w.basej, w.qj)
        w1 = w2 = 0.0
        for (s, sw, r) in zip(m.ss, w.ss, fact.ambient)
            err = max(err, recover_modes!(s, sw, r, w.fields, h))
            w1 += s.q^2 / s.mass * s.dv * sum(@view sw.corr[:, 1])
            w2 += s.q^2 / s.mass * s.dv * sum(@view sw.corr[:, 2])
        end
        new0 = ((rate - w1) / R, (rate - w2) / R)
        err = max(err, (new0[1] - E0[1])^2, (new0[2] - E0[2])^2)
        E0 = new0
        for (s, sw, r) in zip(m.ss, w.ss, fact.ambient)
            err = max(err, recover_mean!(s, sw, r, E0, h))
        end
        err < tol^2 && break
    end
    err < tol^2 || throw(StepRejected("Radau stages did not converge: $(sqrt(err))"))
    minimum(minimum(@view sw.f[:, 2]) for sw in w.ss) >= -2e-12 ||
        throw(StepRejected("negative Radau mean"))
    return finish!(m, w, fact, E0, Eref, Jref, addition, bder, iterations, sqrt(err))
end
