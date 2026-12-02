"""
Frozen, longitudinal positive-phase susceptibility for the P3 end-of-fall observations.
Velocities are in v₀; K = k v₀/ωpe. Positive K Im(z) is growth. This module does
not evolve particles or infer a distribution from a pole, field trace, or growth rate.
"""
module TPSOnset

using LinearAlgebra: SymTridiagonal, eigen, dot

export GaussianMixture,
    FrozenState,
    frozen_state,
    ReflectedBeam,
    beam_marginal,
    beam_support,
    beam_breakpoints,
    prepare_response,
    pole,
    pole_grid

struct GaussianMixture
    centers::Vector{Float64}
    weights::Vector{Float64}
    sigma::Float64
    function GaussianMixture(centers, weights, sigma::Real)
        c, p = collect(Float64, centers), collect(Float64, weights)
        sigma = Float64(sigma)
        isfinite(sigma) && sigma > 0 || throw(ArgumentError("nonpositive or nonfinite width"))
        !isempty(c) && length(c) == length(p) || throw(ArgumentError("mixture shape mismatch"))
        all(isfinite, c) &&
            all(w -> isfinite(w) && w >= 0, p) &&
            isapprox(sum(p), 1; atol = 2e-14, rtol = 0) ||
            throw(ArgumentError("expected finite centers and nonnegative, unit-sum weights"))
        return new(c, p, sigma)
    end
end

function moments(g::GaussianMixture)
    u = dot(g.weights, g.centers)
    return (mean = u, variance = dot(g.weights, (g.centers .- u) .^ 2) + g.sigma^2)
end

struct FrozenState
    t::Float64
    ne::Float64
    ni::Float64
    mass_ratio::Float64  # mi/me; densities are relative to the ambient reference density
    electron::GaussianMixture
    ion::GaussianMixture
    function FrozenState(t, ne, ni, mass_ratio, electron::GaussianMixture, ion::GaussianMixture)
        t, ne, ni, mass_ratio = Float64.((t, ne, ni, mass_ratio))
        isfinite(t) && t >= 0 && all(x -> isfinite(x) && x > 0, (ne, ni, mass_ratio)) ||
            throw(ArgumentError("invalid snapshot time, density, or mass ratio"))
        return new(t, ne, ni, mass_ratio, electron, ion)
    end
end

# The counts and the separately retained parallel moments are different observer
# reductions; replacing the exact variance by its binned estimate changes the pole.
function check_observation(h, density, nref)
    length(h.edges) == length(h.counts) + 1 && !isempty(h.counts) ||
        throw(ArgumentError("histogram shape mismatch"))
    all(isfinite, h.edges) && all(>(0), diff(h.edges)) ||
        throw(ArgumentError("edges must be finite and strictly increasing"))
    eltype(h.counts) <: Integer && all(>=(0), h.counts) ||
        throw(ArgumentError("histogram counts must be nonnegative integers"))
    n = sum(widen, h.counts)
    n > 0 && n == h.count && isapprox(n / nref, density; rtol = 2e-14, atol = 0) ||
        throw(ArgumentError("histogram total, particle count, and density must agree"))
    isfinite(h.mean) && isfinite(h.variance) && h.variance > 0 ||
        throw(ArgumentError("invalid parallel moments"))
    return nothing
end

# The same reconstruction serves both observed species. Keep the laboratory-frame
# measured moments, not the binned centroid and variance, after density smoothing.
function observed_mixture(h, bandwidth)
    isfinite(bandwidth) && bandwidth > 0 && bandwidth^2 < h.variance ||
        throw(ArgumentError("smoothing variance must be positive and below measured variance"))
    occupied = findall(>(0), h.counts)
    p = h.counts[occupied] ./ h.count
    c = [(h.edges[j] + h.edges[j+1]) / 2 for j in occupied]
    offsets = c .- dot(c, p)
    v = dot(p, offsets .^ 2)
    isfinite(v) && v > 0 || throw(ArgumentError("no resolved histogram variance"))
    return GaussianMixture(h.mean .+ sqrt((h.variance - bandwidth^2) / v) .* offsets, p, bandwidth)
end

"""
    frozen_state(t, ne, ni, nref, mass_ratio, e, i; bandwidth=0.35, ion_alpha=nothing)

Build the primary mixture from observer records `(; counts, edges, count, mean,
variance)` (exact parallel mean and variance). Retain every occupied electron bin;
affinely restore its center and variance *after* smoothing. Ions are the measured
single Gaussian by default. For the ion smoothing sensitivity, `ion_alpha` is a
fraction of the *ion* standard deviation, not an electron-scale bandwidth.
"""
function frozen_state(
    t,
    ne,
    ni,
    nref::Integer,
    mass_ratio,
    e,
    i;
    bandwidth = 0.35,
    ion_alpha = nothing,
)
    nref > 0 || throw(ArgumentError("nref must be positive"))
    check_observation(e, ne, nref)
    check_observation(i, ni, nref)
    electron = observed_mixture(e, bandwidth)
    ion = if isnothing(ion_alpha)
        GaussianMixture([i.mean], [1.0], sqrt(i.variance))
    else
        isfinite(ion_alpha) && 0 < ion_alpha < 1 ||
            throw(ArgumentError("ion_alpha must be in (0,1)"))
        observed_mixture(i, ion_alpha * sqrt(i.variance))
    end
    for (g, h) in ((electron, e), (ion, i))
        m = moments(g)
        isapprox(m.mean, h.mean; atol = 2e-13, rtol = 2e-13) &&
            isapprox(m.variance, h.variance; rtol = 2e-13) ||
            error("mixture did not preserve measured moments")
    end
    return FrozenState(t, ne, ni, mass_ratio, electron, ion)
end

# Golub–Welsch Gauss–Legendre rules, shared by the finite smooth panel integrals.
struct LegendreRule
    x::Vector{Float64}
    w::Vector{Float64}
    function LegendreRule(n::Integer)
        4 <= n <= 256 || throw(ArgumentError("quadrature order must be in [4, 256]"))
        j = collect(1.0:(n-1))
        f = eigen(SymTridiagonal(zeros(n), j ./ sqrt.(4 .* j .^ 2 .- 1)))
        return new(f.values, 2 .* f.vectors[1, :] .^ 2)
    end
end

const LIGHT_SPEED = 299792458.0        # m/s
const REST_ENERGY = 510.99895069       # electron, keV (CODATA 2022)

struct ReflectedBeam
    t::Float64
    fall::Float64
    amplitude::Float64
    muc::Float64
    beta0::Float64
    delay_scale::Float64
    emin::Float64
    emax::Float64
    index::Float64
    norm::Float64
    rule::LegendreRule
    @doc """
        ReflectedBeam(; rise, cutoff, fall, amplitude, mirror_ratio, length_m,
            v0_m_s, nu_s_inv, emin_kev, emax_kev, number_flux_index, nenergy=32)

    Isotropic forward injection (number flux ∝ 2μ E^(-index)) and causal elastic
    mirror. Only the end-of-fall slice following a fully populated plateau is
    supported. No incident perturbation remains there; the delay of a reflected
    particle weights it by min(delay/fall, 1), *not* by an instantaneous current.
    """
    function ReflectedBeam(;
        rise,
        cutoff,
        fall,
        amplitude,
        mirror_ratio,
        length_m,
        v0_m_s,
        nu_s_inv,
        emin_kev,
        emax_kev,
        number_flux_index,
        nenergy = 32,
    )
        rise, cutoff, fall = Float64.((rise, cutoff, fall))
        amplitude, mirror_ratio = Float64.((amplitude, mirror_ratio))
        length_m, v0_m_s, nu_s_inv = Float64.((length_m, v0_m_s, nu_s_inv))
        lo, hi, index = Float64.((emin_kev, emax_kev, number_flux_index))
        all(x -> isfinite(x) && x > 0, (rise, cutoff, fall, length_m, v0_m_s, nu_s_inv, lo)) &&
            isfinite(amplitude) &&
            amplitude >= 0 &&
            cutoff >= rise &&
            isfinite(mirror_ratio) &&
            mirror_ratio > 1 &&
            v0_m_s < LIGHT_SPEED &&
            isfinite(hi) &&
            hi > lo &&
            isfinite(index) ||
            throw(ArgumentError("invalid mirror, pulse, energy, or normalization parameters"))
        beta0 = v0_m_s / LIGHT_SPEED
        muc = sqrt(1 - inv(mirror_ratio))
        D = 4 * length_m * nu_s_inv / (v0_m_s * (mirror_ratio - 1))
        # The longest delay is at the slowest energy and the largest reflected pitch.
        qmin = speed_ratio(lo, beta0)
        maxdelay = D * muc / (qmin * (1 - muc^2))
        t = cutoff + fall
        isfinite(t) &&
            t > cutoff &&
            isfinite(speed_ratio(hi, beta0)) &&
            0 < muc < 1 &&
            isfinite(D) &&
            D > 0 &&
            isfinite(maxdelay) &&
            t - maxdelay >= rise ||
            throw(ArgumentError("end of fall samples the turn-on transient: outside frozen slice"))
        s = 1 - index
        norm = iszero(s) ? inv(log(hi / lo)) : s / (lo^s * expm1(s * log(hi / lo)))
        isfinite(norm) && norm > 0 || throw(ArgumentError("unnormalizable flux spectrum"))
        return new(t, fall, amplitude, muc, beta0, D, lo, hi, index, norm, LegendreRule(nenergy))
    end
end

function speed_ratio(energy, beta0)
    u = energy / REST_ENERGY
    return sqrt(u * (u + 2)) / ((1 + u) * beta0)   # q = v(E)/v0
end

"""Closed longitudinal support envelope of the reflected beam, in v₀ units."""
beam_support(b::ReflectedBeam) = (-b.muc * speed_ratio(b.emax, b.beta0), 0.0)

function beam_breakpoints(b::ReflectedBeam)
    w = [0.0]
    for E in (b.emin, b.emax)
        q = speed_ratio(E, b.beta0)
        xmax = q * b.muc
        # Invert D x/(q²-x²) = fall without cancellation.
        xf = 2b.fall * q^2 / (b.delay_scale + hypot(b.delay_scale, 2b.fall * q))
        push!(w, -xmax, -min(xmax, xf))
    end
    return sort!(unique!(w))
end

# E(q), saturated above the highest energy instead of evaluating sqrt(1-β²) there.
function clipped_energy(b, q)
    q >= speed_ratio(b.emax, b.beta0) && return b.emax
    beta2 = (q * b.beta0)^2
    r = sqrt(1 - beta2)
    return max(b.emin, REST_ENERGY * beta2 / (r * (1 + r)))
end

function energy_panel(b, x, lo, hi, ramp, response_weight)
    hi <= lo && return 0.0
    mid = (log(hi) + log(lo)) / 2
    half = log(hi / lo) / 2
    area = 0.0
    for j in eachindex(b.rule.x)
        E = exp(mid + half * b.rule.x[j])
        q = speed_ratio(E, b.beta0)
        arrival = ramp ? (b.delay_scale / b.fall) * x / (q^2 - x^2) : 1.0
        A = response_weight ? (1 - (b.beta0 * x)^2) / (1 + E / REST_ENERGY) : 1.0
        # The 1/q² converts the injected number-flux pitch law to density per dw.
        area += b.rule.w[j] * E^(1 - b.index) * A * arrival / q^2
    end
    return 2 * b.amplitude * b.norm * half * area
end

"""
    beam_marginal(beam, w; response_weight=true)

Continuous energy-integrated H_b(w), or number marginal F_b(w) if
`response_weight=false`. H carries the longitudinal relativistic inertia
(1-v∥²/c²)/γ. The loss cone and retarded flux ramp are split in energy *at
this velocity*: quadrature nodes are not discrete beam populations.
"""
function beam_marginal(b::ReflectedBeam, w::Real; response_weight::Bool = true)
    isfinite(w) || throw(ArgumentError("beam velocity must be finite"))
    lower, upper = beam_support(b)
    (w <= lower || w >= upper) && return 0.0
    x = -w
    lo = clipped_energy(b, x / b.muc)
    # At low energy the reflected delay exceeds fall; the high energies are on the ramp.
    split = max(lo, clipped_energy(b, sqrt(x^2 + b.delay_scale * x / b.fall)))
    return energy_panel(b, x, lo, split, false, response_weight) +
           energy_panel(b, x, split, b.emax, true, response_weight)
end

# Scope of the tracked positive ion-acoustic branch, not a search of all complex roots.
const MIN_PHASE = 0.025
const MAX_PHASE = 0.06
const MAX_IMAG = 0.005
on_branch(z) = MIN_PHASE <= real(z) <= MAX_PHASE && abs(imag(z)) <= MAX_IMAG

struct GaussianTransform
    s::Vector{Float64}
    coefficient::Vector{ComplexF64}
end

# Causal susceptibility: I_g(z) = -∫₀∞ s exp(izs) Fhat(s) ds. A Gaussian's
# Fourier transform makes this entire: damping needs no sign switch, principal
# value prescription or unstated contour choice. Precompute the actual mixture,
# not the pole. Integrate in u=σs; partition by the worst phase on the search box.
function gaussian_transform(g::GaussianMixture, rule::LegendreRule)
    eta = MAX_IMAG / g.sigma
    stop = eta + hypot(eta, 12.0)   # exp(-u²/2 + ηu) ≤ exp(-72) at the tail
    stop * eta < 600 || throw(ArgumentError("Gaussian too narrow for the phase domain"))
    frequency = (maximum(abs, g.centers) + MAX_PHASE) / g.sigma
    span = min(2.0, 8 / frequency)
    npanels = ceil(Int, stop / span)
    s = Float64[]
    c = ComplexF64[]
    half = stop / (2npanels)
    for panel = 1:npanels, j in eachindex(rule.x)
        u = half * (2panel - 1 + rule.x[j])
        sj = u / g.sigma
        fhat = sum(g.weights[i] * cis(-g.centers[i] * sj) for i in eachindex(g.weights))
        push!(s, sj)
        push!(c, -half * rule.w[j] * u * exp(-u^2 / 2) * fhat / g.sigma^2)
    end
    return GaussianTransform(s, c)
end

function value_derivative(g::GaussianTransform, z)
    val = deriv = 0.0 + 0.0im
    for j in eachindex(g.s)
        f = g.coefficient[j] * exp(im * z * g.s[j])
        val += f
        deriv += (im * g.s[j]) * f
    end
    return val, deriv
end

struct BeamTransform
    w::Vector{Float64}
    weight::Vector{Float64}
end

function beam_transform(b::ReflectedBeam, rule::LegendreRule)
    edges = beam_breakpoints(b)
    # |w-z| can be much smaller than the support width at its right edge. Resolve
    # the Cauchy kernel with geometric panels on that scale, not a uniform pitch grid.
    x = MIN_PHASE
    while x < -beam_support(b)[1]
        push!(edges, -x)
        x *= 2
    end
    sort!(unique!(edges))
    w, p = Float64[], Float64[]
    for (lo, hi) in zip(edges, @view edges[2:end]), j in eachindex(rule.x)
        half = (hi - lo) / 2
        v = (hi + lo) / 2 + half * rule.x[j]
        push!(w, v)
        push!(p, half * rule.w[j] * beam_marginal(b, v))
    end
    return BeamTransform(w, p)
end

function value_derivative(b::BeamTransform, z)
    val = deriv = 0.0 + 0.0im
    for j in eachindex(b.w)
        r = inv(b.w[j] - z)
        f = b.weight[j] * r^2
        val += f
        deriv += 2 * r * f
    end
    return val, deriv
end

struct FrozenResponse
    state::FrozenState
    electron::GaussianTransform
    ion::GaussianTransform
    beam::BeamTransform
end

"""Cache causal Gaussian quadratures and the continuous, post-fall beam transform."""
function prepare_response(state::FrozenState, beam::ReflectedBeam; ngauss = 16, nvelocity = 16)
    state.t == beam.t || throw(ArgumentError("snapshot not at supported end-of-fall time"))
    rule = LegendreRule(ngauss)
    return FrozenResponse(
        state,
        gaussian_transform(state.electron, rule),
        gaussian_transform(state.ion, rule),
        beam_transform(beam, LegendreRule(nvelocity)),
    )
end

function response(model::FrozenResponse, z, perturbed_beam::Bool)
    on_branch(z) || throw(ArgumentError("phase outside positive-phase continuation domain"))
    s = model.state
    e, de = value_derivative(model.electron, z)
    i, di = value_derivative(model.ion, z)
    b, db = perturbed_beam ? value_derivative(model.beam, z) : (0im, 0im)
    return s.ne * e + (s.ni / s.mass_ratio) * i + b, s.ne * de + (s.ni / s.mass_ratio) * di + db
end

function acoustic_start(s)
    i, e = moments(s.ion), moments(s.electron)
    # Warm-ion, quasineutral sound-speed estimate. Neither a saved pole nor an IV fit.
    return complex(i.mean + sqrt((s.ni / s.ne) * e.variance / s.mass_ratio + 3 * i.variance))
end

"""
    pole(model, K; perturbed_beam=true, start=...)

Solve K² = ne Ie(z) + (ni me/mi) Ii(z) + Ib(z) by safeguarded complex Newton.
Disabling `perturbed_beam` removes **only Ib**, preserving the observed densities,
ambient return current and ion mass. Throw on nonconvergence or leaving the branch.
"""
function pole(
    model::FrozenResponse,
    K::Real;
    perturbed_beam::Bool = true,
    start = acoustic_start(model.state),
)
    K = Float64(K)
    k2 = K^2
    K > 0 && isfinite(k2) && k2 > 0 || throw(ArgumentError("K and K² must be finite and positive"))
    z = ComplexF64(start)
    on_branch(z) || throw(ArgumentError("starting phase outside positive-phase domain"))
    for iter = 1:30
        val, deriv = response(model, z, perturbed_beam)
        f = val - k2
        residual = abs(f)
        if residual <= min(5e-13, 1e-9 * k2)
            return (;
                K,
                phase = z,
                omega_real = K * real(z),
                growth = K * imag(z),
                residual,
                dielectric_residual = residual / k2,
                iterations = iter,
            )
        end
        isfinite(f) && isfinite(deriv) && !iszero(deriv) ||
            error("invalid dielectric/Newton derivative at $z")
        step = f / deriv
        accepted = false
        for halves = 0:18
            trial = z - step * 0.5^halves
            if on_branch(trial) &&
               abs(first(response(model, trial, perturbed_beam)) - k2) < residual
                z = trial
                accepted = true
                break
            end
        end
        accepted || error("no decreasing step on positive branch (K=$K, phase=$z)")
    end
    error("positive-phase Newton solve did not converge at K=$K")
end

"""Track in both directions from the physical sound-speed solve at the grid anchor."""
function pole_grid(model::FrozenResponse, ks; perturbed_beam::Bool = true, anchor = 0.14)
    grid = collect(Float64, ks)
    !isempty(grid) && all(k -> isfinite(k) && k > 0, grid) && all(>(0), diff(grid)) ||
        throw(ArgumentError("K grid must be nonempty, finite, positive, strictly increasing"))
    mid = findfirst(==(anchor), grid)
    isnothing(mid) && throw(ArgumentError("K grid is missing anchor $anchor"))
    center = pole(model, grid[mid]; perturbed_beam)
    rows = Vector{typeof(center)}(undef, length(grid))
    rows[mid] = center
    for indices in ((mid+1):lastindex(grid), (mid-1):-1:firstindex(grid))
        previous = center
        for j in indices
            next = pole(model, grid[j]; perturbed_beam, start = previous.phase)
            abs(next.phase - previous.phase) < 0.01 ||
                error("lost branch continuity at K=$(grid[j])")
            rows[j] = previous = next
        end
    end
    return rows
end

end # module TPSOnset
