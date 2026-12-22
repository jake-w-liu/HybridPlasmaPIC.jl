# Loading.jl — particle loaders (from particles.jl)

function _validated_open_interval(
    lo::NTuple{D},
    hi::NTuple{D},
    ::Type{T},
) where {D,T<:AbstractFloat}
    loT = ntuple(d -> _require_finite_real("lo", lo[d], T, d), D)
    hiT = ntuple(d -> _require_finite_real("hi", hi[d], T, d), D)
    @inbounds for d = 1:D
        hiT[d] > loT[d] || throw(ArgumentError("hi[$d] must be greater than lo[$d]"))
    end
    return loT, hiT
end

function _validated_velocity_moments(
    u0::NTuple{3},
    vth::NTuple{3},
    ::Type{T},
) where {T<:AbstractFloat}
    u = ntuple(c -> _require_finite_real("u0[$c]", u0[c], T), 3)
    s = ntuple(c -> _require_finite_nonnegative_real("vth[$c]", vth[c], T), 3)
    return u, s
end

"""
    load_uniform!(ps, rng, lo::NTuple{D}, hi::NTuple{D})

Random uniform particle positions in the box `[lo, hi)`.
"""
function load_uniform!(ps::ParticleSet{D,T}, rng, lo::NTuple{D}, hi::NTuple{D}) where {D,T}
    loT, hiT = _validated_open_interval(lo, hi, T)
    @inbounds for d = 1:D
        L = hiT[d] - loT[d]
        l = loT[d]
        top = prevfloat(hiT[d]) # The sum can round up to the excluded upper bound.
        xd = ps.x[d]
        for p in eachindex(xd)
            xd[p] = min(l + L * rand(rng, T), top)
        end
    end
    return ps
end

"""
    load_lattice!(ps, lo::NTuple{D}, hi::NTuple{D}, counts::NTuple{D,Int})

Place `prod(counts)` particles on a regular cell-centered D-dimensional lattice
filling `[lo, hi)` — the quiet/low-noise spatial load. Requires
`prod(counts) == N`.
"""
function load_lattice!(
    ps::ParticleSet{D,T},
    lo::NTuple{D},
    hi::NTuple{D},
    counts::NTuple{D,Int},
) where {D,T}
    total = 1
    @inbounds for d = 1:D
        counts[d] > 0 || throw(ArgumentError("counts[$d] must be positive"))
        total <= div(typemax(Int), counts[d]) ||
            throw(ArgumentError("prod(counts) must fit in Int"))
        total *= counts[d]
    end
    total == nparticles(ps) || throw(ArgumentError("N must equal prod(counts)"))
    loT, hiT = _validated_open_interval(lo, hi, T)
    @inbounds for (p, I) in enumerate(CartesianIndices(counts))
        t = Tuple(I)
        for d = 1:D
            ps.x[d][p] = loT[d] + (hiT[d] - loT[d]) * (t[d] - T(0.5)) / counts[d]
        end
    end
    return ps
end

"""
    load_lattice_1d!(ps, lo, hi)

Evenly spaced 1-D positions (cell-centered) — the quiet/low-noise spatial load.
"""
load_lattice_1d!(ps::ParticleSet{1,T}, lo, hi) where {T} =
    load_lattice!(ps, (T(lo),), (T(hi),), (nparticles(ps),))

"""
    set_density_weight!(ps, n0, g)

Set every particle weight so a uniform load deposits number density `n0`
(w = n0·∏L / N). Without this the deposited density is `nppc/ΔV`, which silently
rescales every 1/n term in Ohm's law.
"""
function set_density_weight!(ps::ParticleSet{D,T}, n0, g::FourierGrid{D,T}) where {D,T}
    N = nparticles(ps)
    N > 0 || throw(ArgumentError("no particles"))
    n0T = _require_finite_nonnegative_real("n0", n0, T)
    fill!(ps.weight, n0T * prod(g.L) / N)
    return ps
end

"""
    load_maxwellian!(ps, rng, u0::NTuple{3}, vth::NTuple{3})

Drifting (bi-)Maxwellian velocities: vᶜ = u0ᶜ + vthᶜ·𝒩(0,1). Anisotropic `vth`
gives a bi-Maxwellian; equal `vth` an isotropic Maxwellian; `vth=0` a cold beam.
`vthᶜ = √(k_B Tᶜ/m)`.
"""
function load_maxwellian!(ps::ParticleSet{D,T}, rng, u0::NTuple{3}, vth::NTuple{3}) where {D,T}
    u, s = _validated_velocity_moments(u0, vth, T)
    @inbounds for c = 1:3
        vc = ps.v[c]
        for p in eachindex(vc)
            vc[p] = u[c] + s[c] * randn(rng, T)
        end
    end
    return ps
end

"""
    load_quiet_velocities!(ps, rng, u0::NTuple{3}, vth::NTuple{3})

Quiet-start velocities using mirrored pairs of adjacent particles: particles
`p` and `p+1` (p odd) get `u0 ± g`, so the thermal momentum cancels exactly
(Σ v = N·u0 to roundoff). After a lattice load each ± pair is co-located to
within one lattice spacing, so the deposited thermal current cancels to
O(k·Δx_p) at every mode. (Pairing `i ↔ i+N/2` instead would place partners
half a box apart, doubling — not cancelling — the current-noise power at every
odd harmonic.) For odd `N` the last particle gets `v = u0`, preserving the
exact momentum cancellation.
"""
function load_quiet_velocities!(
    ps::ParticleSet{D,T},
    rng,
    u0::NTuple{3},
    vth::NTuple{3},
) where {D,T}
    N = nparticles(ps)
    u, s = _validated_velocity_moments(u0, vth, T)
    @inbounds for c = 1:3
        vc = ps.v[c]
        for p = 1:2:N-1
            g = s[c] * randn(rng, T)
            vc[p] = u[c] + g
            vc[p+1] = u[c] - g
        end
        if isodd(N)
            vc[N] = u[c]
        end
    end
    return ps
end

# ---------------------------------------------------------------- Boris mover

# One Boris velocity rotation given local E, B (Birdsall & Langdon). Pure
# rotation preserves |v| exactly; reduces to v += qm·E·dt over a full step when B=0.
