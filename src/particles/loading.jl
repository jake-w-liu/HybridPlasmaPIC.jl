# Loading.jl — particle loaders (from particles.jl)

# Check all destinations before the first write (or draw). Two components that
# are untouched by an operation may still share read-only storage.
@inline _particle_write_overlaps(a, ::Tuple{}) = false
@inline _particle_write_overlaps(a, others::Tuple) =
    _particle_arrays_mightalias(a, first(others)) || _particle_write_overlaps(a, Base.tail(others))

function _check_particle_writes(ps, targets, untouched, context)
    _check_particle_storage_axes(ps)
    for (i, a) in enumerate(targets)
        _require_particle_write_buffer(a, context, "destination")
        _particle_write_overlaps(a, untouched) &&
            throw(ArgumentError("$context: destination must not alias another particle component"))
        for j = 1:(i-1)
            _particle_arrays_mightalias(a, targets[j]) && throw(
                ArgumentError("$context: destination must not alias another particle component"),
            )
        end
    end
    return nothing
end

_check_position_writes(ps, context) =
    _check_particle_writes(ps, ps.x, (ps.v..., ps.weight, ps.id, ps.tag), context)
_check_velocity_writes(ps, context) =
    _check_particle_writes(ps, ps.v, (ps.x..., ps.weight, ps.id, ps.tag), context)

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
    u = ntuple(c -> _require_finite_real("u0", u0[c], T, c), 3)
    labels = ("vth[1]", "vth[2]", "vth[3]")
    s = ntuple(c -> _require_finite_nonnegative_real(labels[c], vth[c], T), 3)
    return u, s
end

"""
    load_uniform!(ps, rng, lo::NTuple{D}, hi::NTuple{D})

Random uniform particle positions in the box `[lo, hi)`.
"""
function load_uniform!(ps::ParticleSet{D,T}, rng, lo::NTuple{D}, hi::NTuple{D}) where {D,T}
    loT, hiT = _validated_open_interval(lo, hi, T)
    _check_position_writes(ps, "load_uniform!")
    @inbounds for d = 1:D
        l, h = loT[d], hiT[d]
        L = h - l
        top = prevfloat(h) # The sum can round up to the excluded upper bound.
        xd = ps.x[d]
        for p in eachindex(xd)
            r = rand(rng, T)
            # An overflowing width requires opposite signs, so the two
            # weighted endpoints can be added without overflow.
            xd[p] = min(isfinite(L) ? l + L * r : l * (one(T) - r) + h * r, top)
        end
    end
    return ps
end

@inline _lattice_center(l::T, h, i, n) where {T} = l + (h - l) * (i - T(0.5)) / n

@inline function _wide_lattice_center(l::T, h, i, n) where {T<:Union{Float16,Float32}}
    return min(T(_lattice_center(Float64(l), Float64(h), i, n)), prevfloat(h))
end

function _wide_lattice_center(l::Float64, h, i, n)
    left = _exact_rational(l)
    width = _exact_rational(h) - left
    x = _from_exact(Float64, left + width * (2big(i) - 1) / (2big(n)))
    return min(x, prevfloat(h))
end

function _load_lattice_centers!(center::F, ps::ParticleSet{D}, lo, hi, counts) where {F,D}
    @inbounds for (p, I) in enumerate(CartesianIndices(counts))
        t = Tuple(I)
        for d = 1:D
            ps.x[d][p] = center(lo[d], hi[d], t[d], counts[d])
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
    _check_position_writes(ps, "load_lattice!")
    # The centers are monotone. Test the range and the excluded upper edge
    # once per axis, keeping the common loop vectorizable. Also preserve
    # half-integer indices on very long axes.
    if T <: _IEEEFloat
        for d = 1:D
            width, n = hiT[d] - loT[d], counts[d]
            if !isfinite(width * n) ||
               width / n < 2floatmin(T) ||
               n > maxintfloat(T) / 2 ||
               _lattice_center(loT[d], hiT[d], n, n) >= hiT[d]
                return _load_lattice_centers!(_wide_lattice_center, ps, loT, hiT, counts)
            end
        end
    end
    return _load_lattice_centers!(_lattice_center, ps, loT, hiT, counts)
end

"""
    load_lattice_1d!(ps, lo, hi)

Evenly spaced 1-D positions (cell-centered) — the quiet/low-noise spatial load.
"""
load_lattice_1d!(ps::ParticleSet{1,T}, lo, hi) where {T} =
    load_lattice!(ps, (T(lo),), (T(hi),), (nparticles(ps),))

function _uniform_particle_weight(n0::T, lengths, N) where {T}
    _particle_stored_zero(n0) && return zero(T)
    volume = one(T)
    lost = false
    for L in lengths
        volume *= L
        lost |= volume < floatmin(T)
    end
    weight = n0 * volume / N
    if T <: _IEEEFloat && (lost || !isfinite(weight) || weight < floatmin(T))
        weight = _from_exact(T, _exact_rational(n0) * prod(_exact_rational, lengths) / N)
    end
    isfinite(weight) && _stored_positive(weight) || throw(
        ArgumentError("set_density_weight!: positive weight is outside the finite nonzero range"),
    )
    return weight
end

"""
    set_density_weight!(ps, n0, g)

Set every particle weight so a uniform load deposits number density `n0`
(w = n0·∏L / N). Without this the deposited density is `nppc/ΔV`, which silently
rescales every 1/n term in Ohm's law. A positive density requires a finite,
nonzero stored weight.
"""
function set_density_weight!(ps::ParticleSet{D,T}, n0, g::FourierGrid{D,T}) where {D,T}
    N = nparticles(ps)
    N > 0 || throw(ArgumentError("no particles"))
    n0T = _require_finite_nonnegative_real("n0", n0, T)
    _particle_stored_zero(n0T) &&
        !_particle_stored_zero(n0) &&
        throw(ArgumentError("set_density_weight!: nonzero n0 rounds to zero in $T"))
    _check_particle_writes(
        ps,
        (ps.weight,),
        (ps.x..., ps.v..., ps.id, ps.tag),
        "set_density_weight!",
    )
    fill!(ps.weight, _uniform_particle_weight(n0T, g.L, N))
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
    _check_velocity_writes(ps, "load_maxwellian!")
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
    _check_velocity_writes(ps, "load_quiet_velocities!")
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
